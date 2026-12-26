# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import restride_dim

logger = logging.getLogger(__name__)
UB_SIZE_BYTES = 192 * 1024
_MAX_GRID_PROGS = 65535


def compute_base_offset(shape, strides, dim):
    idx = torch.arange(int(torch.prod(torch.tensor(shape))), device="cpu")
    coord = torch.empty((len(shape), idx.numel()), dtype=torch.long, device="cpu")
    for i in reversed(range(len(shape))):
        coord[i] = idx % shape[i]
        idx = idx // shape[i]

    offset = torch.zeros_like(coord[0])
    for i in range(len(shape)):
        if i != dim:
            offset += coord[i] * strides[i]
    return offset


@libentry()
@triton.heuristics({"BLOCK_SIZE": lambda args: 1024})
@triton.jit
def _gather_flat_kernel_fixed(
    inp,
    index,
    out,
    base_offset,
    inp_dim_stride,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < N

    cur_index = tl.load(index + offset, mask=mask, other=0)
    base = tl.load(base_offset + offset, mask=mask, other=0)

    inp_offset = base + cur_index * inp_dim_stride

    val = tl.load(inp + inp_offset, mask=mask, other=0)
    tl.store(out + offset, val, mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "S1",
        "S2",
        "XS0",
        "XS1",
        "XS2",
        "IS0",
        "IS1",
        "IS2",
        "YS0",
        "YS1",
        "YS2",
        "total_tiles",
        "n_progs",
    ]
)
def _gather_strided_3d(
    X,
    I,
    Y,
    N,
    S1,
    S2,
    XS0,
    XS1,
    XS2,
    IS0,
    IS1,
    IS2,
    YS0,
    YS1,
    YS2,
    total_tiles,
    n_progs,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_i64 = tl.zeros([], dtype=tl.int64) + N
    s1_i64 = tl.zeros([], dtype=tl.int64) + S1
    s2_i64 = tl.zeros([], dtype=tl.int64) + S2
    xs0 = tl.zeros([], dtype=tl.int64) + XS0
    xs1 = tl.zeros([], dtype=tl.int64) + XS1
    xs2 = tl.zeros([], dtype=tl.int64) + XS2
    is0 = tl.zeros([], dtype=tl.int64) + IS0
    is1 = tl.zeros([], dtype=tl.int64) + IS1
    is2 = tl.zeros([], dtype=tl.int64) + IS2
    ys0 = tl.zeros([], dtype=tl.int64) + YS0
    ys1 = tl.zeros([], dtype=tl.int64) + YS1
    ys2 = tl.zeros([], dtype=tl.int64) + YS2

    for tile_id in range(pid, total_tiles, n_progs):
        offs = tile_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = offs < n_i64
        safe_offs = tl.where(valid, offs, 0)
        t = safe_offs // s2_i64
        k = safe_offs % s2_i64
        i = t // s1_i64
        j = t % s1_i64
        idx = tl.load(I + i * is0 + j * is1 + k * is2, mask=valid, other=0).to(tl.int64)
        if DIM == 0:
            xidx = idx * xs0 + j * xs1 + k * xs2
        elif DIM == 1:
            xidx = i * xs0 + idx * xs1 + k * xs2
        else:
            xidx = i * xs0 + j * xs1 + idx * xs2
        val = tl.load(X + xidx, mask=valid, other=0)
        tl.store(Y + i * ys0 + j * ys1 + k * ys2, val, mask=valid)


def gather_flat_fixed(inp: torch.Tensor, dim: int, index: torch.Tensor, out=None):
    logger.debug("GEMS_ASCEND GATHER")

    if out is None:
        out = torch.empty(index.shape, dtype=inp.dtype, device=inp.device)

    N = index.numel()
    if N == 0:
        return out

    dim = dim % inp.dim()
    if (
        inp.ndim == 3
        and index.ndim == 3
        and index.dtype in (torch.int32, torch.int64)
        and out.shape == index.shape
        and inp.numel() > 0
        and all(index.shape[j] <= inp.shape[j] for j in range(3) if j != dim)
    ):
        block = 512
        total_tiles = triton.cdiv(N, block)
        n_progs = min(total_tiles, _MAX_GRID_PROGS)
        with torch_device_fn.device(inp.device):
            _gather_strided_3d[(n_progs,)](
                inp,
                index,
                out,
                N,
                index.shape[1],
                index.shape[2],
                *inp.stride(),
                *index.stride(),
                *out.stride(),
                total_tiles,
                n_progs,
                DIM=dim,
                BLOCK=block,
            )
        return out

    # `_gather_flat_kernel_fixed` walks `index` in flat row-major order -- it
    # loads `index + offset` and never looks at `index.stride()` -- and then
    # uses the value it loaded as the gather offset into `inp`. Materialize
    # non-contiguous indices (e.g. `index.expand(...)`) so flat order matches
    # the logical order `compute_base_offset` encodes.
    if not index.is_contiguous():
        index = index.contiguous()

    dim_stride = inp.stride(dim)
    inp_strided = restride_dim(inp, dim, index.shape)
    base_offset = compute_base_offset(index.shape, inp_strided.stride(), dim).to(
        torch.int64
    )
    base_offset = base_offset.npu()
    grid = lambda META: (triton.cdiv(N, META["BLOCK_SIZE"]),)
    _gather_flat_kernel_fixed[grid](
        inp_strided,
        index,
        out,
        base_offset,
        dim_stride,
        N,
    )
    return out


def gather(inp, dim, index, out=None, sparse_grad=False):
    logger.debug("GEMS_ASCEND GATHER")
    if inp.ndim != index.ndim:
        raise IndexError(
            f"self and index must have the same number of dimensions, "
            f"got self.ndim = {inp.ndim} and index.ndim = {index.ndim}"
        )
    if out is None:
        out = torch.empty(index.shape, dtype=inp.dtype, device=inp.device)

    dim = dim % inp.dim()
    return gather_flat_fixed(inp, dim, index, out)


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_ASCEND GATHER_BACKWARD")
    from .scatter import scatter_

    result = grad.new_zeros(self.shape)
    return scatter_(result, dim, index, grad, reduce="add")
