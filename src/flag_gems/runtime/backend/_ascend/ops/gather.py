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

from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import restride_dim

logger = logging.getLogger(__name__)
UB_SIZE_BYTES = 192 * 1024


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


def gather_flat_fixed(inp: torch.Tensor, dim: int, index: torch.Tensor, out=None):
    logger.debug("GEMS_ASCEND GATHER")
    dim_stride = inp.stride(dim)
    if out is None:
        out = torch.empty(index.shape, dtype=inp.dtype, device=inp.device)
    else:
        if out.dtype != inp.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {inp.dtype}, "
                f"but got {out.dtype} instead"
            )
        if out.shape != index.shape:
            out.resize_(index.shape)

    N = index.numel()
    if N == 0:
        return out

    # `_gather_flat_kernel_fixed` walks `index` in flat row-major order -- it
    # loads `index + offset` and never looks at `index.stride()` -- and then
    # uses the value it loaded as the gather offset into `inp`. A strided index
    # is therefore read from the wrong addresses, and because those values are
    # used as offsets the input load goes out of bounds, which the device
    # reports as
    #
    #   NPU function error: c10_npu::acl::AclrtSynchronizeStreamWithTimeout(
    #   stream), error code is 507035
    #
    # `index.expand(...)` is the usual source: expanding along a size-1 axis
    # leaves stride 0 there, so e.g. an attention gather with
    # `index.expand(B, 1, H)` faults. Materialise it so the flat order the
    # kernel assumes matches the logical order `compute_base_offset` encodes.
    if not index.is_contiguous():
        index = index.contiguous()

    inp_strided = restride_dim(inp, dim, index.shape)
    if dim < 0:
        dim = dim + inp_strided.dim()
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
    inp.stride(dim)
    if out is None:
        out = torch.empty(index.shape, dtype=inp.dtype, device=inp.device)
    else:
        if out.dtype != inp.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {inp.dtype}, "
                f"but got {out.dtype} instead"
            )
        if out.shape != index.shape:
            out.resize_(index.shape)

    if index.numel() == 0:
        return out

    dim = dim % inp.dim()
    return gather_flat_fixed(inp, dim, index, out)


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_ASCEND GATHER_BACKWARD")
    from .scatter import scatter_

    result = grad.new_zeros(self.shape)
    if index.numel() == 0:
        return result
    return scatter_(result, dim, index, grad, reduce="add")
