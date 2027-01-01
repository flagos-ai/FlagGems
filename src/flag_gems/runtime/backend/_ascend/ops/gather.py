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

from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch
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

    if out is None:
        out = torch.empty_like(index, dtype=inp.dtype, device=inp.device)

    N = index.numel()
    dim_stride = inp.stride(dim)
    inp_strided = restride_dim(inp, dim, index.shape)
    if dim == -1:
        dim = inp_strided.dim() - 1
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


@triton.jit
def _gather_rows_kernel(
    src,
    idx,
    dst,
    rows,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    PAIR: tl.constexpr,
):
    # Read a group of complete rows once. The indirect gather then operates
    # on the on-chip tile instead of issuing one GM transaction per index.
    src_lane = tl.arange(0, BLOCK_IN)
    dst_lane = tl.arange(0, BLOCK_OUT)
    WORDS: tl.constexpr = 2 if PAIR else 1
    for pid in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        start = pid * TILE
        src_off = start * WIDTH * WORDS + src_lane
        dst_off = start * K + dst_lane
        live = (dst_lane < TILE * K) & (dst_off < rows * K)
        data = tl.load(
            src + src_off,
            (src_lane < TILE * WIDTH * WORDS) & (src_off < rows * WIDTH * WORDS),
            other=0,
        )
        col = tl.load(idx + dst_off, live, other=0)
        tl.device_assert((col >= 0) & (col < WIDTH), "gather index out of bounds")
        col = col.to(tl.int32)
        valid = (col >= 0) & (col < WIDTH)
        offsets = (dst_lane // K) * WIDTH + col
        offsets = tl.where(live & valid, offsets, 0)
        if PAIR:
            # The vector gather works on 32-bit words. Keep both words of
            # an int64 adjacent, with no conversion through floating point.
            words = tl.interleave(offsets * 2, offsets * 2 + 1)
            values = tl.gather(data, words, axis=0)
            pos = tl.arange(0, BLOCK_OUT * 2)
            tl.store(
                dst + start * K * 2 + pos,
                values,
                (pos < TILE * K * 2) & (pos < (rows - start) * K * 2),
            )
        else:
            values = tl.gather(data, offsets, axis=0)
            tl.store(dst + dst_off, values, live)


def gather(inp, dim, index, out=None, sparse_grad=False):
    logger.debug("GEMS_ASCEND GATHER")
    if inp.ndim != index.ndim:
        raise IndexError(
            f"self and index must have the same number of dimensions, "
            f"got self.ndim = {inp.ndim} and index.ndim = {index.ndim}"
        )
    if out is None:
        out = torch.empty_like(index, dtype=inp.dtype, device=inp.device)

    dim = dim % inp.dim()
    if (
        dim == 1
        and inp.ndim == 2
        and inp.is_contiguous()
        and index.is_contiguous()
        and out.is_contiguous()
        and inp.device == index.device == out.device
        and inp.stride(1) == 1
        and out.stride(1) == 1
        and inp.dtype == out.dtype
        and inp.dtype in (torch.int32, torch.int64, torch.float32)
        and index.dtype in (torch.int32, torch.int64)
        and index.shape == out.shape
        and 0 < index.size(0) <= inp.size(0)
        and min(inp.size(1), index.size(1)) > 0
        and max(inp.size(1), index.size(1)) <= 2048
        and max(inp.numel(), index.numel()) < 2**30
    ):
        rows, k = index.shape
        width = inp.size(1)
        pair = inp.dtype == torch.int64
        tile = max(1, (512 if pair else 2048) >> (max(width, k) - 1).bit_length())
        # Ascend 3.5 gather rejects int32. Reinterpret integer buffers as
        # float32 words on both sides, preserving every bit, including NaNs.
        x = inp.view(torch.float32) if inp.dtype != torch.float32 else inp
        y = out.view(torch.float32) if out.dtype != torch.float32 else out
        launch(
            _gather_rows_kernel,
            min((rows + tile - 1) // tile, CORE_NUM),
            (x, index, y),
            (
                rows,
                width,
                k,
                tile,
                (1 << (width * tile - 1).bit_length()) * (2 if pair else 1),
                1 << (k * tile - 1).bit_length(),
                pair,
            ),
        )
        return out
    return gather_flat_fixed(inp, dim, index, out)


def gather_backward(grad, self, dim, index, sparse_grad):
    logger.debug("GEMS_ASCEND GATHER_BACKWARD")
    from .scatter import scatter_

    result = grad.new_zeros(self.shape)
    return scatter_(result, dim, index, grad, reduce="add")
