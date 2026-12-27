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
from flag_gems.utils import broadcastable, libentry
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def masked_scatter_single_pass_kernel(
    inp_ptr, mask_ptr, src_ptr, N, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    block_mask = offsets < N

    mask_val = tl.load(mask_ptr + offsets, mask=block_mask, other=0).to(tl.int1)

    mask_ints = mask_val.to(tl.int32)
    src_indices = tl.cumsum(mask_ints, axis=0) - 1

    active = block_mask & mask_val
    src_val = tl.load(src_ptr + src_indices, mask=active)
    tl.store(inp_ptr + offsets, src_val, mask=active)


@libentry()
@triton.jit
def count_mask_per_block_kernel(mask_ptr, counts_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = offset < N
    mask_val = tl.load(mask_ptr + offset, mask=block_mask, other=0).to(tl.int32)
    count = tl.sum(mask_val)
    tl.store(counts_ptr + pid, count)


@libentry()
@triton.jit(do_not_specialize=["N", "num_blocks", "num_blocks_per_row"])
def masked_scatter_kernel(
    inp_ptr,
    mask_ptr,
    src_ptr,
    part_sums_ptr,
    N,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)

    start_block = row_id * num_blocks_per_row
    offset = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    advance = tl.load(part_sums_ptr + row_id)

    last_block_id = min(num_blocks - 1, start_block + num_blocks_per_row - 1)

    for block_id in range(start_block, last_block_id):
        select_mask = tl.load(mask_ptr + offset).to(tl.int1)
        select_ints = select_mask.to(tl.int32)

        block_cumsum = tl.cumsum(select_ints, axis=0) - 1
        global_src_idx = advance + block_cumsum

        advance += tl.sum(select_ints, axis=0)

        src_val = tl.load(src_ptr + global_src_idx, mask=select_mask)
        tl.store(inp_ptr + offset, src_val, mask=select_mask)

        offset += BLOCK_SIZE

    block_mask = offset < N
    select_mask = tl.load(mask_ptr + offset, mask=block_mask, other=0).to(tl.int1)

    select_ints = select_mask.to(tl.int32)
    block_cumsum = tl.cumsum(select_ints, axis=0) - 1
    global_src_idx = advance + block_cumsum

    active = block_mask & select_mask
    src_val = tl.load(src_ptr + global_src_idx, mask=active)
    tl.store(inp_ptr + offset, src_val, mask=active)


@triton.jit
def _linear_to_strided_offset(linear_idx, shape_ptr, stride_ptr, NDIM: tl.constexpr):
    rem = linear_idx.to(tl.int64)
    strided = tl.zeros_like(rem)
    for i in tl.static_range(NDIM):
        d = NDIM - 1 - i
        dim_size = tl.load(shape_ptr + d).to(tl.int64)
        dim_stride = tl.load(stride_ptr + d).to(tl.int64)
        coord = rem % dim_size
        rem = rem // dim_size
        strided += coord * dim_stride
    return strided


@libentry()
@triton.jit
def masked_scatter_strided_single_pass_kernel(
    inp_ptr,
    mask_ptr,
    src_ptr,
    shape_ptr,
    stride_ptr,
    N,
    NDIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    block_mask = offsets < N
    mask_val = tl.load(mask_ptr + offsets, mask=block_mask, other=0).to(tl.int1)

    mask_ints = mask_val.to(tl.int32)
    src_indices = tl.cumsum(mask_ints, axis=0) - 1

    active = block_mask & mask_val
    src_val = tl.load(src_ptr + src_indices, mask=active)
    dst_offsets = _linear_to_strided_offset(offsets, shape_ptr, stride_ptr, NDIM)
    tl.store(inp_ptr + dst_offsets, src_val, mask=active)


@libentry()
@triton.jit(do_not_specialize=["N", "num_blocks", "num_blocks_per_row"])
def masked_scatter_strided_kernel(
    inp_ptr,
    mask_ptr,
    src_ptr,
    part_sums_ptr,
    shape_ptr,
    stride_ptr,
    N,
    num_blocks,
    num_blocks_per_row,
    NDIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)

    start_block = row_id * num_blocks_per_row
    offset = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    advance = tl.load(part_sums_ptr + row_id)

    last_block_id = min(num_blocks - 1, start_block + num_blocks_per_row - 1)

    for block_id in range(start_block, last_block_id):
        select_mask = tl.load(mask_ptr + offset).to(tl.int1)
        select_ints = select_mask.to(tl.int32)

        block_cumsum = tl.cumsum(select_ints, axis=0) - 1
        global_src_idx = advance + block_cumsum

        advance += tl.sum(select_ints, axis=0)

        src_val = tl.load(src_ptr + global_src_idx, mask=select_mask)
        dst_offsets = _linear_to_strided_offset(offset, shape_ptr, stride_ptr, NDIM)
        tl.store(inp_ptr + dst_offsets, src_val, mask=select_mask)

        offset += BLOCK_SIZE

    block_mask = offset < N
    select_mask = tl.load(mask_ptr + offset, mask=block_mask, other=0).to(tl.int1)

    select_ints = select_mask.to(tl.int32)
    block_cumsum = tl.cumsum(select_ints, axis=0) - 1
    global_src_idx = advance + block_cumsum

    active = block_mask & select_mask
    src_val = tl.load(src_ptr + global_src_idx, mask=active)
    dst_offsets = _linear_to_strided_offset(offset, shape_ptr, stride_ptr, NDIM)
    tl.store(inp_ptr + dst_offsets, src_val, mask=active)


def masked_scatter_impl(inp, mask, source, N, strided=False):
    true_count = mask.sum().item()
    if true_count == 0:
        return inp

    max_block = 1024 if strided else 4096
    if strided:
        shape_t = torch.tensor(inp.shape, dtype=torch.int64, device=inp.device)
        stride_t = torch.tensor(inp.stride(), dtype=torch.int64, device=inp.device)
        ndim = inp.ndim

    if N <= max_block:
        BLOCK_SIZE = triton.next_power_of_2(N)
        with torch_device_fn.device(inp.device):
            if strided:
                masked_scatter_strided_single_pass_kernel[(1,)](
                    inp,
                    mask,
                    source,
                    shape_t,
                    stride_t,
                    N,
                    NDIM=ndim,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
            else:
                masked_scatter_single_pass_kernel[(1,)](
                    inp, mask, source, N, BLOCK_SIZE=BLOCK_SIZE
                )
        return inp

    BLOCK_SIZE = bracket_next_power_of_2(N, 128, max_block)
    n_blocks = triton.cdiv(N, BLOCK_SIZE)

    with torch_device_fn.device(inp.device):
        block_counts = torch.empty(n_blocks, dtype=torch.int64, device=mask.device)
        count_mask_per_block_kernel[(n_blocks,)](
            mask, block_counts, N, BLOCK_SIZE=BLOCK_SIZE
        )

        counts_cpu = block_counts.cpu().to(torch.int64)
        prefix_sum = torch.zeros(n_blocks, dtype=torch.int64)
        torch.cumsum(counts_cpu[:-1], dim=0, out=prefix_sum[1:])
        part_sums = prefix_sum.to(mask.device)

        if strided:
            masked_scatter_strided_kernel[(n_blocks,)](
                inp,
                mask,
                source,
                part_sums,
                shape_t,
                stride_t,
                N,
                n_blocks,
                1,
                NDIM=ndim,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            masked_scatter_kernel[(n_blocks,)](
                inp,
                mask,
                source,
                part_sums,
                N,
                n_blocks,
                1,
                BLOCK_SIZE=BLOCK_SIZE,
            )

    return inp


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_ASCEND MASKED_SCATTER")

    assert broadcastable(
        inp.shape, mask.shape
    ), "The shapes of the `mask` and the `input` tensor must be broadcastable"

    _, mask = torch.broadcast_tensors(inp, mask)

    out = inp.clone()
    if not out.is_contiguous():
        out = out.contiguous()
    if not mask.is_contiguous():
        mask = mask.contiguous()
    if not source.is_contiguous():
        source = source.contiguous()

    N = out.numel()

    masked_scatter_impl(out, mask, source, N)

    return out


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS_ASCEND MASKED_SCATTER_")

    assert broadcastable(inp.shape, mask.shape)
    _, mask = torch.broadcast_tensors(inp, mask)

    mask = mask if mask.is_contiguous() else mask.contiguous()
    source = source if source.is_contiguous() else source.contiguous()

    N = inp.numel()
    if N == 0:
        return inp

    masked_scatter_impl(inp, mask, source, N, strided=not inp.is_contiguous())

    return inp
