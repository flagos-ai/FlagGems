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

from flag_gems.ops.resolve_neg import resolve_neg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable, libentry
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GCU300 custom multi-block kernels.
#
# Same layout as the generic masked_scatter kernels, except that the cross-CTA
# exclusive scan is done by a dedicated single-CTA kernel instead of the
# ``tl.atomic_add`` arrival barrier: ``tt.atomic_rmw`` has no lowering on this
# target, so the generic multi-block path fails to legalize
# ("failed to legalize operation 'tt.atomic_rmw'", FlagGems #8530).
# Three back-to-back launches on the same stream are equivalent to the barrier
# scheme and keep the phase-2 write kernel unchanged.
# ---------------------------------------------------------------------------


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
@triton.jit(do_not_specialize=["N", "num_blocks", "num_blocks_per_row"])
def mask_part_sum_kernel(
    mask_ptr,
    part_sums_ptr,
    N,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    """Phase 1: per-CTA mask count (no atomics)."""
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offset = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=part_sums_ptr.dtype.element_ty)

    last_block_id = min(num_blocks - 1, start_block + num_blocks_per_row - 1)

    for block_id in range(start_block, last_block_id):
        select = tl.load(mask_ptr + offset)
        select_ints = select.to(part_sums_ptr.dtype.element_ty)
        acc += select_ints
        offset += BLOCK_SIZE

    select = tl.load(mask_ptr + offset, mask=offset < N, other=0)
    select_ints = select.to(part_sums_ptr.dtype.element_ty)
    acc += select_ints

    part_sum = tl.sum(acc, axis=0)
    tl.store(part_sums_ptr + row_id, part_sum)


@libentry()
@triton.jit
def mask_part_scan_kernel(part_sums_ptr, np, NP_BLOCK: tl.constexpr):
    """Phase 1b: cross-CTA exclusive scan and total count.

    Runs as a single CTA after the count kernel has completed, replacing the
    atomic arrival barrier used by the generic implementation.
    """
    mask = tl.arange(0, NP_BLOCK) < np
    part_sums = tl.load(part_sums_ptr + tl.arange(0, NP_BLOCK), mask=mask, other=0)
    pre_sums = tl.cumsum(part_sums, axis=0)
    tl.store(
        part_sums_ptr + tl.arange(0, NP_BLOCK),
        pre_sums - part_sums,  # exclusive scan
        mask=mask,
    )
    tl.store(part_sums_ptr + np, tl.sum(part_sums, axis=0))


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
    """Phase 2: local cumsum + scatter-write, using the scanned offsets."""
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


def masked_scatter_impl(inp, mask, source, N):
    if N == 0:
        # next_power_of_2(0) is 0, which tl.arange rejects at compile time.
        return inp
    if N <= 4096:
        BLOCK_SIZE = triton.next_power_of_2(N)
        num_warps = 4
        if BLOCK_SIZE >= 2048:
            num_warps = 8
        if BLOCK_SIZE >= 4096:
            num_warps = 16

        masked_scatter_single_pass_kernel[(1,)](
            inp, mask, source, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps
        )
        return inp

    BLOCK_SIZE = bracket_next_power_of_2(N, 128, 4096)
    num_warps = min(16, BLOCK_SIZE // 32)

    np = torch_device_fn.get_device_properties(mask.device).multi_processor_count
    n_blocks = triton.cdiv(N, BLOCK_SIZE)
    np = min(n_blocks, np)
    n_blocks_per_row = triton.cdiv(n_blocks, np)
    np = triton.cdiv(n_blocks, n_blocks_per_row)
    NP_BLOCK = triton.next_power_of_2(np)

    with torch_device_fn.device(inp.device):
        dtype = torch.int32 if N < 2**31 else torch.int64
        part_sums = torch.empty(np + 1, dtype=dtype, device=mask.device)

        mask_part_sum_kernel[(np,)](
            mask,
            part_sums,
            N,
            n_blocks,
            n_blocks_per_row,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

        mask_part_scan_kernel[(1,)](
            part_sums,
            np,
            NP_BLOCK=NP_BLOCK,
            num_warps=4,
        )

        masked_scatter_kernel[(np,)](
            inp,
            mask,
            source,
            part_sums,
            N,
            n_blocks,
            n_blocks_per_row,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return inp


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_ENFLAME_GCU300 MASKED_SCATTER")

    assert broadcastable(
        inp.shape, mask.shape
    ), "The shapes of the `mask` and the `input` tensor must be broadcastable"

    # The kernels read/write raw storage; resolve lazy negative views first.
    if inp.is_neg():
        inp = resolve_neg(inp)
    if source.is_neg():
        source = resolve_neg(source)

    # The result takes the broadcast shape of `inp` and `mask` (mask may be
    # larger than inp, e.g. inp (1, 3) vs mask (2, 3)); expanding mask to inp
    # fails in that case.
    shape = torch.broadcast_shapes(inp.shape, mask.shape)
    out = inp.expand(shape).clone()
    mask = mask.expand(shape)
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
    logger.debug("GEMS_ENFLAME_GCU300 MASKED_SCATTER_")

    assert broadcastable(inp.shape, mask.shape)
    result = inp
    if inp.is_neg():
        # Update physical storage with the opposite source sign; the returned
        # alias keeps its logical negative view.
        inp = torch._neg_view(inp)
        source = torch._neg_view(source)
    if source.is_neg():
        source = resolve_neg(source)
    mask = mask.expand_as(inp)

    mask = mask if mask.is_contiguous() else mask.contiguous()
    source = source if source.is_contiguous() else source.contiguous()

    if inp.is_contiguous():
        masked_scatter_impl(inp, mask, source, inp.numel())
        return result

    # The kernels address the destination linearly. Write through a contiguous
    # staging copy and copy the result back, which keeps the in-place contract
    # for strided / transposed destinations (FlagGems #8530).
    staged = inp.contiguous()
    masked_scatter_impl(staged, mask, source, staged.numel())
    inp.copy_(staged)

    return result
