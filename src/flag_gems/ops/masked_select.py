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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import broadcastable, libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)
_NVIDIA = device.vendor_name == "nvidia"


@libentry()
@triton.jit
def masked_select_single_pass_kernel(
    inp_ptr, mask_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp = tl.load(inp_ptr + offsets, mask=offsets < N)
    mask = tl.load(mask_ptr + offsets, mask=offsets < N).to(tl.int1)
    mask_ints = mask.to(tl.int32)
    out_offsets = tl.cumsum(mask_ints, axis=0) - 1

    tl.store(out_ptr + out_offsets, inp, mask=(offsets < N) & mask)


def masked_select_single_pass(inp, mask, out, N):
    BLOCK_SIZE = triton.next_power_of_2(N)
    max_warps = get_codegen_config().max_num_warps_per_cta
    if BLOCK_SIZE <= 512:
        num_warps = 4
    elif BLOCK_SIZE <= 2048:
        num_warps = 8
    else:
        num_warps = min(16, max_warps)
    masked_select_single_pass_kernel[(1,)](
        inp, mask, out, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps
    )
    return out


@libentry()
@triton.jit(do_not_specialize=["N", "nr", "row_stride"])
def mask_part_sum_kernel(
    inp_ptr,
    mask_ptr,
    part_sums_ptr,
    counter_ptr,
    N,
    num_blocks,
    num_blocks_per_row,
    NP_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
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
    # Peeled last block
    select = tl.load(mask_ptr + offset, mask=offset < N, other=0)
    select_ints = select.to(part_sums_ptr.dtype.element_ty)
    acc += select_ints

    part_sum = tl.sum(acc, axis=0)
    tl.store(part_sums_ptr + row_id, part_sum)
    # cumsum the part_sums
    count = tl.atomic_add(counter_ptr, 1, sem="acq_rel")
    np = tl.num_programs(0)
    if count == np - 1:
        mask = tl.arange(0, NP_BLOCK) < np
        part_sums = tl.load(part_sums_ptr + tl.arange(0, NP_BLOCK), mask=mask)
        final_sum = tl.sum(part_sums, axis=0)
        pre_sums = tl.cumsum(part_sums, axis=0)
        tl.store(
            part_sums_ptr + tl.arange(0, NP_BLOCK), pre_sums - part_sums, mask=mask
        )
        tl.store(part_sums_ptr + np, final_sum)


@libentry()
@triton.jit(do_not_specialize=["N", "nr", "row_stride"])
def write_back_kernel(
    inp_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    N,
    num_blocks,
    num_blocks_per_row,
    NP_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)

    start_block = row_id * num_blocks_per_row
    offset = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    advance = tl.load(part_sums_ptr + row_id)

    last_block_id = min(num_blocks - 1, start_block + num_blocks_per_row - 1)

    for block_id in range(start_block, last_block_id):
        inp = tl.load(inp_ptr + offset)
        select_mask = tl.load(mask_ptr + offset).to(tl.int1)
        select_ints = select_mask.to(tl.constexpr(part_sums_ptr.dtype.element_ty))
        out_ptr += advance
        advance = tl.sum(select_ints, axis=0)
        pre_sums = tl.cumsum(select_ints, axis=0) - 1
        tl.store(out_ptr + pre_sums, inp, mask=select_mask)
        offset += BLOCK_SIZE
    # Peeled last block
    inp = tl.load(inp_ptr + offset, mask=offset < N)
    select_mask = tl.load(mask_ptr + offset, mask=offset < N, other=0).to(tl.int1)
    select_ints = select_mask.to(tl.constexpr(part_sums_ptr.dtype.element_ty))
    out_ptr += advance
    pre_sums = tl.cumsum(select_ints, axis=0) - 1
    tl.store(out_ptr + pre_sums, inp, mask=(offset < N) & select_mask)


@libentry(cache_binding=_NVIDIA)
@triton.jit(do_not_specialize=["runs"])
def _row_select_mask_prefix(flags_ptr, prefix_ptr, runs, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK).to(tl.int64)
    selected = tl.load(flags_ptr + i, mask=i < runs, other=0) != 0
    prefix = tl.cumsum(selected.to(prefix_ptr.dtype.element_ty), axis=0)
    tl.store(prefix_ptr + i, prefix, mask=i < runs)


@libentry(cache_binding=_NVIDIA)
@triton.jit(do_not_specialize=["runs"])
def _row_masked_select_kernel(
    inp_ptr,
    prefix_ptr,
    out_ptr,
    runs,
    run_len,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cur = tl.load(prefix_ptr + row).to(tl.int64)
    prev = tl.load(prefix_ptr + row - 1, mask=row > 0, other=0).to(tl.int64)
    if cur == prev:
        return
    col_tiles = tl.cdiv(run_len, BLOCK_COL)
    grid_y = tl.num_programs(1)
    tile = tl.program_id(1).to(tl.int64)
    inp_row = inp_ptr + row * run_len
    out_row = out_ptr + prev * run_len
    while tile < col_tiles:
        c_off = tile * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
        c_mask = c_off < run_len
        vals = tl.load(inp_row + c_off, mask=c_mask, eviction_policy="evict_first")
        tl.store(out_row + c_off, vals, mask=c_mask, eviction_policy="evict_first")
        tile += grid_y


def _trailing_broadcast_runs(shape, mask_shape):
    aligned = (1,) * (len(shape) - len(mask_shape)) + tuple(mask_shape)
    lead = max((i + 1 for i, extent in enumerate(aligned) if extent != 1), default=0)
    return lead, math.prod(shape[lead:])


def _masked_select_rows(inp, mask, shape, lead, run_len):
    runs = math.prod(shape[:lead])
    aligned = (1,) * (len(shape) - mask.dim()) + tuple(mask.shape)
    if aligned[:lead] == shape[:lead] and mask.is_contiguous():
        flags = mask.reshape(runs)
    else:
        flags = mask.reshape(aligned)[
            (slice(None),) * lead + (0,) * (len(shape) - lead)
        ]
        flags = flags.expand(shape[:lead]).reshape(runs).contiguous()
    prefix_dtype = torch.int32 if runs < 2**31 else torch.int64
    with torch_device_fn.device(inp.device):
        if runs <= 32768:
            prefix = torch.empty(runs, dtype=prefix_dtype, device=inp.device)
            block_scan = max(16, triton.next_power_of_2(runs))
            max_warps = get_codegen_config().max_num_warps_per_cta
            scan_warps = (
                min(16, max_warps)
                if block_scan > 8192
                else (8 if block_scan > 2048 else 4)
            )
            _row_select_mask_prefix[(1,)](
                flags,
                prefix,
                runs,
                BLOCK=block_scan,
                num_warps=scan_warps,
            )
        else:
            from flag_gems.ops.cumsum import cumsum

            prefix = cumsum(flags.to(prefix_dtype), dim=0, dtype=prefix_dtype)
        total_rows = int(prefix[-1].item())
        out = torch.empty((total_rows * run_len,), dtype=inp.dtype, device=inp.device)
        if total_rows == 0:
            return out
        if tuple(inp.shape) == shape and inp.is_contiguous():
            inp_rows = inp
        else:
            inp_rows = inp.expand(shape).contiguous()
        block_col = min(1024, max(16, triton.next_power_of_2(run_len)))
        num_warps = 2 if block_col <= 128 else 4
        grid = (runs, min(triton.cdiv(run_len, block_col), 65535))
        _row_masked_select_kernel[grid](
            inp_rows,
            prefix,
            out,
            runs,
            run_len,
            BLOCK_COL=block_col,
            num_warps=num_warps,
        )
    return out


def masked_select(inp, mask):
    logger.debug("GEMS MASKED_SELECT")

    inp_shape = tuple(inp.shape)
    mask_shape = tuple(mask.shape)

    assert broadcastable(
        inp_shape, mask_shape
    ), "The shapes of the `mask` and the `input` tensor must be broadcastable"
    if inp_shape != mask_shape and not inp.is_complex():
        shape = torch.broadcast_shapes(inp_shape, mask_shape)
        if math.prod(shape) > 0:
            lead, run_len = _trailing_broadcast_runs(shape, mask_shape)
            if run_len >= 16 and math.prod(shape[:lead]) < 2**31:
                return _masked_select_rows(inp, mask, shape, lead, run_len)
    inp, mask = torch.broadcast_tensors(inp, mask)

    inp = inp.contiguous()
    mask = mask.contiguous()

    N = inp.numel()
    if N <= 4096:
        out = torch.empty(mask.sum(), dtype=inp.dtype, device=inp.device)
        return masked_select_single_pass(inp, mask, out, N)

    # return mask_select(inp, mask)

    BLOCK_SIZE = bracket_next_power_of_2(N, 128, 4096)
    max_warps = get_codegen_config().max_num_warps_per_cta
    num_warps = min(16, max_warps, BLOCK_SIZE // 32)

    # max degree of parallelism
    np = torch_device_fn.get_device_properties(mask.device).multi_processor_count

    # arranged as np rows of blocks
    n_blocks = triton.cdiv(N, BLOCK_SIZE)
    np = min(n_blocks, np)
    n_blocks_per_row = triton.cdiv(n_blocks, np)
    np = triton.cdiv(n_blocks, n_blocks_per_row)
    NP_BLOCK = triton.next_power_of_2(np)

    with torch_device_fn.device(inp.device):
        # Compute per cta sums and cumulative sums across ctas
        dtype = torch.int32 if N < 2**31 else torch.int64
        part_sums = torch.empty(np + 1, dtype=dtype, device=mask.device)
        barrier = torch.zeros([], dtype=torch.int, device=mask.device)
        mask_part_sum_kernel[(np,)](
            inp,
            mask,
            part_sums,
            barrier,
            N,
            n_blocks,
            n_blocks_per_row,
            NP_BLOCK=NP_BLOCK,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

        # Write back selected data
        out = torch.empty(part_sums[-1], dtype=inp.dtype, device=mask.device)
        # write_offsets = pre_sums - part_sums
        write_back_kernel[(np,)](
            inp,
            mask,
            part_sums,
            out,
            N,
            n_blocks,
            n_blocks_per_row,
            NP_BLOCK=triton.next_power_of_2(np),
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return out
