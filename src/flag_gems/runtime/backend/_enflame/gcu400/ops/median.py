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
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.topk import _get_iinfo_val
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

MedianResult = namedtuple("median", ["values", "indices"])

_DIRECT_REDUCTION_LIMIT = 256
_DIRECT_FLAT_LIMIT = 256
_BOOL_FLAT_BLOCK = 1024
_BOOL_COUNT_REDUCE_BLOCK = 1024
_DIRECT_REDUCTION_DTYPES = {
    torch.bool,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
}
_FLAT_SORT_LIMIT = 1024
_LASTDIM_SORT_LIMIT = 1024
_BF16_LASTDIM_SORT_LIMIT = 2048
_LASTDIM_SORT_DTYPES = {torch.float16, torch.bfloat16}
_FLAT_SORT_DTYPES = _LASTDIM_SORT_DTYPES | {torch.float32}
_F16_KEY_SELECT_MIN = 2
_F16_KEY_SELECT_LIMIT = 16384
_F16_KEY_SELECT_DTYPES = {torch.float16, torch.bfloat16}
_FP32_KEY_SELECT_MIN = 2
_FP32_KEY_SELECT_LIMIT = 16384
_FP64_KEY_SELECT_MIN = 2
_FP64_KEY_SELECT_LIMIT = 8192
_INT_LASTDIM_SELECT_LIMIT = 16384
_INT_LASTDIM_SELECT_DTYPES = {
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
}
_STRIDED_SELECT_MIN = _DIRECT_REDUCTION_LIMIT + 1
# Minimum width for routing small integer tensors to binary select: below it a
# single-block tl.sort is cheaper (measured crossover on GCU400)
_INT_SELECT_MIN_WIDTH = 16
# Above this reduction width the single-block tl.sort used by the direct-dim
# kernel spills into a 128/256-element bitonic network and gets ~30-45x slower
# than binary select (measured on GCU400: 2.7ms at width 64 vs 220ms at 96)
_INT_DIRECT_SORT_MAX_WIDTH = 64
_STRIDED_SELECT_LIMIT = 4096
# Elements per program for the (BLOCK_OUT, BLOCK) key-select tiles. The binary
# select walks ~32 dependent reductions, so one program must carry enough
# independent rows to hide that latency: measured on GCU400 the old fixed
# BLOCK_OUT=2 left the reduction chain fully exposed (128-wide last-dim median
# on [32, 384, 128]: 22.7 ms with 1 row per program, 8.7 ms with 16).
_SELECT_TILE_ELEMENTS = 4096
_SELECT_BLOCK_OUT_MAX = 16
# Widest last-dim reduction for which the tiled strided select beats the
# one-row-per-program select (measured crossover on GCU400 fp32).
_SELECT_LASTDIM_STRIDED_MAX_BLOCK = 1024
# With this few rows the strided fp32 kernel only pads idle rows into its tile,
# so the dense one-row-per-program kernel wins by more than 20x (measured).
_SELECT_DENSE_ROWS_LIMIT = 8


def _select_block_out(block):
    # More rows per program amortises the serial select chain, but the tile has
    # to stay register friendly, hence the element budget plus a hard cap.
    return max(2, min(_SELECT_BLOCK_OUT_MAX, _SELECT_TILE_ELEMENTS // block))


@libentry()
@triton.jit(do_not_specialize=["total_outputs", "reduction_size", "inner_size"])
def median_small_dim_kernel(
    inp,
    values,
    indices,
    total_outputs,
    reduction_size,
    inner_size,
    BLOCK_N: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    out_offsets = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < total_outputs
    inner_offsets = out_offsets % inner_size
    outer_offsets = out_offsets // inner_size

    reduction_offsets = tl.arange(0, BLOCK_N)
    sample_mask = (reduction_offsets[None, :] < reduction_size) & out_mask[:, None]
    sample_offsets = (
        outer_offsets[:, None] * reduction_size * inner_size
        + reduction_offsets[None, :] * inner_size
        + inner_offsets[:, None]
    )

    if inp.dtype.element_ty.is_floating():
        high = float("inf")
    else:
        high = _get_iinfo_val(inp.dtype.element_ty, return_max=True)

    samples = tl.load(inp + sample_offsets, mask=sample_mask, other=high)
    sortable = samples

    if inp.dtype.element_ty.is_floating():
        nan_mask = sample_mask & (samples != samples)
        sortable = tl.where(nan_mask, high, samples)

    ordered = tl.sort(sortable, dim=1, descending=False)
    rank = (reduction_size - 1) // 2
    rank_mask = reduction_offsets[None, :] == rank
    median_values = tl.sum(tl.where(rank_mask, ordered, tl.zeros_like(ordered)), axis=1)

    first_match = tl.argmax(
        (sample_mask & (samples == median_values[:, None])).to(tl.int32), axis=1
    )

    if inp.dtype.element_ty.is_floating():
        nan_i32 = nan_mask.to(tl.int32)
        has_nan = tl.max(nan_i32, axis=1) != 0
        first_nan = tl.argmax(nan_i32, axis=1)
        nan_values = tl.load(
            inp
            + outer_offsets * reduction_size * inner_size
            + first_nan * inner_size
            + inner_offsets,
            mask=out_mask,
            other=0.0,
        )
        median_values = tl.where(has_nan, nan_values, median_values)
        first_match = tl.where(has_nan, first_nan, first_match)

    tl.store(values + out_offsets, median_values, mask=out_mask)
    tl.store(indices + out_offsets, first_match.to(tl.int64), mask=out_mask)


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_small_flat_kernel(
    inp,
    value,
    WIDTH,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < WIDTH

    if inp.dtype.element_ty.is_floating():
        high = float("inf")
    elif inp.dtype.element_ty is tl.int1:
        high = True
    else:
        high = _get_iinfo_val(inp.dtype.element_ty, return_max=True)

    data = tl.load(inp + offsets, mask=valid, other=high)
    sortable = data

    if inp.dtype.element_ty.is_floating():
        nan_mask = valid & (data != data)
        sortable = tl.where(nan_mask, high, data)

    ordered = tl.sort(sortable, descending=False)
    rank = (WIDTH - 1) // 2
    median_value = tl.sum(
        tl.where(offsets == rank, ordered, tl.zeros_like(ordered)), axis=0
    )

    if inp.dtype.element_ty.is_floating():
        nan_i32 = nan_mask.to(tl.int32)
        has_nan = tl.max(nan_i32, axis=0) != 0
        first_nan = tl.argmax(nan_i32, axis=0)
        nan_value = tl.load(inp + first_nan, mask=has_nan, other=0.0)
        median_value = tl.where(has_nan, nan_value, median_value)

    tl.store(value, median_value)


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_bool_count_kernel(
    inp,
    counts,
    WIDTH,
    BLOCK: tl.constexpr,
):
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < WIDTH
    data = tl.load(inp + offsets, mask=valid, other=False)
    true_count = tl.sum((valid & data).to(tl.int64), axis=0)
    tl.store(counts + block_id, true_count)


@libentry()
@triton.jit(do_not_specialize=["WIDTH", "NUM_BLOCKS"])
def median_bool_from_counts_kernel(
    counts,
    value,
    WIDTH,
    NUM_BLOCKS,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < NUM_BLOCKS
    block_counts = tl.load(counts + offsets, mask=valid, other=0)
    true_count = tl.sum(block_counts, axis=0)
    rank = (WIDTH - 1) // 2
    false_count = WIDTH - true_count
    median_value = rank >= false_count
    tl.store(value, median_value)


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_bool_reduce_counts_kernel(
    counts_in,
    counts_out,
    WIDTH,
    BLOCK: tl.constexpr,
):
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < WIDTH
    block_counts = tl.load(counts_in + offsets, mask=valid, other=0)
    count = tl.sum(block_counts, axis=0)
    tl.store(counts_out + block_id, count)


@libentry()
@triton.jit
def median_bool_dim_count_chunks_kernel(
    inp,
    counts,
    first_false,
    first_true,
    total_outputs,
    reduction_size,
    inner_size,
    chunks_per_output: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    out_offset = pid // chunks_per_output
    chunk_id = pid - out_offset * chunks_per_output
    out_mask = out_offset < total_outputs
    inner_offset = out_offset % inner_size
    outer_offset = out_offset // inner_size

    cols = chunk_id * BLOCK + tl.arange(0, BLOCK)
    valid = (cols < reduction_size) & out_mask
    ptrs = (
        inp
        + outer_offset * reduction_size * inner_size
        + cols * inner_size
        + inner_offset
    )
    data = tl.load(ptrs, mask=valid, other=False)

    true_mask = valid & data
    false_mask = valid & ~data
    true_count = tl.sum(true_mask.to(tl.int64), axis=0)
    first_false_idx = tl.min(tl.where(false_mask, cols, reduction_size), axis=0)
    first_true_idx = tl.min(tl.where(true_mask, cols, reduction_size), axis=0)

    tl.store(counts + pid, true_count)
    tl.store(first_false + pid, first_false_idx.to(tl.int64))
    tl.store(first_true + pid, first_true_idx.to(tl.int64))


@libentry()
@triton.jit
def median_bool_dim_reduce_chunks_kernel(
    counts_in,
    first_false_in,
    first_true_in,
    counts_out,
    first_false_out,
    first_true_out,
    input_chunks: tl.constexpr,
    output_chunks: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    out_chunk = tl.program_id(1)
    chunk_offsets = out_chunk * BLOCK + tl.arange(0, BLOCK)
    valid = chunk_offsets < input_chunks
    in_base = row * input_chunks + chunk_offsets

    counts = tl.load(counts_in + in_base, mask=valid, other=0)
    first_false = tl.load(
        first_false_in + in_base, mask=valid, other=9223372036854775807
    )
    first_true = tl.load(first_true_in + in_base, mask=valid, other=9223372036854775807)

    true_count = tl.sum(counts, axis=0)
    first_false_idx = tl.min(first_false, axis=0)
    first_true_idx = tl.min(first_true, axis=0)
    out_base = row * output_chunks + out_chunk
    tl.store(counts_out + out_base, true_count)
    tl.store(first_false_out + out_base, first_false_idx)
    tl.store(first_true_out + out_base, first_true_idx)


@libentry()
@triton.jit
def median_bool_dim_finish_kernel(
    counts,
    first_false,
    first_true,
    values,
    indices,
    reduction_size,
    chunks_per_output: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk_offsets = tl.arange(0, BLOCK)
    valid = chunk_offsets < chunks_per_output
    base = row * chunks_per_output + chunk_offsets

    block_counts = tl.load(counts + base, mask=valid, other=0)
    true_count = tl.sum(block_counts, axis=0)
    false_count = reduction_size - true_count
    rank = (reduction_size - 1) // 2
    median_value = rank >= false_count

    false_indices = tl.load(first_false + base, mask=valid, other=9223372036854775807)
    true_indices = tl.load(first_true + base, mask=valid, other=9223372036854775807)
    first_false_idx = tl.min(false_indices, axis=0)
    first_true_idx = tl.min(true_indices, axis=0)
    first_match = tl.where(median_value, first_true_idx, first_false_idx)

    tl.store(values + row, median_value)
    tl.store(indices + row, first_match)


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_lastdim_sort_kernel(
    row_data,
    values,
    indices,
    WIDTH,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    base = row_data + row * WIDTH
    data = tl.load(base + cols, mask=valid, other=float("inf"))

    nan_mask = valid & (data != data)
    sortable = tl.where(nan_mask, float("inf"), data)
    ordered = tl.sort(sortable, descending=False)
    rank = (WIDTH - 1) // 2
    median_value = tl.sum(
        tl.where(cols == rank, ordered, tl.zeros_like(ordered)), axis=0
    )

    first_match = tl.argmax((valid & (data == median_value)).to(tl.int32), axis=0)
    nan_i32 = nan_mask.to(tl.int32)
    has_nan = tl.max(nan_i32, axis=0) != 0
    first_nan = tl.argmax(nan_i32, axis=0)
    nan_value = tl.load(base + first_nan, mask=has_nan, other=0.0)
    median_value = tl.where(has_nan, nan_value, median_value)
    first_match = tl.where(has_nan, first_nan, first_match)

    tl.store(values + row, median_value)
    tl.store(indices + row, first_match.to(tl.int64))


@libentry()
@triton.jit
def median_int_lastdim_select_kernel(
    row_data,
    values,
    indices,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    base = row_data + row * WIDTH
    data = tl.load(base + cols, mask=valid, other=0)

    dtype = row_data.dtype.element_ty
    high = _get_iinfo_val(dtype, return_max=True)
    low = _get_iinfo_val(dtype, return_max=False)
    # The bisection runs on int32 unless the data is int64: 64-bit vector compares
    # are much slower than int32 on GCU and the loop is entirely compares. lo/hi
    # stay int64 so `hi - lo` cannot overflow, and mid is narrowed back for the
    # vector compare (it always lies inside [row_min, row_max]).
    if dtype == tl.int64:
        work = data
        work_ty = tl.int64
    else:
        work = data.to(tl.int32)
        work_ty = tl.int32
    row_min = tl.min(tl.where(valid, work, high), axis=0).to(tl.int64)
    row_max = tl.max(tl.where(valid, work, low), axis=0).to(tl.int64)

    lo = row_min
    hi = row_max
    rank = (WIDTH - 1) // 2
    # Dynamic bisection: converges once lo==hi, so it exits early. When the value
    # range is much narrower than the full dtype width the iteration count drops
    # from a fixed SEARCH_STEPS to about log2(row_max-row_min+1).
    # SEARCH_STEPS is kept as an upper bound to avoid an infinite loop on a logic
    # error.
    steps = 0
    while (lo < hi) and (steps < SEARCH_STEPS):
        mid = lo + ((hi - lo) // 2)
        le_count = tl.sum((valid & (work <= mid.to(work_ty))).to(tl.int32), axis=0)
        take_left = le_count > rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)
        steps += 1

    median_value = lo.to(dtype)
    first_match = tl.argmax((valid & (data == median_value)).to(tl.int32), axis=0)
    tl.store(values + row, median_value)
    tl.store(indices + row, first_match.to(tl.int64))


@triton.jit
def _fp32_order_key(x):
    bits = x.to(tl.uint32, bitcast=True)
    signed = x.to(tl.int32, bitcast=True)
    sign = signed >> 31
    sign_mask = tl.full((), 0x80000000, dtype=tl.uint32)
    mask = sign_mask | sign.to(tl.uint32, bitcast=True)
    return bits ^ mask


@triton.jit
def _fp64_order_key(x):
    bits = x.to(tl.uint64, bitcast=True)
    signed = x.to(tl.int64, bitcast=True)
    sign = signed >> 63
    sign_mask = tl.full((), 1, dtype=tl.uint64) << 63
    mask = sign_mask | sign.to(tl.uint64, bitcast=True)
    return bits ^ mask


@triton.jit
def _f16_order_key(x):
    bits = x.to(tl.uint16, bitcast=True)
    signed = x.to(tl.int16, bitcast=True)
    sign = signed >> 15
    sign_mask = tl.full((), 0x8000, dtype=tl.uint16)
    mask = sign_mask | sign.to(tl.uint16, bitcast=True)
    return bits ^ mask


@triton.jit
def _int_order_key(x, KEY_BYTES: tl.constexpr, IS_UNSIGNED: tl.constexpr):
    """Monotonic uint64 key for an integer value restricted to its low
    KEY_BYTES bytes. Signed values flip the field's top bit so the unsigned
    byte order matches the numeric order; unsigned values pass through.
    Higher key bytes stay zero."""
    if IS_UNSIGNED:
        # Unsigned keys need no flip and no mask.
        return x.to(tl.int64).to(tl.uint64)
    top_bit = tl.full((), 1, dtype=tl.int64) << (8 * KEY_BYTES - 1)
    wide = x.to(tl.int64) ^ top_bit
    if KEY_BYTES == 8:
        # The field already spans the full 64 bits; masking would shift by 64.
        return wide.to(tl.uint64)
    field_mask = (tl.full((), 1, dtype=tl.uint64) << (8 * KEY_BYTES)) - 1
    return (wide.to(tl.uint64)) & field_mask


@triton.jit
def _radix_decode_8(key, IS_UNSIGNED: tl.constexpr):
    """uint8/int8 order key back to the original value. The signed key flips
    the byte's top bit (see _int_order_key), so undo exactly that flip."""
    lo8 = key.to(tl.uint8)
    if IS_UNSIGNED:
        return lo8.to(tl.int64)
    else:
        return (lo8 ^ 0x80).to(tl.int8, bitcast=True).to(tl.int64)


@triton.jit
def _radix_decode_16(key, DTYPE: tl.constexpr):
    """fp16/bf16/int16 order key back to the original value. Float keys were
    built with a full-field XOR for negatives (see _f16_order_key), so the
    inverse flips the complement field for key < 0x8000 and the sign bit for
    key >= 0x8000."""
    lo16 = key.to(tl.uint16)
    if DTYPE == tl.float16:
        bits = tl.where(lo16 >= 0x8000, lo16 ^ 0x8000, lo16 ^ 0xFFFF)
        return bits.to(tl.float16, bitcast=True)
    elif DTYPE == tl.bfloat16:
        bits = tl.where(lo16 >= 0x8000, lo16 ^ 0x8000, lo16 ^ 0xFFFF)
        return bits.to(tl.bfloat16, bitcast=True)
    else:
        mask = tl.full((), 0x8000, dtype=tl.uint16)
        return (lo16 ^ mask).to(tl.int16, bitcast=True).to(tl.int64)


@triton.jit
def _radix_decode_32(key, DTYPE: tl.constexpr):
    """fp32/int32 order key back to the original value (full-field XOR
    inversion for negative float keys, matching _fp32_order_key)."""
    lo32 = key.to(tl.uint32)
    if DTYPE == tl.float32:
        bits = tl.where(lo32 >= 0x80000000, lo32 ^ 0x80000000, lo32 ^ 0xFFFFFFFF)
        return bits.to(tl.float32, bitcast=True)
    else:
        mask = tl.full((), 0x80000000, dtype=tl.uint32)
        return (lo32 ^ mask).to(tl.int32, bitcast=True).to(tl.int64)


@triton.jit
def _radix_decode_f64(key):
    """fp64 order key back to the original value (full-field XOR inversion
    for negative keys, matching _fp64_order_key)."""
    sign_bit = tl.full((), 1, dtype=tl.uint64) << 63
    all_ones = tl.full((), -1, dtype=tl.int64).to(tl.uint64)
    bits = tl.where(key >= sign_bit, key ^ sign_bit, key ^ all_ones)
    return bits.to(tl.float64, bitcast=True)


# Order key width in bytes per input dtype for the chunked radix select; the
# key occupies the low bytes of a uint64 and higher bytes stay zero.
_RADIX_KEY_BYTES = {
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}

_RADIX_BINS = tl.constexpr(256)
_RADIX_BLOCK = 4096
_MAX_GRID_X = 65535


@libentry()
@triton.jit
def median_radix_hist_kernel(
    inp,
    bins,
    nan_index,
    prefix_ptr,
    n_elements,
    byte_idx: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    KEY_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One radix pass: per-element atomic histogram of the ``byte_idx``-th key
    byte over the elements whose already-resolved higher bytes equal the
    current prefix. Also records the first NaN's index for float inputs
    (ATen's median propagates NaN). ``grid.x`` is capped at 65535, so the
    host launches a grid-stride loop over all element tiles."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = tl.cdiv(n_elements, BLOCK)
    prefix = tl.load(prefix_ptr)
    lanes = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, num_blocks, num_pids):
        cols = block_id * BLOCK + lanes
        valid = cols < n_elements
        data = tl.load(inp + cols, mask=valid)

        if byte_idx == 0 and IS_FLOAT:
            nan_mask = valid & (data != data)
            first_nan = tl.min(tl.where(nan_mask, cols, n_elements), axis=0)
            if first_nan < n_elements:
                tl.atomic_min(nan_index, first_nan.to(tl.int64))

        if IS_FLOAT:
            if data.dtype == tl.float64:
                keys = _fp64_order_key(data)
            elif data.dtype == tl.float32:
                keys = _fp32_order_key(data).to(tl.uint64)
            else:
                keys = _f16_order_key(data).to(tl.uint64)
        else:
            if (
                (data.dtype == tl.uint8)
                or (data.dtype == tl.uint16)
                or (data.dtype == tl.uint32)
            ):
                keys = _int_order_key(data, KEY_BYTES, IS_UNSIGNED=True)
            else:
                keys = _int_order_key(data, KEY_BYTES, IS_UNSIGNED=False)
        if byte_idx == 0:
            # First pass: no resolved prefix yet, every element participates.
            active = valid
        else:
            resolved = keys >> (8 * (KEY_BYTES - byte_idx))
            active = valid & (resolved == prefix)
        byte = (keys >> (8 * (KEY_BYTES - 1 - byte_idx))) & 0xFF
        tl.atomic_add(bins + byte, 1, mask=active)


@libentry()
@triton.jit
def median_radix_locate_kernel(
    bins,
    prefix_ptr,
    rank_ptr,
    BIN_BLOCK: tl.constexpr,
):
    """Prefix-sum the 256 bins; the bin holding the current rank grows the
    resolved key prefix by that byte and demotes the rank to its offset inside
    the bin. Fully device-side: no host sync between passes."""
    offs = tl.arange(0, BIN_BLOCK)
    counts = tl.load(bins + offs, mask=offs < _RADIX_BINS, other=0)
    cum = tl.cumsum(counts, axis=0)
    rank = tl.load(rank_ptr)
    hits = (cum > rank) & (offs < _RADIX_BINS)
    chosen = tl.min(tl.where(hits, offs, _RADIX_BINS), axis=0)
    below = tl.min(tl.where(hits, cum - counts, 1 << 62), axis=0)

    prefix = tl.load(prefix_ptr)
    tl.store(prefix_ptr, (prefix << 8) | chosen.to(tl.uint64))
    tl.store(rank_ptr, rank - below)


@libentry()
@triton.jit
def median_radix_finalize_kernel(
    values,
    prefix_ptr,
    nan_index,
    n_elements,
    nan_value_ptr,
    DTYPE: tl.constexpr,
    KEY_BYTES: tl.constexpr,
    IS_UNSIGNED: tl.constexpr,
):
    """Emit the scalar result: the first NaN's value when one exists,
    otherwise the rank-r element decoded from its resolved order key."""
    target = tl.load(prefix_ptr)
    nan_idx = tl.load(nan_index)
    has_nan = nan_idx < n_elements
    out_ty = values.dtype.element_ty
    if has_nan:
        value = tl.load(nan_value_ptr).to(out_ty)
    elif KEY_BYTES == 8:
        if DTYPE == tl.float64:
            value = _radix_decode_f64(target).to(out_ty)
        else:
            mask = tl.full((), 1, dtype=tl.uint64) << 63
            value = (target ^ mask).to(tl.int64, bitcast=True).to(out_ty)
    elif KEY_BYTES == 4:
        value = _radix_decode_32(target, DTYPE).to(out_ty)
    elif KEY_BYTES == 2:
        value = _radix_decode_16(target, DTYPE).to(out_ty)
    else:
        value = _radix_decode_8(target, IS_UNSIGNED).to(out_ty)
    tl.store(values, value)


@libentry()
@triton.jit
def median_radix_gather_nan_kernel(
    inp,
    nan_index,
    nan_value,
    n_elements,
):
    idx = tl.load(nan_index)
    has_nan = idx < n_elements
    # Clamp before pointer arithmetic: the uninitialized sentinel (1 << 62)
    # overflows the address computation even though the load is masked.
    safe_idx = tl.where(has_nan, idx, 0)
    v = tl.load(inp + safe_idx, mask=has_nan, other=0.0)
    tl.store(nan_value, v)


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_f16_key_select_kernel(
    row_data,
    values,
    indices,
    WIDTH,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    base = row_data + row * WIDTH
    data = tl.load(base + cols, mask=valid, other=0.0)

    nan_mask = valid & (data != data)
    nan_i32 = nan_mask.to(tl.int32)
    has_nan = tl.max(nan_i32, axis=0) != 0

    finite = valid & ~nan_mask
    neg_inf_mask = finite & (data == -float("inf"))
    pos_inf_mask = finite & (data == float("inf"))
    real_finite = finite & ~(neg_inf_mask | pos_inf_mask)
    neg_inf_count = tl.sum(neg_inf_mask.to(tl.int32), axis=0)
    real_finite_count = tl.sum(real_finite.to(tl.int32), axis=0)

    rank = (WIDTH - 1) // 2
    search_rank = rank - neg_inf_count
    take_neg_inf = rank < neg_inf_count
    take_pos_inf = search_rank >= real_finite_count

    keys = _f16_order_key(data).to(tl.uint32)
    key_min_fill = tl.full((), 0xFFFF, dtype=tl.uint32)
    key_max_fill = tl.full((), 0, dtype=tl.uint32)
    row_min = tl.min(tl.where(real_finite, keys, key_min_fill), axis=0)
    row_max = tl.max(tl.where(real_finite, keys, key_max_fill), axis=0)
    has_real_finite = real_finite_count != 0
    row_min = tl.where(has_real_finite, row_min, 0)
    row_max = tl.where(has_real_finite, row_max, 0)

    lo = row_min
    hi = row_max
    for _ in tl.static_range(0, 16):
        mid = lo + ((hi - lo) >> 1)
        le_count = tl.sum((real_finite & (keys <= mid)).to(tl.int32), axis=0)
        take_left = le_count > search_rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)

    selected_key = lo
    key_match = real_finite & (keys == selected_key)
    # NaN / -inf / +inf / key hit all report "first matching index" and the value
    # at that index is the answer, so resolve the category once and use a single
    # argmax: the previous four argmax plus four masked loads cost ~10us at
    # BLOCK=4096, i.e. a fifth of the whole kernel.
    target = tl.where(
        has_nan,
        nan_mask,
        tl.where(
            take_neg_inf, neg_inf_mask, tl.where(take_pos_inf, pos_inf_mask, key_match)
        ),
    )
    first_match = tl.argmax(target.to(tl.int32), axis=0)
    selected_value = tl.load(base + first_match)
    tl.store(values + row, selected_value)
    tl.store(indices + row, first_match.to(tl.int64))


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_fp32_key_select_kernel(
    row_data,
    values,
    indices,
    WIDTH,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    base = row_data + row * WIDTH
    data = tl.load(base + cols, mask=valid, other=0.0)

    nan_mask = valid & (data != data)
    nan_i32 = nan_mask.to(tl.int32)
    has_nan = tl.max(nan_i32, axis=0) != 0

    keys = _fp32_order_key(data)
    finite = valid & ~nan_mask
    key_min_fill = tl.full((), 0xFFFF, dtype=tl.uint32)
    key_max_fill = tl.full((), 0, dtype=tl.uint32)

    # Two-stage select: first bisect on the high 16 bits of the key (<=16
    # reductions instead of the previous fixed 32), then pinpoint inside the hit
    # bucket with the low 16 bits. With consecutive data a bucket usually holds a
    # single element and takes the single-element fast path; with dense duplicates
    # it falls back to a full bisection, worst case equivalent to 32 single-stage
    # steps.
    keys_hi = keys >> 16
    lo = tl.min(tl.where(finite, keys_hi, key_min_fill), axis=0)
    hi = tl.max(tl.where(finite, keys_hi, key_max_fill), axis=0)
    rank = (WIDTH - 1) // 2
    # 16 fixed steps instead of a guarded while loop: the loop is always taken 16
    # times for real data, and the unrolled form avoids the per-step loop
    # bookkeeping on the scalar side.
    for _ in tl.static_range(0, 16):
        mid = lo + ((hi - lo) >> 1)
        le_count = tl.sum((finite & (keys_hi <= mid)).to(tl.int32), axis=0)
        take_left = le_count > rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)

    bucket = lo
    in_bucket = finite & (keys_hi == bucket)
    bucket_count = tl.sum(in_bucket.to(tl.int32), axis=0)
    if bucket_count == 1:
        key_match = in_bucket
    else:
        # Pinpoint inside the bucket: rank_in_bucket = global rank - elements below
        # the bucket
        below = tl.sum((finite & (keys_hi < bucket)).to(tl.int32), axis=0)
        rank = rank - below
        lo_low = 0
        hi_low = 0xFFFF
        guard = 0
        while (lo_low < hi_low) and (guard < 16):
            mid_low = lo_low + ((hi_low - lo_low) >> 1)
            le_low = tl.sum(
                (in_bucket & ((keys & 0xFFFF) <= mid_low)).to(tl.int32), axis=0
            )
            take_left = le_low > rank
            hi_low = tl.where(take_left, mid_low, hi_low)
            lo_low = tl.where(take_left, lo_low, mid_low + 1)
            guard += 1
        selected_key = (bucket << 16) | lo_low
        key_match = in_bucket & (keys == selected_key)
    # One argmax covers both the NaN case and the key hit: the value at the
    # returned index is the answer either way.
    target = tl.where(has_nan, nan_mask, key_match)
    first_match = tl.argmax(target.to(tl.int32), axis=0)
    selected_value = tl.load(base + first_match)
    tl.store(values + row, selected_value)
    tl.store(indices + row, first_match.to(tl.int64))


@libentry()
@triton.jit(do_not_specialize=["WIDTH"])
def median_fp64_key_select_kernel(
    row_data,
    values,
    indices,
    WIDTH,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    base = row_data + row * WIDTH
    data = tl.load(base + cols, mask=valid, other=0.0)

    nan_mask = valid & (data != data)
    nan_i64 = nan_mask.to(tl.int64)
    has_nan = tl.max(nan_i64, axis=0) != 0
    first_nan = tl.argmax(nan_i64, axis=0)
    nan_value = tl.load(base + first_nan, mask=has_nan, other=0.0)

    keys = _fp64_order_key(data)
    finite = valid & ~nan_mask
    key_min_fill = tl.full((), 0xFFFFFFFFFFFFFFFF, dtype=tl.uint64)
    key_max_fill = tl.full((), 0, dtype=tl.uint64)
    row_min = tl.min(tl.where(finite, keys, key_min_fill), axis=0)
    row_max = tl.max(tl.where(finite, keys, key_max_fill), axis=0)

    lo = row_min
    hi = row_max
    rank = (WIDTH - 1) // 2
    for _ in tl.static_range(0, 64):
        mid = lo + ((hi - lo) >> 1)
        le_count = tl.sum((finite & (keys <= mid)).to(tl.int32), axis=0)
        take_left = le_count > rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)

    selected_key = lo
    key_match = finite & (keys == selected_key)
    selected_key_first = tl.argmax(key_match.to(tl.int32), axis=0)
    selected_value = tl.load(base + selected_key_first)

    selected_value = tl.where(has_nan, nan_value, selected_value)
    first_match = tl.where(has_nan, first_nan, selected_key_first)
    tl.store(values + row, selected_value)
    tl.store(indices + row, first_match.to(tl.int64))


@libentry()
@triton.jit(do_not_specialize=["total_outputs", "reduction_size", "inner_size"])
def median_f16_strided_key_select_kernel(
    inp,
    values,
    indices,
    total_outputs,
    reduction_size,
    inner_size,
    BLOCK: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    out_offsets = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < total_outputs
    inner_offsets = out_offsets % inner_size
    outer_offsets = out_offsets // inner_size
    cols = tl.arange(0, BLOCK)
    valid = (cols[None, :] < reduction_size) & out_mask[:, None]
    offsets = (
        outer_offsets[:, None] * reduction_size * inner_size
        + cols[None, :] * inner_size
        + inner_offsets[:, None]
    )
    data = tl.load(inp + offsets, mask=valid, other=0.0)

    nan_mask = valid & (data != data)
    nan_i32 = nan_mask.to(tl.int32)
    has_nan = tl.max(nan_i32, axis=1) != 0
    first_nan = tl.argmax(nan_i32, axis=1)
    nan_value = tl.load(
        inp
        + outer_offsets * reduction_size * inner_size
        + first_nan * inner_size
        + inner_offsets,
        mask=out_mask,
        other=0.0,
    )

    keys = _f16_order_key(data).to(tl.uint32)
    finite = valid & ~nan_mask
    key_min_fill = tl.full((), 0xFFFF, dtype=tl.uint32)
    key_max_fill = tl.full((), 0, dtype=tl.uint32)
    row_min = tl.min(tl.where(finite, keys, key_min_fill), axis=1)
    row_max = tl.max(tl.where(finite, keys, key_max_fill), axis=1)

    lo = row_min
    hi = row_max
    rank = (reduction_size - 1) // 2
    for _ in tl.static_range(0, 16):
        mid = lo + ((hi - lo) >> 1)
        le_count = tl.sum((finite & (keys <= mid[:, None])).to(tl.int32), axis=1)
        take_left = le_count > rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)

    selected_key = lo
    key_match = finite & (keys == selected_key[:, None])
    selected_key_first = tl.argmax(key_match.to(tl.int32), axis=1)
    selected_value = tl.load(
        inp
        + outer_offsets * reduction_size * inner_size
        + selected_key_first * inner_size
        + inner_offsets,
        mask=out_mask,
        other=0.0,
    )

    selected_value = tl.where(has_nan, nan_value, selected_value)
    first_match = tl.where(has_nan, first_nan, selected_key_first)
    tl.store(values + out_offsets, selected_value, mask=out_mask)
    tl.store(indices + out_offsets, first_match.to(tl.int64), mask=out_mask)


@libentry()
@triton.jit(do_not_specialize=["total_outputs", "reduction_size", "inner_size"])
def median_fp32_strided_key_select_kernel(
    inp,
    values,
    indices,
    total_outputs,
    reduction_size,
    inner_size,
    BLOCK: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    out_offsets = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < total_outputs
    inner_offsets = out_offsets % inner_size
    outer_offsets = out_offsets // inner_size
    cols = tl.arange(0, BLOCK)
    valid = (cols[None, :] < reduction_size) & out_mask[:, None]
    offsets = (
        outer_offsets[:, None] * reduction_size * inner_size
        + cols[None, :] * inner_size
        + inner_offsets[:, None]
    )
    data = tl.load(inp + offsets, mask=valid, other=0.0)

    nan_mask = valid & (data != data)
    nan_i32 = nan_mask.to(tl.int32)
    has_nan = tl.max(nan_i32, axis=1) != 0
    first_nan = tl.argmax(nan_i32, axis=1)
    nan_value = tl.load(
        inp
        + outer_offsets * reduction_size * inner_size
        + first_nan * inner_size
        + inner_offsets,
        mask=out_mask,
        other=0.0,
    )

    keys = _fp32_order_key(data)
    finite = valid & ~nan_mask
    key_min_fill = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)
    key_max_fill = tl.full((), 0, dtype=tl.uint32)
    row_min = tl.min(tl.where(finite, keys, key_min_fill), axis=1)
    row_max = tl.max(tl.where(finite, keys, key_max_fill), axis=1)

    lo = row_min
    hi = row_max
    rank = (reduction_size - 1) // 2
    for _ in tl.static_range(0, 32):
        mid = lo + ((hi - lo) >> 1)
        le_count = tl.sum((finite & (keys <= mid[:, None])).to(tl.int32), axis=1)
        take_left = le_count > rank
        hi = tl.where(take_left, mid, hi)
        lo = tl.where(take_left, lo, mid + 1)

    selected_key = lo
    key_match = finite & (keys == selected_key[:, None])
    selected_key_first = tl.argmax(key_match.to(tl.int32), axis=1)
    selected_value = tl.load(
        inp
        + outer_offsets * reduction_size * inner_size
        + selected_key_first * inner_size
        + inner_offsets,
        mask=out_mask,
        other=0.0,
    )

    selected_value = tl.where(has_nan, nan_value, selected_value)
    first_match = tl.where(has_nan, first_nan, selected_key_first)
    tl.store(values + out_offsets, selected_value, mask=out_mask)
    tl.store(indices + out_offsets, first_match.to(tl.int64), mask=out_mask)


# Probe the named-tensor Python API once at import time. Builds that expose it
# (torch 2.11 and earlier) execute exactly the original code path; builds that
# removed it (torch 2.13 drops Tensor.names / rename / rename_ / refine_names
# and the aten::rename* schemas) fall back to the unnamed-tensor path instead of
# raising AttributeError from every median call.
_NAMED_TENSOR_API = all(
    hasattr(torch.Tensor, attr) for attr in ("names", "rename", "refine_names")
)


def _has_names(inp):
    return _NAMED_TENSOR_API and any(name is not None for name in inp.names)


def _anonymous(inp):
    return inp.rename(None) if _has_names(inp) else inp


def _canonical_dim(ndim, dim):
    lower = -1 if ndim == 0 else -ndim
    upper = 0 if ndim == 0 else ndim - 1
    if dim < lower or dim > upper:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{lower}, {upper}], but got {dim})"
        )
    return 0 if ndim == 0 else dim % ndim


def _name_to_dim(inp, dim):
    if not _NAMED_TENSOR_API:
        # Without the named-tensor API a tensor can never carry names, so a
        # name-based dim cannot be resolved. Fail loudly instead of surfacing an
        # AttributeError from the attribute probe below.
        raise RuntimeError(
            f"median cannot resolve the named dim {dim!r}: this torch build "
            "does not provide the named-tensor API"
        )
    if dim not in inp.names:
        raise RuntimeError(f"Name '{dim}' not found in Tensor{inp.names}.")
    return inp.names.index(dim)


def _kept_names(names, dim, keepdim):
    if names is None:
        return None
    if keepdim:
        return names
    return names[:dim] + names[dim + 1 :]


def _empty_result_value(inp):
    if inp.dtype.is_complex:
        out = torch.empty((), dtype=inp.dtype, device=inp.device)
        out.real.fill_(float("nan"))
        out.imag.zero_()
        return out
    if inp.dtype.is_floating_point:
        return torch.full((), float("nan"), dtype=inp.dtype, device=inp.device)
    if inp.dtype == torch.bool:
        return torch.ones((), dtype=inp.dtype, device=inp.device)
    if inp.dtype in (torch.int32, torch.int64):
        return torch.full(
            (), torch.iinfo(inp.dtype).min, dtype=inp.dtype, device=inp.device
        )
    return torch.zeros((), dtype=inp.dtype, device=inp.device)


def _raise_dim_dtype(dtype):
    dtype_names = {
        torch.bool: "Bool",
        torch.complex64: "ComplexFloat",
        torch.complex128: "ComplexDouble",
    }
    dtype_name = dtype_names.get(dtype, str(dtype).removeprefix("torch."))
    raise NotImplementedError(f'"median_out_impl" not implemented for {dtype_name!r}')


def _int_search_steps(dtype):
    if dtype in (torch.int8, torch.uint8):
        return 8
    if dtype == torch.int16:
        return 16
    if dtype == torch.int32:
        return 32
    if dtype == torch.int64:
        return 64
    raise NotImplementedError(f"median integer selection not implemented for {dtype}")


def _unsupported_width(dtype, width):
    raise NotImplementedError(
        f"median Triton selection not implemented for dtype {dtype} "
        f"with reduction width {width}"
    )


def _median_from_rows(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    if _use_f16_key_select(row_data.dtype, width):
        return _median_f16_key_select(row_data, output_shape, out_values)
    if _use_lastdim_sort(row_data.dtype, width):
        return _median_lastdim_sort(row_data, output_shape, out_values)
    if _use_fp32_key_select(row_data.dtype, width):
        return _median_fp32_key_select(row_data, output_shape, out_values)
    if _use_fp64_key_select(row_data.dtype, width):
        return _median_fp64_key_select(row_data, output_shape, out_values)
    if (
        width <= _INT_LASTDIM_SELECT_LIMIT
        and row_data.dtype in _INT_LASTDIM_SELECT_DTYPES
    ):
        return _median_int_lastdim_select(row_data, output_shape, out_values)
    _unsupported_width(row_data.dtype, width)


def _result_buffer(inp, output_shape, out_values):
    """Values buffer for one reduction result.

    ``median.out`` passes its own zero-dim tensor here so the kernel writes the
    result in place and no extra device copy is needed.
    """
    if out_values is not None:
        return out_values
    return torch.empty(output_shape, dtype=inp.dtype, device=inp.device)


def _median_small_flat(inp, out_values=None):
    value = _result_buffer(inp, (), out_values)
    block = triton.next_power_of_2(inp.numel())
    with torch_device_fn.device(inp.device):
        median_small_flat_kernel[(1,)](
            inp.reshape(-1),
            value,
            inp.numel(),
            BLOCK=block,
            num_warps=min(8, max(4, block // 32)),
        )
    return value


def _median_bool_flat(inp, out_values=None):
    width = inp.numel()
    block = _BOOL_FLAT_BLOCK
    num_blocks = triton.cdiv(width, block)
    counts = torch.empty((num_blocks,), dtype=torch.int64, device=inp.device)
    value = _result_buffer(inp, (), out_values)
    with torch_device_fn.device(inp.device):
        median_bool_count_kernel[(num_blocks,)](
            inp.reshape(-1),
            counts,
            width,
            BLOCK=block,
            num_warps=4,
        )
        while counts.numel() > _BOOL_COUNT_REDUCE_BLOCK:
            reduced_blocks = triton.cdiv(counts.numel(), _BOOL_COUNT_REDUCE_BLOCK)
            reduced = torch.empty(
                (reduced_blocks,), dtype=torch.int64, device=inp.device
            )
            median_bool_reduce_counts_kernel[(reduced_blocks,)](
                counts,
                reduced,
                counts.numel(),
                BLOCK=_BOOL_COUNT_REDUCE_BLOCK,
                num_warps=4,
            )
            counts = reduced
        count_block = triton.next_power_of_2(counts.numel())
        median_bool_from_counts_kernel[(1,)](
            counts,
            value,
            width,
            counts.numel(),
            BLOCK=count_block,
            num_warps=min(8, max(1, count_block // 32)),
        )
    return value


def _median_bool_dim(inp, dim, output_shape):
    reduction_size = inp.shape[dim]
    inner_size = math.prod(inp.shape[dim + 1 :])
    total_outputs = math.prod(output_shape)
    values = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=inp.device)
    block = _BOOL_FLAT_BLOCK
    chunks = triton.cdiv(reduction_size, block)
    chunk_shape = (total_outputs, chunks)
    counts = torch.empty(chunk_shape, dtype=torch.int64, device=inp.device)
    first_false = torch.empty(chunk_shape, dtype=torch.int64, device=inp.device)
    first_true = torch.empty(chunk_shape, dtype=torch.int64, device=inp.device)

    with torch_device_fn.device(inp.device):
        median_bool_dim_count_chunks_kernel[(total_outputs * chunks,)](
            inp,
            counts.reshape(-1),
            first_false.reshape(-1),
            first_true.reshape(-1),
            total_outputs,
            reduction_size,
            inner_size,
            chunks_per_output=chunks,
            BLOCK=block,
            num_warps=4,
        )
        while chunks > _BOOL_COUNT_REDUCE_BLOCK:
            reduced_chunks = triton.cdiv(chunks, _BOOL_COUNT_REDUCE_BLOCK)
            reduced_shape = (total_outputs, reduced_chunks)
            reduced_counts = torch.empty(
                reduced_shape, dtype=torch.int64, device=inp.device
            )
            reduced_first_false = torch.empty(
                reduced_shape, dtype=torch.int64, device=inp.device
            )
            reduced_first_true = torch.empty(
                reduced_shape, dtype=torch.int64, device=inp.device
            )
            median_bool_dim_reduce_chunks_kernel[(total_outputs, reduced_chunks)](
                counts.reshape(-1),
                first_false.reshape(-1),
                first_true.reshape(-1),
                reduced_counts.reshape(-1),
                reduced_first_false.reshape(-1),
                reduced_first_true.reshape(-1),
                input_chunks=chunks,
                output_chunks=reduced_chunks,
                BLOCK=_BOOL_COUNT_REDUCE_BLOCK,
                num_warps=4,
            )
            counts = reduced_counts
            first_false = reduced_first_false
            first_true = reduced_first_true
            chunks = reduced_chunks

        finish_block = triton.next_power_of_2(chunks)
        median_bool_dim_finish_kernel[(total_outputs,)](
            counts.reshape(-1),
            first_false.reshape(-1),
            first_true.reshape(-1),
            values.reshape(-1),
            indices.reshape(-1),
            reduction_size,
            chunks_per_output=chunks,
            BLOCK=finish_block,
            num_warps=min(8, max(1, finish_block // 32)),
        )
    return values, indices


def _median_lastdim_sort(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = _result_buffer(row_data, output_shape, out_values)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    block = triton.next_power_of_2(width)
    num_warps = 8 if rows == 1 and block >= 1024 else min(8, max(4, block // 512))
    with torch_device_fn.device(row_data.device):
        median_lastdim_sort_kernel[(rows,)](
            row_data.reshape(rows, width),
            values.reshape(rows),
            indices.reshape(rows),
            width,
            BLOCK=block,
            num_warps=num_warps,
        )
    return values, indices


def _use_lastdim_sort(dtype, width):
    if dtype == torch.bfloat16:
        return width <= _BF16_LASTDIM_SORT_LIMIT
    if dtype == torch.float16:
        return width <= _LASTDIM_SORT_LIMIT
    return False


def _use_f16_key_select(dtype, width):
    return (
        dtype in _F16_KEY_SELECT_DTYPES
        and _F16_KEY_SELECT_MIN <= width <= _F16_KEY_SELECT_LIMIT
    )


def _use_fp32_key_select(dtype, width):
    return (
        dtype == torch.float32
        and _FP32_KEY_SELECT_MIN <= width <= _FP32_KEY_SELECT_LIMIT
    )


def _use_fp64_key_select(dtype, width):
    return (
        dtype == torch.float64
        and _FP64_KEY_SELECT_MIN <= width <= _FP64_KEY_SELECT_LIMIT
    )


def _use_strided_select(dtype, width):
    return _STRIDED_SELECT_MIN <= width <= _STRIDED_SELECT_LIMIT and dtype in (
        _F16_KEY_SELECT_DTYPES | {torch.float32}
    )


def _narrow_width_prefers_select(dtype, width):
    """Narrow rows are cheaper through binary select than through the sort-based
    direct-dim kernel once the row width outgrows a 64-wide bitonic network."""
    if width <= _INT_DIRECT_SORT_MAX_WIDTH:
        return False
    return (
        dtype in _INT_LASTDIM_SELECT_DTYPES
        or _use_f16_key_select(dtype, width)
        or _use_fp32_key_select(dtype, width)
    )


def _use_float_key_select(dtype, width):
    return (
        _use_f16_key_select(dtype, width)
        or _use_fp32_key_select(dtype, width)
        or _use_fp64_key_select(dtype, width)
    )


def _median_float_key_select_rows(row_data, output_shape, out_values=None):
    if _use_f16_key_select(row_data.dtype, row_data.shape[-1]):
        return _median_f16_key_select(row_data, output_shape, out_values)
    if _use_fp32_key_select(row_data.dtype, row_data.shape[-1]):
        # row_data is contiguous, so the last dim is the reduction dim.
        return _median_fp32_lastdim_select(row_data, output_shape, out_values)
    return _median_fp64_key_select(row_data, output_shape, out_values)


def _median_float_key_select_dim(work, dim, output_shape, keepdim):
    if dim == work.ndim - 1:
        return _median_float_key_select_rows(work.contiguous(), output_shape)
    if work.is_contiguous() and work.dtype in (
        _F16_KEY_SELECT_DTYPES | {torch.float32}
    ):
        if work.dtype in _F16_KEY_SELECT_DTYPES:
            return _median_f16_strided_key_select(work, dim, output_shape)
        return _median_fp32_strided_key_select(work, dim, output_shape)

    rows = torch.movedim(work, dim, -1).contiguous()
    row_output_shape = rows.shape[:-1]
    values, indices = _median_float_key_select_rows(rows, row_output_shape)
    if keepdim:
        values = torch.movedim(values.unsqueeze(-1), -1, dim)
        indices = torch.movedim(indices.unsqueeze(-1), -1, dim)
    return values, indices


def _median_int_lastdim_select(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = _result_buffer(row_data, output_shape, out_values)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    block = triton.next_power_of_2(width)
    search_steps = _int_search_steps(row_data.dtype)
    with torch_device_fn.device(row_data.device):
        median_int_lastdim_select_kernel[(rows,)](
            row_data.reshape(rows, width),
            values.reshape(rows),
            indices.reshape(rows),
            WIDTH=width,
            BLOCK=block,
            SEARCH_STEPS=search_steps,
            num_warps=min(8, max(4, block // 512)),
        )
    return values, indices


def _median_f16_key_select(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = _result_buffer(row_data, output_shape, out_values)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    block = triton.next_power_of_2(width)
    num_warps = 1 if block <= 1024 else 2 if block <= 2048 else 4
    row_data_2d = row_data.reshape(rows, width)
    values_1d = values.reshape(rows)
    indices_1d = indices.reshape(rows)
    with torch_device_fn.device(row_data.device):
        for start in range(0, rows, 65535):
            end = min(start + 65535, rows)
            median_f16_key_select_kernel[(end - start,)](
                row_data_2d[start:end],
                values_1d[start:end],
                indices_1d[start:end],
                width,
                BLOCK=block,
                num_warps=num_warps,
            )
    return values, indices


def _median_f16_strided_key_select(inp, dim, output_shape):
    reduction_size = inp.shape[dim]
    inner_size = math.prod(inp.shape[dim + 1 :])
    total_outputs = math.prod(output_shape)
    values = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=inp.device)
    block = triton.next_power_of_2(reduction_size)
    block_out = _select_block_out(block)
    num_warps = 1 if block <= 1024 else 2 if block <= 2048 else 4
    with torch_device_fn.device(inp.device):
        median_f16_strided_key_select_kernel[(triton.cdiv(total_outputs, block_out),)](
            inp,
            values.reshape(-1),
            indices.reshape(-1),
            total_outputs,
            reduction_size,
            inner_size,
            BLOCK=block,
            BLOCK_OUT=block_out,
            num_warps=num_warps,
        )
    return values, indices


def _median_fp32_key_select(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = _result_buffer(row_data, output_shape, out_values)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    block = triton.next_power_of_2(width)
    num_warps = 2 if block <= 1024 else 8
    with torch_device_fn.device(row_data.device):
        median_fp32_key_select_kernel[(rows,)](
            row_data.reshape(rows, width),
            values.reshape(rows),
            indices.reshape(rows),
            width,
            BLOCK=block,
            num_warps=num_warps,
        )
    return values, indices


def _median_fp64_key_select(row_data, output_shape, out_values=None):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = _result_buffer(row_data, output_shape, out_values)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    block = triton.next_power_of_2(width)
    num_warps = 2 if block <= 1024 else 8
    with torch_device_fn.device(row_data.device):
        median_fp64_key_select_kernel[(rows,)](
            row_data.reshape(rows, width),
            values.reshape(rows),
            indices.reshape(rows),
            width,
            BLOCK=block,
            num_warps=num_warps,
        )
    return values, indices


def _median_fp32_strided_key_select(inp, dim, output_shape):
    reduction_size = inp.shape[dim]
    inner_size = math.prod(inp.shape[dim + 1 :])
    total_outputs = math.prod(output_shape)
    values = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=inp.device)
    block = triton.next_power_of_2(reduction_size)
    block_out = _select_block_out(block)
    num_warps = 2 if block <= 1024 else 8
    with torch_device_fn.device(inp.device):
        median_fp32_strided_key_select_kernel[(triton.cdiv(total_outputs, block_out),)](
            inp,
            values.reshape(-1),
            indices.reshape(-1),
            total_outputs,
            reduction_size,
            inner_size,
            BLOCK=block,
            BLOCK_OUT=block_out,
            num_warps=num_warps,
        )
    return values, indices


def _median_fp32_lastdim_select(inp, output_shape, out_values=None):
    # Last-dim reduction via the tiled strided kernel: several rows share one
    # program, which overlaps the ~32 dependent select reductions. Above the
    # measured crossover, and for very few rows (the strided kernel pads them
    # up to BLOCK_OUT rows per program), the one-row-per-program kernel is
    # cheaper: measured on GCU400 one row of width 2/64/256/1024 costs
    # 16-18 us dense against 360-450 us strided.
    block = triton.next_power_of_2(inp.shape[-1])
    rows = inp.numel() // inp.shape[-1]
    if block > _SELECT_LASTDIM_STRIDED_MAX_BLOCK or rows <= _SELECT_DENSE_ROWS_LIMIT:
        return _median_fp32_key_select(inp, output_shape, out_values)
    return _median_fp32_strided_key_select(inp, inp.ndim - 1, output_shape)


def _median_direct_dim(inp, dim, output_shape):
    reduction_size = inp.shape[dim]
    inner_size = math.prod(inp.shape[dim + 1 :])
    total_outputs = math.prod(output_shape)
    values = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=inp.device)
    block_n = triton.next_power_of_2(reduction_size)
    if block_n >= 128:
        block_out = 2
        num_warps = 8 if inp.dtype in (torch.int32, torch.int64) else 4
    else:
        # Narrow sorts are dominated by the bitonic network, not by the loads:
        # each warp runs many rows through the same compare-exchange stages, so
        # a wide BLOCK_OUT is nearly free. Measured on GCU400 (32 x 384 x 128,
        # dim=0, fp32): BLOCK_OUT 16 -> 22.6 ms, 128 -> 4.0 ms.
        block_out = max(16, min(128, _SELECT_TILE_ELEMENTS * 3 // block_n))
        num_warps = 1
    with torch_device_fn.device(inp.device):
        median_small_dim_kernel[(triton.cdiv(total_outputs, block_out),)](
            inp,
            values.reshape(-1),
            indices.reshape(-1),
            total_outputs,
            reduction_size,
            inner_size,
            BLOCK_N=block_n,
            BLOCK_OUT=block_out,
            num_warps=num_warps,
        )
    return values, indices


def _copy_out(src, out, name):
    if out.device != src.device:
        raise RuntimeError(
            f"Expected {name} tensor to have device {src.device}, "
            f"but got {out.device} instead"
        )
    if out.dtype != src.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {src.dtype}, but got {out.dtype}"
        )
    out.resize_as_(src)
    out.copy_(src)
    return out


# ---------------------------------------------------------------------------
# Autograd support
#
# The GCU400 forward kernels only produce values/indices, so the two ATen
# backward paths have to live in the backend as well:
#   * global median -- the scalar gradient is spread evenly over every element
#     equal to the median (NaNs match a NaN median);
#   * median(dim)   -- the gradient is gathered back to the saved index of each
#     slice (value_selecting_reduction_backward).
# Both backwards are pure streaming kernels, so they use the GCU400 grid-stride
# shape (48 resident programs, wide tiles) instead of one CTA per 1K elements.
# ---------------------------------------------------------------------------

_MEDIAN_BWD_SINGLE_LIMIT = 8192
_MEDIAN_BWD_GRID = 48
_MEDIAN_BWD_TILE = 8192
_MEDIAN_BWD_DIM_TILE = 16384
_MEDIAN_BWD_LAUNCH_CACHE = {}


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def median_backward_single_kernel(
    inp,
    grad_output,
    value,
    out,
    n_elements,
    BLOCK: tl.constexpr,
):
    """One-program ``evenly_distribute_backward`` for a small flat reduction."""
    offsets = tl.arange(0, BLOCK)
    valid = offsets < n_elements
    # The two 0-D loads are issued first so their latency overlaps the bulk
    # input loads and the cross-lane reduction.
    grad = tl.load(grad_output)
    median_value = tl.load(value)
    data = tl.load(inp + offsets, mask=valid, other=0.0)
    nan_value = median_value != median_value
    # Keep the predicate arithmetic in int32: mixing the int1 tensor predicate
    # with the scalar NaN flag and the mask through bitwise boolean ops
    # miscompiles on the GCU400 backend for this kernel.
    match = (data == median_value).to(tl.int32)
    match += (data != data).to(tl.int32) * nan_value.to(tl.int32)
    match *= valid.to(tl.int32)
    count = tl.sum(match, axis=0)
    scale = grad / count.to(grad.dtype)
    tl.store(out + offsets, scale * match.to(grad.dtype), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def median_backward_count_kernel(
    inp,
    value,
    count,
    n_elements,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    median_value = tl.load(value)
    nan_value = median_value != median_value
    num_tile = (n_elements + BLOCK - 1) // BLOCK
    partial = 0
    for tile_id in tl.range(pid, num_tile, GRID):
        offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < n_elements
        data = tl.load(inp + offsets, mask=valid, other=0.0)
        match = (data == median_value).to(tl.int32)
        match += (data != data).to(tl.int32) * nan_value.to(tl.int32)
        match *= valid.to(tl.int32)
        partial += tl.sum(match, axis=0)
    # One atomic per program instead of one per tile keeps the scalar counter
    # contention negligible.
    tl.atomic_add(count, partial)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def median_backward_write_kernel(
    inp,
    grad_output,
    value,
    count,
    out,
    n_elements,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    median_value = tl.load(value)
    nan_value = median_value != median_value
    grad = tl.load(grad_output)
    total = tl.load(count)
    scale = grad / total.to(grad.dtype)
    num_tile = (n_elements + BLOCK - 1) // BLOCK
    for tile_id in tl.range(pid, num_tile, GRID):
        offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < n_elements
        data = tl.load(inp + offsets, mask=valid, other=0.0)
        match = (data == median_value).to(tl.int32)
        match += (data != data).to(tl.int32) * nan_value.to(tl.int32)
        match *= valid.to(tl.int32)
        tl.store(out + offsets, scale * match.to(grad.dtype), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["total_elements", "reduction_size", "inner_size"])
def median_dim_backward_kernel(
    grad_values,
    indices,
    out,
    total_elements,
    reduction_size,
    inner_size,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    """Gather-style ``value_selecting_reduction_backward``.

    Every input-gradient element is written, so no separate zero-fill launch is
    needed: an element keeps ``grad_values`` only when its offset along ``dim``
    equals the median index the forward saved for that slice.
    """
    pid = tl.program_id(0)
    num_tile = (total_elements + BLOCK - 1) // BLOCK
    for tile_id in tl.range(pid, num_tile, GRID):
        offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < total_elements
        inner_offsets = offsets % inner_size
        outer_offsets = offsets // (reduction_size * inner_size)
        dim_offsets = (offsets // inner_size) % reduction_size
        src = outer_offsets * inner_size + inner_offsets
        grad = tl.load(grad_values + src, mask=valid, other=0.0)
        grad_indices = tl.load(indices + src, mask=valid, other=0)
        tl.store(
            out + offsets,
            grad * (dim_offsets == grad_indices).to(grad.dtype),
            mask=valid,
        )


def _median_backward_launch_config(n_elements):
    """Launch shape for the single-program kernel, memoized per reduction size."""
    config = _MEDIAN_BWD_LAUNCH_CACHE.get(n_elements)
    if config is None:
        block = triton.next_power_of_2(n_elements)
        config = (block, min(32, max(1, block // 128)))
        _MEDIAN_BWD_LAUNCH_CACHE[n_elements] = config
    return config


def _median_backward(grad_output, src, value):
    n_elements = src.numel()
    grad_input = torch.empty_like(src)
    if n_elements == 0:
        return grad_input
    if n_elements <= _MEDIAN_BWD_SINGLE_LIMIT:
        block, num_warps = _median_backward_launch_config(n_elements)
        with torch_device_fn.device(src.device):
            median_backward_single_kernel[(1,)](
                src,
                grad_output,
                value,
                grad_input,
                n_elements,
                BLOCK=block,
                num_warps=num_warps,
            )
        return grad_input
    tile = _MEDIAN_BWD_TILE
    grid = (min(_MEDIAN_BWD_GRID, triton.cdiv(n_elements, tile)),)
    count = torch.zeros((), dtype=torch.int32, device=src.device)
    with torch_device_fn.device(src.device):
        median_backward_count_kernel[grid](
            src,
            value,
            count,
            n_elements,
            BLOCK=tile,
            GRID=grid[0],
            num_warps=4,
        )
        median_backward_write_kernel[grid](
            src,
            grad_output,
            value,
            count,
            grad_input,
            n_elements,
            BLOCK=tile,
            GRID=grid[0],
            num_warps=4,
        )
    return grad_input


def _median_dim_backward(grad_values, indices, input_shape, reduction_size, inner_size):
    if len(input_shape) == 0:
        # 0-dim input: median(x, dim=0) is the identity, so is its gradient
        return grad_values.clone()
    grad_input = torch.empty(
        input_shape, dtype=grad_values.dtype, device=grad_values.device
    )
    total_elements = grad_input.numel()
    if total_elements == 0:
        return grad_input
    grad_values = grad_values.contiguous()
    indices = indices.contiguous()
    tile = (
        _MEDIAN_BWD_DIM_TILE
        if total_elements > _MEDIAN_BWD_DIM_TILE
        else (max(1024, triton.next_power_of_2(total_elements)))
    )
    grid = (min(_MEDIAN_BWD_GRID, triton.cdiv(total_elements, tile)),)
    with torch_device_fn.device(grad_values.device):
        median_dim_backward_kernel[grid](
            grad_values,
            indices,
            grad_input,
            total_elements,
            reduction_size,
            inner_size,
            BLOCK=tile,
            GRID=grid[0],
            num_warps=4,
        )
    return grad_input


class _MedianGlobal(torch.autograd.Function):
    """Autograd entry for the global reduction ``median``."""

    @staticmethod
    def forward(ctx, inp):
        contiguous = _anonymous(inp).contiguous()
        value = _median_flat(contiguous)
        ctx.save_for_backward(contiguous, value)
        return value

    @staticmethod
    def backward(ctx, grad_output):
        contiguous, value = ctx.saved_tensors
        return _median_backward(grad_output, contiguous, value)


class _MedianDimFn(torch.autograd.Function):
    """Autograd entry for ``median(input, dim, keepdim)``.

    ``indices`` is an integer output and carries no gradient; the gradient of
    ``values`` is scattered back to the element each saved index selected.
    """

    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        values, indices = _median_dim_forward(inp, dim, keepdim)
        dim_int = _name_to_dim(inp, dim) if isinstance(dim, str) else dim
        dim_int = _canonical_dim(inp.ndim, dim_int)
        ctx.input_shape = tuple(inp.shape)
        ctx.reduction_size = inp.shape[dim_int] if inp.ndim else 0
        ctx.inner_size = math.prod(inp.shape[dim_int + 1 :]) if inp.ndim else 1
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        (indices,) = ctx.saved_tensors
        grad_input = _median_dim_backward(
            grad_values,
            indices,
            ctx.input_shape,
            ctx.reduction_size,
            ctx.inner_size,
        )
        return grad_input, None, None


def median(inp):
    logger.debug("GEMS_ENFLAME_GCU400 MEDIAN")
    if torch.is_grad_enabled() and inp.requires_grad:
        return _MedianGlobal.apply(inp)
    return _median_flat(inp)


def _median_flat(inp, dest=None):
    """Median over all elements; writes the result into ``dest`` when given."""
    inp = _anonymous(inp)
    if inp.numel() == 0:
        empty_value = _empty_result_value(inp)
        if dest is not None:
            return _copy_out(empty_value, dest, "out")
        return empty_value
    if inp.dtype.is_complex:
        raise RuntimeError("Sort does not support complex dtypes on CPU")
    if inp.numel() == 1:
        if dest is not None:
            return _median_small_flat(inp, dest)
        return inp.reshape(()).clone()

    flat = inp.contiguous().reshape(-1)
    row_data = flat.reshape(1, inp.numel())
    if _use_float_key_select(inp.dtype, inp.numel()):
        values, _ = _median_float_key_select_rows(row_data, (), dest)
        return values.reshape(())
    if inp.dtype == torch.bool:
        return _median_bool_flat(flat, dest)
    if (
        inp.numel() <= _DIRECT_FLAT_LIMIT
        and inp.dtype in _INT_LASTDIM_SELECT_DTYPES
        and inp.numel() >= _INT_SELECT_MIN_WIDTH
    ):
        # Small integer tensors use binary key-select: a single-block bitonic
        # tl.sort is very expensive on GCU (measured ~2ms for 256 int32 elements),
        # while binary select needs only a few reductions.
        # Below width 16 tl.sort is cheaper again, so small_flat is still used.
        values, _ = _median_int_lastdim_select(row_data, (), dest)
        return values.reshape(())
    if inp.dtype in _DIRECT_REDUCTION_DTYPES and inp.numel() <= _DIRECT_FLAT_LIMIT:
        return _median_small_flat(flat, dest)

    if inp.dtype in _FLAT_SORT_DTYPES and inp.numel() <= _FLAT_SORT_LIMIT:
        values, _ = _median_lastdim_sort(row_data, (), dest)
    elif _use_fp32_key_select(inp.dtype, inp.numel()):
        values, _ = _median_fp32_key_select(row_data, (), dest)
    elif _use_fp64_key_select(inp.dtype, inp.numel()):
        values, _ = _median_fp64_key_select(row_data, (), dest)
    elif (
        inp.numel() <= _INT_LASTDIM_SELECT_LIMIT
        and inp.dtype in _INT_LASTDIM_SELECT_DTYPES
    ):
        values, _ = _median_int_lastdim_select(row_data, (), dest)
    elif inp.dtype in _RADIX_KEY_BYTES:
        return _median_radix_flat(flat, dest)
    else:
        values, _ = _median_from_rows(row_data, (), dest)
    return values.reshape(())


def _median_radix_flat(flat, dest=None):
    """Median of a flat tensor of any length via a chunked radix select.

    The single-block key-select paths cap the row width at 16384 elements
    (BLOCK = next_power_of_2(width) no longer fits); this path resolves the
    rank-``(n-1)//2`` element one key byte per pass instead, so any flat
    length works. Each pass histograms 256 key-byte bins with per-element
    atomics, then a single-block locate step advances the resolved key
    prefix and demotes the rank -- all device-side, no host sync between
    passes. NaN follows ATen: the first NaN's value wins.
    """
    n = flat.numel()
    dtype = flat.dtype
    key_bytes = _RADIX_KEY_BYTES[dtype]
    is_float = dtype.is_floating_point

    device = flat.device
    bins = torch.zeros((_RADIX_BINS,), dtype=torch.int64, device=device)
    prefix = torch.zeros((), dtype=torch.int64, device=device)
    rank = torch.full((), (n - 1) // 2, dtype=torch.int64, device=device)
    nan_index = torch.full((), 1 << 62, dtype=torch.int64, device=device)
    nan_value = torch.empty((), dtype=dtype, device=device)
    values = _result_buffer(flat, (), dest)

    grid = (min(triton.cdiv(n, _RADIX_BLOCK), _MAX_GRID_X),)
    with torch_device_fn.device(device):
        for byte_idx in range(key_bytes):
            bins.zero_()
            median_radix_hist_kernel[grid](
                flat,
                bins,
                nan_index,
                prefix,
                n,
                byte_idx=byte_idx,
                IS_FLOAT=is_float,
                KEY_BYTES=key_bytes,
                BLOCK=_RADIX_BLOCK,
                num_warps=8,
            )
            median_radix_locate_kernel[(1,)](
                bins,
                prefix,
                rank,
                BIN_BLOCK=_RADIX_BINS,
            )
        # Materialize the first NaN's value for the finalize kernel; reading
        # it via a masked load keyed on the device-side index would race with
        # the has_nan decision inside the kernel itself.
        median_radix_gather_nan_kernel[(1,)](
            flat,
            nan_index,
            nan_value,
            n,
        )
        tl_dtype = {
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
            torch.float64: tl.float64,
            torch.int8: tl.int8,
            torch.uint8: tl.uint8,
            torch.int16: tl.int16,
            torch.int32: tl.int32,
            torch.int64: tl.int64,
        }[dtype]
        median_radix_finalize_kernel[(1,)](
            values,
            prefix,
            nan_index,
            n,
            nan_value,
            DTYPE=tl_dtype,
            KEY_BYTES=key_bytes,
            IS_UNSIGNED=(dtype is torch.uint8),
        )
    return values


def median_out(inp, *, out):
    logger.debug("GEMS_ENFLAME_GCU400 MEDIAN.OUT")
    if out.device != inp.device:
        raise RuntimeError(
            f"Expected out tensor to have device {inp.device}, "
            f"but got {out.device} instead"
        )
    if out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype}"
        )
    if out.numel() != 1:
        # aten resizes the out tensor to the scalar result shape; one element is
        # all the kernel needs, so shrink first and reshape afterwards.
        out.resize_as_(torch.empty((), dtype=out.dtype, device=out.device))
    # Kernel writes straight into `out`: no extra device copy, which used to
    # cost more than the median kernel itself for small inputs. Note that
    # ``resize_([])`` is a no-op on the GCU400 backend, so the scalar out shape
    # is restored with ``resize_as_`` on the already computed scalar result.
    flat_result = _median_flat(inp, out.reshape(()))
    out.resize_as_(flat_result.reshape(()))
    return out


def median_dim(inp, dim=0, keepdim=False):
    logger.debug("GEMS_ENFLAME_GCU400 MEDIAN.DIM")
    if torch.is_grad_enabled() and inp.requires_grad:
        return _MedianDimFn.apply(inp, dim, keepdim)
    return _median_dim_forward(inp, dim, keepdim)


def _median_dim_forward(inp, dim=0, keepdim=False):
    if isinstance(dim, str):
        dim = _name_to_dim(inp, dim)
    dim = _canonical_dim(inp.ndim, dim)
    names = inp.names if _has_names(inp) else None
    work = _anonymous(inp)

    if work.ndim == 0:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        return MedianResult(
            values=work.clone(),
            indices=torch.zeros((), dtype=torch.int64, device=work.device),
        )

    if work.shape[dim] == 0:
        raise IndexError(
            f"median(): Expected reduction dim {dim} to have non-zero size."
        )

    output_shape = list(work.shape)
    if keepdim:
        output_shape[dim] = 1
    else:
        del output_shape[dim]
    output_names = _kept_names(names, dim, keepdim)

    if work.numel() == 0:
        values = torch.empty(output_shape, dtype=work.dtype, device=work.device)
        indices = torch.empty(output_shape, dtype=torch.int64, device=work.device)
    else:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        if work.dtype == torch.bool:
            values, indices = _median_bool_dim(work.contiguous(), dim, output_shape)
        elif _use_float_key_select(work.dtype, work.shape[dim]) and not (
            dim != work.ndim - 1 and work.shape[dim] <= _INT_DIRECT_SORT_MAX_WIDTH
        ):
            values, indices = _median_float_key_select_dim(
                work, dim, output_shape, keepdim
            )
        elif (
            work.shape[dim] <= _DIRECT_REDUCTION_LIMIT
            and work.dtype in _DIRECT_REDUCTION_DTYPES
            and not _narrow_width_prefers_select(work.dtype, work.shape[dim])
        ):
            values, indices = _median_direct_dim(work.contiguous(), dim, output_shape)
        elif (
            dim != work.ndim - 1
            and work.is_contiguous()
            and _use_strided_select(work.dtype, work.shape[dim])
        ):
            if work.dtype in _F16_KEY_SELECT_DTYPES:
                values, indices = _median_f16_strided_key_select(
                    work, dim, output_shape
                )
            elif work.dtype == torch.float32:
                values, indices = _median_fp32_strided_key_select(
                    work, dim, output_shape
                )
        elif dim == work.ndim - 1 and _use_f16_key_select(work.dtype, work.shape[dim]):
            values, indices = _median_f16_key_select(work.contiguous(), output_shape)
        elif dim == work.ndim - 1 and _use_lastdim_sort(work.dtype, work.shape[dim]):
            values, indices = _median_lastdim_sort(work.contiguous(), output_shape)
        elif dim == work.ndim - 1 and _use_fp32_key_select(work.dtype, work.shape[dim]):
            values, indices = _median_fp32_lastdim_select(
                work.contiguous(), output_shape
            )
        elif dim == work.ndim - 1 and _use_fp64_key_select(work.dtype, work.shape[dim]):
            values, indices = _median_fp64_key_select(work.contiguous(), output_shape)
        elif (
            dim == work.ndim - 1
            and work.shape[dim] <= _INT_LASTDIM_SELECT_LIMIT
            and work.dtype in _INT_LASTDIM_SELECT_DTYPES
        ):
            values, indices = _median_int_lastdim_select(
                work.contiguous(), output_shape
            )
        else:
            rows = torch.movedim(work, dim, -1).contiguous()
            row_output_shape = rows.shape[:-1]
            row_width = rows.shape[-1]
            if _use_f16_key_select(rows.dtype, row_width):
                values, indices = _median_f16_key_select(rows, row_output_shape)
            elif _use_lastdim_sort(rows.dtype, row_width):
                values, indices = _median_lastdim_sort(rows, row_output_shape)
            elif _use_fp32_key_select(rows.dtype, row_width):
                values, indices = _median_fp32_key_select(rows, row_output_shape)
            elif _use_fp64_key_select(rows.dtype, row_width):
                values, indices = _median_fp64_key_select(rows, row_output_shape)
            elif (
                row_width <= _INT_LASTDIM_SELECT_LIMIT
                and rows.dtype in _INT_LASTDIM_SELECT_DTYPES
            ):
                values, indices = _median_int_lastdim_select(rows, row_output_shape)
            else:
                values, indices = _median_from_rows(rows, row_output_shape)
            if keepdim:
                values = torch.movedim(values.unsqueeze(-1), -1, dim)
                indices = torch.movedim(indices.unsqueeze(-1), -1, dim)

    if output_names is not None:
        values = values.refine_names(*output_names)
        indices = indices.refine_names(*output_names)

    return MedianResult(values=values, indices=indices)


def median_dim_values(inp, dim=0, keepdim=False, *, values, indices):
    logger.debug("GEMS_ENFLAME_GCU400 MEDIAN.DIM_VALUES")
    result = _median_dim_forward(inp, dim=dim, keepdim=keepdim)
    _copy_out(result.values, values, "values")
    _copy_out(result.indices, indices, "indices")
    return MedianResult(values=values, indices=indices)
