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
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM

logger = logging.getLogger(__name__)

_MAX_RESIDENT = 4096
_LARGE_RESIDENT = 2048
_MID_RESIDENT = 1024
_SMALL_RESIDENT = 256
_PACK_BLOCK = 1024


@triton.jit(
    do_not_specialize=["n", "rank", "linear_stride"],
    do_not_specialize_on_alignment=["X"],
)
def _prepare_prefix(
    X,
    Packed,
    Layout,
    Partials,
    n,
    rank,
    linear_stride,
    BLOCK: tl.constexpr,
    NEGATE: tl.constexpr,
):
    # Reduce the physical prefix once for multi-tile searches. Regular
    # strides use a contiguous GM window followed by an on-chip gather.
    if Partials is not None:
        lane = tl.arange(0, 4096)
        low = tl.full((4096,), float("inf"), tl.float32)
        high = -low
        for base in range(
            tl.program_id(0).to(tl.int64) * 4096, n, tl.num_programs(0) * 4096
        ):
            mask = lane < tl.minimum(n - base, 4096).to(tl.int32)
            values = tl.load(X + base + lane, mask, 0.0)
            valid = mask & (values == values)
            low = tl.minimum(low, tl.where(valid, values, float("inf")))
            high = tl.maximum(high, tl.where(valid, values, -float("inf")))
        tl.store(Partials + tl.program_id(0) * 8, tl.min(low, 0))
        tl.store(Partials + tl.program_id(0) * 8 + 1, tl.max(high, 0))
    if Packed is not None:
        lanes = tl.arange(0, BLOCK)
        first = tl.program_id(0) * BLOCK
        advance = tl.num_programs(0) * BLOCK
        index_ty: tl.constexpr = tl.int32 if Layout is None else Layout.dtype.element_ty
        for start in range(first.to(tl.int64), n, advance):
            logical = start.to(index_ty) + lanes
            if Layout is None:
                window = tl.arange(0, 4 * BLOCK)
                count = tl.minimum(n - start, BLOCK).to(tl.int32)
                source = tl.load(
                    X + start * linear_stride + window,
                    window < (count - 1) * linear_stride + 1,
                    0.0,
                )
                data = tl.gather(source, lanes * linear_stride, 0)
            else:
                remaining = logical
                offset = tl.full((BLOCK,), 0, index_ty)
                for reverse_axis in range(rank):
                    axis = rank - 1 - reverse_axis
                    extent = tl.load(Layout + 2 * axis)
                    stride = tl.load(Layout + 2 * axis + 1)
                    offset += (remaining % extent) * stride
                    remaining //= extent
                data = tl.load(X + offset, logical < n, other=0.0)
            # ATen reads extrema from raw storage. Its contiguous copy
            # resolves a lazy negative bit only for noncontiguous input.
            if NEGATE:
                data = -data
            tl.store(Packed + logical, data, logical < n)


@triton.jit
def _half_value(value):
    # Keep the FP16 rounding explicit. The Ascend scalar lowering can remove
    # a float32 -> float16 -> float32 conversion pair.
    bits = value.to(tl.uint32, bitcast=True)
    magnitude_bits = bits & 0x7FFFFFFF
    magnitude = magnitude_bits.to(tl.float32, bitcast=True)
    normal = (magnitude_bits + 0xFFF + ((magnitude_bits >> 13) & 1)) & 0xFFFFE000
    normal = tl.where(magnitude_bits >= 0x477FF000, 0x7F800000, normal)
    # Half subnormals occupy multiples of 2**-24, the FP32 spacing at 0.5.
    subnormal = ((magnitude + 0.5) - 0.5).to(tl.uint32, bitcast=True)
    rounded = tl.where(magnitude_bits < 0x38800000, subnormal, normal)
    signed = ((bits & 0x80000000) | rounded).to(tl.float32, bitcast=True)
    return tl.where(value == value, signed, value)


@triton.jit
def _loss_params(
    lower,
    upper,
    qmax,
):
    lower = _half_value(lower)
    width = upper - lower
    scale = _half_value(width / qmax)
    scale = tl.where(width == 0.0, 1.0, scale)
    inverse = 1.0 / tl.where(scale == 0.0, 1.0, scale)
    return lower, scale, inverse


@triton.jit
def _squared_error(
    x, lower, scale, inverse, qmax, SMALL_QUANTIZER: tl.constexpr = False
):
    # Clamp first. The integer endpoints are themselves invariant under rounding.
    scaled = tl.clamp((x - lower) * inverse, 0.0, qmax)
    # Adding 2**23 makes the FP32 spacing one. The subtraction recovers
    # round-to-nearest-even for smaller values. Larger values are integers.
    rounded = (scaled + 8388608.0) - 8388608.0
    if SMALL_QUANTIZER:
        # An FP16 significand times an 8-bit integer fits exactly in FP32.
        # The fused addition therefore matches separate multiply and add.
        reconstructed = tl.fma(rounded, scale, lower)
    else:
        rounded = tl.where(scaled < 8388608.0, rounded, scaled)
        reconstructed = rounded * scale + lower
    difference = x - reconstructed
    return difference * difference


@triton.jit
def _loss_pair(
    X,
    x,
    lane,
    n,
    a_min,
    a_max,
    b_min,
    b_max,
    qmax,
    BLOCK: tl.constexpr,
    RESIDENT: tl.constexpr,
    PAIR: tl.constexpr,
    SMALL_QUANTIZER: tl.constexpr = False,
    FULL_TILE: tl.constexpr = False,
):
    a_lo, a_scale, a_inv = _loss_params(a_min, a_max, qmax)
    if PAIR:
        b_lo, b_scale, b_inv = _loss_params(b_min, b_max, qmax)
    error_a = _squared_error(x, a_lo, a_scale, a_inv, qmax, SMALL_QUANTIZER)
    if not FULL_TILE:
        mask = lane < n
        error_a = tl.where(mask, error_a, 0.0)
    if PAIR:
        error_b = _squared_error(x, b_lo, b_scale, b_inv, qmax, SMALL_QUANTIZER)
        if not FULL_TILE:
            error_b = tl.where(mask, error_b, 0.0)
    if not RESIDENT:
        tail_lane = tl.arange(0, BLOCK)
        for start in range(BLOCK, n.to(tl.int64), BLOCK):
            mask = tail_lane < tl.minimum(n - start, BLOCK).to(tl.int32)
            values = tl.load(X + start + tail_lane, mask, other=0.0)
            error_a += tl.where(
                mask,
                _squared_error(values, a_lo, a_scale, a_inv, qmax, SMALL_QUANTIZER),
                0.0,
            )
            if PAIR:
                error_b += tl.where(
                    mask,
                    _squared_error(values, b_lo, b_scale, b_inv, qmax, SMALL_QUANTIZER),
                    0.0,
                )
    loss_a = tl.sqrt(tl.sum(error_a, 0))
    if PAIR:
        return loss_a, tl.sqrt(tl.sum(error_b, 0))
    else:
        return loss_a, 0.0


@triton.jit
def _extrema(Raw, lane, n, BLOCK: tl.constexpr, RESIDENT: tl.constexpr):
    if RESIDENT:
        values = tl.load(Raw + lane, lane < n, other=0.0)
        valid = (lane < n) & (values == values)
    else:
        lane = tl.arange(0, BLOCK)
        values = tl.load(Raw + lane)
        valid = values == values
    low = tl.where(valid, values, float("inf"))
    high = tl.where(valid, values, -float("inf"))
    if not RESIDENT:
        for start in range(BLOCK, n.to(tl.int64), BLOCK):
            mask = lane < tl.minimum(n - start, BLOCK).to(tl.int32)
            values = tl.load(Raw + start + lane, mask, other=0.0)
            valid = mask & (values == values)
            low = tl.minimum(low, tl.where(valid, values, float("inf")))
            high = tl.maximum(high, tl.where(valid, values, -float("inf")))
    first = tl.load(Raw)
    use_extrema = (n > 0) & (first == first)
    return tl.where(use_extrema, tl.min(low, 0), first), tl.where(
        use_extrema, tl.max(high, 0), first
    )


@triton.jit(
    do_not_specialize=["n", "bins", "min_bins", "side", "parts"],
    do_not_specialize_on_alignment=["Raw", "X"],
)
def _score_intervals(
    X,
    Raw,
    Table,
    Partials,
    parts,
    n,
    bins,
    min_bins,
    qmax,
    BLOCK: tl.constexpr,
    RESIDENT: tl.constexpr,
    side,
    FAST: tl.constexpr,
    DENSE: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    if Partials is None:
        lo, hi = _extrema(Raw, lane, n, BLOCK, RESIDENT)
    else:
        idx = tl.arange(0, 128)
        # Read complete GM blocks once. Two strided global loads otherwise
        # issue a separate transaction for every partial on each worker.
        window = tl.arange(0, 1024)
        pairs = tl.load(Partials + window, window < parts * 8, other=0.0)
        low = tl.where(idx < parts, tl.gather(pairs, idx * 8, 0), float("inf"))
        high = tl.where(idx < parts, tl.gather(pairs, idx * 8 + 1, 0), -float("inf"))
        first = tl.load(Raw)
        lo = tl.where(first == first, tl.min(low, 0), first)
        hi = tl.where(first == first, tl.max(high, 0), first)
    step = (hi - lo) / bins
    threshold = step * min_bins
    if RESIDENT:
        x = tl.load(X + lane, lane < n, other=0.0)
    else:
        x = tl.load(X + lane)
    if RESIDENT and not DENSE:
        xlo = tl.min(tl.where(lane < n, x, float("inf")), 0)
        xhi = tl.max(tl.where(lane < n, x, -float("inf")), 0)
    # The loss uses a logical prefix which may extend beyond the raw range.
    # Prefer a longer table along the less clipped edge. A table miss
    # recomputes both scores without changing the greedy walk.
    rows = side
    cols = side
    if RESIDENT and not DENSE:
        left_bias = (xlo >= lo) & (xhi > hi)
        right_bias = (xhi <= hi) & (xlo < lo)
        rows = tl.where(left_bias, side * 2, tl.where(right_bias, side // 4, side))
        cols = tl.where(right_bias, side * 2, tl.where(left_bias, side // 4, side))
    # The host caps the grid by the available vector cores. Rows have one
    # or more workers, with a grid-stride loop if the table is taller.
    # Eight floats per cell isolate the writers on 32-byte GM blocks.
    # Cell zero also carries the search metadata written by its owner.
    workers = tl.num_programs(0)
    pid = tl.program_id(0)
    lanes = tl.maximum(workers // rows, 1)
    # The initial loss is already the incumbent. If neither neighbor
    # can enter a second iteration, the strict improvement test cannot win.
    search = (lo + step + threshold < hi) | (lo + threshold < hi - step)
    if search & (step > 0.0) & (pid < lanes * rows):
        for i in range(pid % rows, rows, tl.minimum(workers, rows)):
            # Reproduce every FP32 step, including rounding. A cell is
            # reachable only through a predecessor above the width threshold.
            a = lo
            prev_a = lo
            for _ in range(i):
                prev_a = a
                a += step
            b = hi
            prev_b = hi
            for _ in range(pid // rows):
                prev_b = b
                b -= step
            j = pid // rows
            while (j < cols) & ((prev_a + threshold < b) | (a + threshold < prev_b)):
                loss, _ = _loss_pair(
                    X,
                    x,
                    lane,
                    n,
                    a,
                    b,
                    a,
                    b,
                    qmax,
                    BLOCK,
                    RESIDENT,
                    False,
                    FAST,
                    not RESIDENT,
                )
                tl.store(Table + (i * cols + j) * 8, loss)
                for _ in range(lanes):
                    prev_b = b
                    b -= step
                j += lanes
    elif pid == 0:
        tl.store(Table, 0.0)
    if pid == 0:
        tl.store(Table + 1, lo)
        tl.store(Table + 2, hi)
        if RESIDENT and not DENSE:
            tl.store(Table + 3, xlo)
            tl.store(Table + 4, xhi)
            tl.store(Table + 5, rows.to(tl.float32))
            tl.store(Table + 6, cols.to(tl.float32))


@triton.jit
def _walk(
    X,
    Table,
    n,
    bins,
    min_bins,
    qmax,
    BLOCK: tl.constexpr,
    RESIDENT: tl.constexpr,
    side,
    DENSE: tl.constexpr,
    FAST: tl.constexpr,
):
    original_lo, original_hi = tl.load(Table + 1), tl.load(Table + 2)
    lo, hi = original_lo, original_hi
    step = (hi - lo) / bins
    threshold = step * min_bins
    best_hi, best_lo = hi, lo
    best = tl.load(Table)
    current = best
    i, j = 0, 0
    moving = (step > 0.0) & (
        (lo + step + threshold < hi) | (lo + threshold < hi - step)
    )
    extent = tl.maximum(tl.abs(lo), tl.abs(hi))
    # Under a positive remaining width, an endpoint outside the interval
    # contributes at least its distance to the nearest reconstructed edge.
    # Include FP16 bias and scale rounding before pruning nested intervals.
    padding = (1.0 + extent + (hi - lo)) * 0.001 + qmax * 1e-7
    prune = FAST & (extent <= 16384.0) & (threshold > step + padding)
    if not DENSE and RESIDENT:
        xlo = tl.load(Table + 3)
        xhi = tl.load(Table + 4)
        rows = tl.load(Table + 5).to(tl.int32)
        cols = tl.load(Table + 6).to(tl.int32)
    else:
        rows = side
        cols = side
    while moving and lo + threshold < hi:
        next_lo, next_hi = lo + step, hi - step
        if (i + 1 < rows) & (j + 1 < cols):
            left = tl.load(Table + ((i + 1) * cols + j) * 8)
            right = tl.load(Table + (i * cols + j + 1) * 8)
        else:
            lane = tl.arange(0, BLOCK)
            x = tl.load(X + lane, lane < n, other=0.0)
            left, right = _loss_pair(
                X,
                x,
                lane,
                n,
                next_lo,
                hi,
                lo,
                next_hi,
                qmax,
                BLOCK,
                RESIDENT,
                True,
                FAST,
                not RESIDENT,
            )
        improves = (current < left) & (current < right) & (current < best)
        best_lo = tl.where(improves, lo, best_lo)
        best_hi = tl.where(improves, hi, best_hi)
        best = tl.where(improves, current, best)
        left_wins = left < right
        i += left_wins.to(tl.int32)
        j += (~left_wins).to(tl.int32)
        moving = tl.where(left_wins, next_lo != lo, next_hi != hi)
        lo = tl.where(left_wins, next_lo, lo)
        hi = tl.where(left_wins, hi, next_hi)
        current = tl.where(left_wins, left, right)
        if DENSE:
            clipped = tl.maximum(lo - original_lo, original_hi - hi)
            moving &= (~prune) | (clipped <= padding + best * 1.002 + 1e-6)
        elif RESIDENT:
            clipped = tl.maximum(lo - xlo, xhi - hi)
            moving &= (~prune) | (clipped <= padding + best * 1.002 + 1e-6)
    return best_hi, best_lo


@triton.jit
def _build_small_loss_table(
    x, lane, n, lo, hi, step, qmax, SIDE: tl.constexpr, FULL: tl.constexpr
):
    positions = tl.arange(0, SIDE * SIDE)
    row = positions // SIDE
    column = positions % SIDE
    low = tl.full((SIDE * SIDE,), 0.0, tl.float32) + lo
    high = tl.full((SIDE * SIDE,), 0.0, tl.float32) + hi
    for k in tl.static_range(SIDE - 1):
        low = tl.where(row > k, low + step, low)
        high = tl.where(column > k, high - step, high)
    low = tl.cast(low, tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    width = high - low
    scale = tl.cast(width / qmax, tl.float16, fp_downcast_rounding="rtne").to(
        tl.float32
    )
    scale = tl.where(width == 0.0, 1.0, scale)
    inverse = 1.0 / tl.where(scale == 0.0, 1.0, scale)
    errors = _squared_error(
        x[None, :], low[:, None], scale[:, None], inverse[:, None], qmax, True
    )
    if not FULL:
        errors = tl.where(lane[None, :] < n, errors, 0.0)
    return tl.sqrt(tl.sum(errors, 1))


@triton.jit
def _small_loss_at(table, index):
    slot = tl.full((1,), 0, tl.int32) + index
    return tl.gather(table, slot, 0).sum(0)


@triton.jit
def _search_small_bounds(
    X,
    x,
    lane,
    n,
    bins,
    min_bins,
    qmax,
    BLOCK: tl.constexpr,
    SIDE: tl.constexpr,
    FULL: tl.constexpr,
):
    first = tl.load(X)
    numeric = x == x
    if not FULL:
        numeric &= lane < n
        valid = (first == first) & (n > 0)
    else:
        valid = first == first
    original_lo = tl.where(valid, tl.min(tl.where(numeric, x, float("inf")), 0), first)
    original_hi = tl.where(valid, tl.max(tl.where(numeric, x, -float("inf")), 0), first)
    lo, hi = original_lo, original_hi
    best_lo, best_hi = lo, hi
    step = (hi - lo) / bins
    threshold = step * min_bins
    cutoff_extent = tl.maximum(tl.abs(lo), tl.abs(hi))
    padding = (1.0 + cutoff_extent + (hi - lo)) * 0.001 + qmax * 1e-7
    can_prune = (cutoff_extent <= 16384.0) & (threshold > step + padding)
    if lo + threshold < hi and step > 0.0:
        table = _build_small_loss_table(x, lane, n, lo, hi, step, qmax, SIDE, FULL)
        best = _small_loss_at(table, 0)
        # The first interval is the incumbent and cannot strictly improve
        # on itself. Its two neighbors have constant table offsets.
        left = _small_loss_at(table, SIDE)
        right = _small_loss_at(table, 1)
        left_wins = left < right
        i = left_wins.to(tl.int32)
        j = 1 - i
        next_lo, next_hi = lo + step, hi - step
        moving = tl.where(left_wins, next_lo != lo, next_hi != hi)
        lo = tl.where(left_wins, next_lo, lo)
        hi = tl.where(left_wins, hi, next_hi)
        current = tl.where(left_wins, left, right)
        while moving and lo + threshold < hi:
            next_lo, next_hi = lo + step, hi - step
            if (i + 1 < SIDE) & (j < SIDE):
                left = _small_loss_at(table, (i + 1) * SIDE + j)
            else:
                left, _ = _loss_pair(
                    X,
                    x,
                    lane,
                    n,
                    next_lo,
                    hi,
                    next_lo,
                    hi,
                    qmax,
                    BLOCK,
                    True,
                    False,
                    True,
                    FULL,
                )
            if (i < SIDE) & (j + 1 < SIDE):
                right = _small_loss_at(table, i * SIDE + j + 1)
            else:
                right, _ = _loss_pair(
                    X,
                    x,
                    lane,
                    n,
                    lo,
                    next_hi,
                    lo,
                    next_hi,
                    qmax,
                    BLOCK,
                    True,
                    False,
                    True,
                    FULL,
                )
            improves = (current < left) & (current < right) & (current < best)
            best_lo = tl.where(improves, lo, best_lo)
            best_hi = tl.where(improves, hi, best_hi)
            best = tl.where(improves, current, best)
            left_wins = left < right
            i += left_wins.to(tl.int32)
            j += (~left_wins).to(tl.int32)
            moving = tl.where(left_wins, next_lo != lo, next_hi != hi)
            lo = tl.where(left_wins, next_lo, lo)
            hi = tl.where(left_wins, hi, next_hi)
            current = tl.where(left_wins, left, right)
            clipped = tl.maximum(lo - original_lo, original_hi - hi)
            moving &= (~can_prune) | (clipped <= padding + best * 1.002 + 1e-6)
    return best_hi, best_lo


@triton.jit(
    do_not_specialize=["n", "bins", "min_bins", "side"],
    do_not_specialize_on_alignment=["X"],
)
def _choose_qparams_kernel(
    X,
    Table,
    Upper,
    Lower,
    n,
    bins,
    min_bins,
    qmax,
    side,
    BLOCK: tl.constexpr,
    RESIDENT: tl.constexpr,
    DENSE: tl.constexpr,
    FAST: tl.constexpr,
):
    if Table is not None:
        best_hi, best_lo = _walk(
            X, Table, n, bins, min_bins, qmax, BLOCK, RESIDENT, side, DENSE, FAST
        )
    else:
        SIDE: tl.constexpr = 4
        if n == BLOCK:
            tile = tl.make_block_ptr(X, (BLOCK,), (1,), (0,), (BLOCK,), (0,))
            best_hi, best_lo = _search_small_bounds(
                X, tl.load(tile), 0, n, bins, min_bins, qmax, BLOCK, SIDE, True
            )
        else:
            lane = tl.arange(0, BLOCK)
            x = tl.load(X + lane, lane < n, other=0.0)
            best_hi, best_lo = _search_small_bounds(
                X, x, lane, n, bins, min_bins, qmax, BLOCK, SIDE, False
            )
    tl.store(Upper, best_hi)
    tl.store(Lower, best_lo)


def choose_qparams_optimized(input, numel, n_bins, ratio, bit_width):
    """Return (xmax, xmin) as independent FP32 tensors of shape (1,).

    Search the first numel logical values using ATen's greedy clipping rule.
    ATen seeds its bounds from the physical prefix before making a contiguous
    copy. Nonempty inputs also support numel=0, which returns the first value.
    """
    logger.debug("GEMS_ASCEND CHOOSE_QPARAMS_OPTIMIZED")
    if input.dtype != torch.float32:
        raise TypeError("choose_qparams_optimized only supports float32 input")
    size = input.numel()
    if not size or not 0 <= numel <= size:
        raise ValueError("numel is out of the bound of input tensor")
    if n_bins <= 0 or not 0.0 <= ratio <= 1.0 or not 1 <= bit_width <= 30:
        raise ValueError(
            "expected positive n_bins, ratio in [0, 1], and bit_width in [1, 30]"
        )

    dense = input.is_contiguous()
    raw = values = input
    upper = torch.empty(1, dtype=input.dtype, device=input.device)
    lower = torch.empty(1, dtype=input.dtype, device=input.device)
    resident = numel <= _MAX_RESIDENT
    # Bound live UB storage using fixed tile capacities. The unpadded
    # prefix length is always supplied to the device as a scalar.
    if numel <= _SMALL_RESIDENT:
        block = _SMALL_RESIDENT
    elif not dense and numel <= 512:
        block = 512
    elif numel <= _MID_RESIDENT:
        block = _MID_RESIDENT
    elif numel <= _LARGE_RESIDENT:
        block = _LARGE_RESIDENT
    else:
        block = _MAX_RESIDENT
    n_bins_float = float(n_bins)
    min_bins = n_bins_float * (1.0 - ratio)
    qmax = float((1 << bit_width) - 1)
    aligned = dense and input.storage_offset() % 8 == 0
    fast_reconstruct = bit_width <= 8
    # Avoid entering and restoring a device guard on the common local path.
    guard = (
        nullcontext()
        if input.device.index == torch_device_fn.current_device()
        else torch_device_fn.device(input.device)
    )
    with guard:
        partials = None
        parts = 0
        if not resident:
            parts = min(128, CORE_NUM, triton.cdiv(numel, 4096))
            partials = torch.empty(parts * 8, dtype=input.dtype, device=input.device)
        if not dense and numel:
            values = torch.empty(numel, dtype=input.dtype, device=input.device)
            available = (
                input.untyped_storage().nbytes() // input.element_size()
                - input.storage_offset()
            )
            wide_layout = max(available, numel, *input.shape, *input.stride()) >= (
                2**31 - _PACK_BLOCK
            )
            stride = next(
                st
                for size, st in zip(reversed(input.shape), reversed(input.stride()))
                if size > 1
            )
            extent = stride
            linear = not wide_layout and stride <= 4
            for size, st in zip(reversed(input.shape), reversed(input.stride())):
                if size > 1 and st != extent:
                    linear = False
                extent *= size
            layout = (
                torch.tensor(
                    [
                        item
                        for pair in zip(input.shape, input.stride())
                        for item in pair
                    ],
                    dtype=torch.int64 if wide_layout else torch.int32,
                    device=input.device,
                )
                if not linear
                else None
            )
            grid = parts or min(triton.cdiv(numel, _PACK_BLOCK), CORE_NUM)
            # The physical prefix can exceed storage for expanded views.
            # Use packed values for both reductions in that case.
            if numel > available:
                partials = None
                raw = values
            _prepare_prefix[(grid,)](
                input,
                values,
                layout,
                partials,
                numel,
                input.ndim,
                stride if linear else -1,
                _PACK_BLOCK,
                input.is_neg(),
            )
        elif partials is not None:
            _prepare_prefix[(parts,)](
                input, None, None, partials, numel, input.ndim, 1, _PACK_BLOCK, False
            )
        table = None
        side = 0
        if numel and not (aligned and block == _SMALL_RESIDENT and fast_reconstruct):
            # Allocate two workers per row for long scans. For a dense
            # resident prefix the RMS rounding error is approximately
            # sqrt(n / 12) quantization steps. Convert it to search bins
            # and include one neighbor. This sizes scratch only, never
            # truncates the search, and does not specialize the kernel.
            side = max(4, CORE_NUM // 2)
            if dense:
                estimate = math.ceil(math.sqrt(numel / 12) * n_bins_float / qmax)
                side = min(side, max(8, estimate + 1))
            table = torch.empty(side * side * 8, dtype=input.dtype, device=input.device)
            grid = CORE_NUM if CORE_NUM < side else (CORE_NUM // side) * side
            _score_intervals[(grid,)](
                values,
                raw,
                table,
                partials,
                parts,
                numel,
                n_bins_float,
                min_bins,
                qmax,
                block,
                resident,
                side,
                fast_reconstruct,
                dense,
                enable_fp_fusion=False,
            )
        _choose_qparams_kernel[(1,)](
            values,
            table,
            upper,
            lower,
            numel,
            n_bins_float,
            min_bins,
            qmax,
            side,
            block,
            resident,
            dense,
            fast_reconstruct,
            enable_fp_fusion=False,
        )
    return upper, lower
