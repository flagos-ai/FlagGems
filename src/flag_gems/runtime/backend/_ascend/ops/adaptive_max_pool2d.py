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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_VALUE_DTYPES = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
}


@triton.jit
def _ordered_value(value):
    # Compare IEEE encodings so signed zero and NaN ordering are independent of FP
    # compiler assumptions. Both zeros compare equal and every NaN wins.
    if value.dtype == tl.float32:
        bits = value.to(tl.int32, bitcast=True)
        magnitude_mask: tl.constexpr = 0x7FFFFFFF
        infinity: tl.constexpr = 0x7F800000
    else:
        bits = value.to(tl.int16, bitcast=True).to(tl.int32)
        magnitude_mask: tl.constexpr = 0x7FFF
        if value.dtype == tl.float16:
            infinity: tl.constexpr = 0x7C00
        else:
            infinity: tl.constexpr = 0x7F80
    magnitude = bits & magnitude_mask
    order = tl.where(bits < 0, bits ^ magnitude_mask, bits)
    order = tl.where(magnitude == 0, 0, order)
    is_nan = magnitude > infinity
    return tl.where(is_nan, 0x7FFFFFFF, order), is_nan


@libentry()
@triton.jit(
    do_not_specialize=[
        "source",
        "output",
        "indices",
        "N_OUTPUTS",
        "CHANNELS",
        "IH",
        "IW",
        "OH",
        "OW",
        "STRIDE_N",
        "STRIDE_C",
        "STRIDE_H",
        "STRIDE_W",
        "MAX_H",
        "MAX_W",
    ]
)
def _adaptive_max_pool2d_window_kernel(
    source,
    output,
    indices,
    N_OUTPUTS,
    CHANNELS,
    IH,
    IW,
    OH,
    OW,
    STRIDE_N,
    STRIDE_C,
    STRIDE_H,
    STRIDE_W,
    MAX_H,
    MAX_W,
    CHANNELS_LAST: tl.constexpr,
    WIDE_INPUT: tl.constexpr,
    WIDE_OUTPUT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    COPY_MODE: tl.constexpr,
    PLANE_TILE: tl.constexpr,
    BLOCK_OUTPUTS: tl.constexpr,
):
    # For identity geometry, only the output buffers and local indices are new.
    if COPY_MODE == 2:
        # Identity windows on a strided view need no reduction. Assign tiles
        # within each plane to keep vector coordinates small and exact.
        area = OH * OW
        per_plane = (area - 1) // BLOCK_OUTPUTS + 1
        batches = N_OUTPUTS // area // CHANNELS
        batch_tiles = (batches - 1) // PLANE_TILE + 1
        # A broadcast batch reuses one physical tile. Partition its stores
        # over the available workers and load the source outside the loop.
        workers = batch_tiles
        if PLANE_TILE > 1:
            workers = tl.minimum(
                batch_tiles, tl.cdiv(tl.num_programs(0), CHANNELS * per_plane)
            )
        for tile in range(
            tl.program_id(0), workers * CHANNELS * per_plane, tl.num_programs(0)
        ):
            group = tile // per_plane
            channel = group % CHANNELS
            start = group // CHANNELS * PLANE_TILE
            pos = tile % per_plane * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
            first = start.to(tl.int64) if WIDE_INPUT else start
            c = channel.to(tl.int64) if WIDE_INPUT else channel
            base = first * STRIDE_N + c * STRIDE_C
            addr = pos.to(tl.int64) if WIDE_INPUT else pos
            vals = tl.load(
                source + base + addr // IW * STRIDE_H + addr % IW * STRIDE_W,
                pos < area,
                other=0,
            )
            for batch_start in range(start, batches, workers * PLANE_TILE):
                batch = batch_start + tl.arange(0, PLANE_TILE)
                ids = batch.to(tl.int64) if WIDE_OUTPUT else batch
                out = (ids[:, None] * CHANNELS + channel) * area + pos[None, :]
                mask = (batch[:, None] < batches) & (pos[None, :] < area)
                tl.store(output + out, vals[None, :], mask)
                tl.store(indices + out, pos[None, :].to(tl.int64), mask)
        return
    if COPY_MODE == 1:
        for tile in range(
            tl.program_id(0), (N_OUTPUTS - 1) // BLOCK_OUTPUTS + 1, tl.num_programs(0)
        ):
            tile_id = tile.to(tl.int64) if WIDE_OUTPUT else tile
            idx = tile_id * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
            active = idx < N_OUTPUTS
            vals = tl.load(source + idx, active, other=0)
            tl.store(output + idx, vals, active)
            area = OH * OW
            if WIDE_INDEX:
                local = idx % area
            else:
                base = ((tile_id * BLOCK_OUTPUTS) % area).to(tl.int32)
                local = (base + tl.arange(0, BLOCK_OUTPUTS)) % area
            tl.store(indices + idx, local.to(tl.int64), active)
        return
    if PLANE_TILE:
        # Stage a bounded physical span, including gaps between logical rows.
        # Gather only valid window members from UB, never beyond the last pixel.
        area = OH * OW
        per_plane = (area - 1) // BLOCK_OUTPUTS + 1
        span = (IH - 1) * STRIDE_H + (IW - 1) * STRIDE_W + 1
        for tile in range(
            tl.program_id(0), (N_OUTPUTS // area) * per_plane, tl.num_programs(0)
        ):
            plane_id = tile // per_plane
            plane_base = plane_id.to(tl.int64) if WIDE_OUTPUT else plane_id
            base = plane_base // CHANNELS * STRIDE_N + plane_base % CHANNELS * STRIDE_C
            x = tl.arange(0, PLANE_TILE)
            buf = tl.load(source + base + x, x < span, other=0).to(tl.float32)
            pos = tile % per_plane * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
            pos_safe = tl.where(pos < area, pos, 0)
            oh = pos_safe // OW
            ow = pos_safe - oh * OW
            top = oh * IH // OH
            left = ow * IW // OW
            bottom = ((oh + 1) * IH + OH - 1) // OH
            right = ((ow + 1) * IW + OW - 1) // OW
            # Clamping duplicates the last column/row, preserving both first
            # finite and last NaN positions without invalid gather addresses.
            best = tl.full((BLOCK_OUTPUTS,), -float("inf"), tl.float32)
            best_index = top * IW + left

            for j in range(MAX_H):
                y = tl.minimum(top + j, bottom - 1)
                for i in range(MAX_W):
                    w = tl.minimum(left + i, right - 1)
                    loc = y * STRIDE_H + w * STRIDE_W
                    v = tl.gather(buf, loc, 0)
                    nan = (v.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
                    score = tl.where(nan, float("inf"), v)
                    take = nan | (score > best)
                    best = tl.maximum(best, score)
                    best_index = tl.where(take, y * IW + w, best_index)
            out = plane_id * area + pos
            best_y = best_index // IW
            best_x = best_index - best_y * IW
            exact = tl.gather(buf, best_y * STRIDE_H + best_x * STRIDE_W, 0)
            tl.store(output + out, exact, pos < area)
            tl.store(indices + out, best_index.to(tl.int64), pos < area)
        return
    # Compute the number of blocks without overflowing at the int32 limit.
    last_block = (N_OUTPUTS - 1) // BLOCK_OUTPUTS
    for pid in range(tl.program_id(0), last_block + 1, tl.num_programs(0)):
        block_id = pid.to(tl.int64) if WIDE_OUTPUT else pid
        output_id = block_id * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
        if CHANNELS_LAST:
            channel = output_id % CHANNELS
            spatial = output_id // CHANNELS
            ow = spatial % OW
            out_row = spatial // OW
            oh = out_row % OH
            batch = out_row // OH
        else:
            ow = output_id % OW
            out_row = output_id // OW
            oh = out_row % OH
            out_plane = out_row // OH
            channel = out_plane % CHANNELS
            batch = out_plane // CHANNELS

        if WIDE_INPUT:
            batch = batch.to(tl.int64)
            channel = channel.to(tl.int64)
        plane = batch * STRIDE_N + channel * STRIDE_C
        if WIDE_INDEX:
            oh = oh.to(tl.int64)
            ow = ow.to(tl.int64)
            index_type = tl.int64
        else:
            index_type = tl.int32
        start_h = oh * IH // OH
        start_w = ow * IW // OW
        end_h = ((oh + 1) * IH + OH - 1) // OH
        end_w = ((ow + 1) * IW + OW - 1) // OW

        active = output_id < N_OUTPUTS
        best_order = tl.full((BLOCK_OUTPUTS,), -0x80000000, tl.int32)
        best_index = tl.full((BLOCK_OUTPUTS,), 0, index_type)
        for step in range(MAX_H.to(index_type) * MAX_W):
            ih = start_h + step // MAX_W
            iw = start_w + step % MAX_W
            valid = active & (ih < end_h) & (iw < end_w)
            if WIDE_INPUT:
                ih = ih.to(tl.int64)
                iw = iw.to(tl.int64)
            value = tl.load(
                source + plane + ih * STRIDE_H + iw * STRIDE_W, valid, other=0
            )
            order, is_nan = _ordered_value(value)
            choose = valid & ((order > best_order) | is_nan)
            best_order = tl.where(choose, order, best_order)
            best_index = tl.where(choose, ih.to(index_type) * IW + iw, best_index).to(
                index_type
            )
        best_h, best_w = best_index // IW, best_index % IW
        if WIDE_INPUT:
            best_h = best_h.to(tl.int64)
            best_w = best_w.to(tl.int64)
        value = tl.load(source + plane + best_h * STRIDE_H + best_w * STRIDE_W, active)
        tl.store(output + output_id, value, active)
        tl.store(indices + output_id, best_index.to(tl.int64), active)


@triton.jit
def _merge_rows(left, li, right, ri):
    # IEEE greater-than is false when the left value is NaN. Only the
    # right side can replace an existing NaN, and only with another NaN.
    right_nan = right != right
    later = right_nan | (right > left)
    return tl.where(later, right, left).to(left.dtype), tl.where(later, ri, li)


@triton.jit
def _regular_row_pair(source, offset, mask, iw, pool_h, Y: tl.constexpr):
    even = tl.load(source + offset + Y * iw, mask & (Y < pool_h), other=-float("inf"))
    odd = tl.load(
        source + offset + (Y + 1) * iw, mask & (Y + 1 < pool_h), other=-float("inf")
    )
    return _merge_rows(even, Y, odd, Y + 1)


@libentry()
@triton.jit(
    do_not_specialize=[
        "source",
        "values",
        "indices",
        "PLANES",
        "IW",
        "OH",
        "OW",
        "POOL_H",
        "POOL_W",
    ]
)
def _regular_pool_kernel(
    source,
    values,
    indices,
    PLANES,
    IW,
    OH,
    OW,
    POOL_H,
    POOL_W,
    WIDE_BASE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    WIDTH_LANES: tl.constexpr,
):
    # Equal-sized nonoverlapping windows can load whole width strips and share
    # the balanced height reduction across all output columns.
    IW = tl.multiple_of(IW, WIDTH_LANES)
    columns = tl.arange(0, BLOCK_COLS * WIDTH_LANES)
    # One FP32 data block can use a vector mask. Across blocks, keep
    # the separate lane initialization: folding it into the reduction
    # can corrupt row indices on Ascend. Both run once per program.
    if WIDTH_LANES * 4 <= 32:
        lane = columns & (WIDTH_LANES - 1)
    else:
        lane = columns % WIDTH_LANES
    out_col = tl.arange(0, BLOCK_COLS)
    windows: tl.constexpr = BLOCK_ROWS * BLOCK_COLS
    bound: tl.constexpr = 8 * WIDTH_LANES
    col_tiles = tl.cdiv(OW, BLOCK_COLS)
    row_tiles = ((PLANES - 1) // BLOCK_ROWS + 1) * OH
    for tile in range(tl.program_id(0), row_tiles * col_tiles, tl.num_programs(0)):
        row_tile = tile // col_tiles
        col_start = tile % col_tiles * BLOCK_COLS
        plane = row_tile // OH * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        height = row_tile % OH
        row = plane * OH + height
        row_ok = plane < PLANES
        base_row = row.to(tl.int64) if WIDE_BASE else row
        base = base_row[:, None] * (POOL_H * IW)
        first_col = col_start * POOL_W
        lane_ok = first_col + columns < IW
        mask = row_ok[:, None] & lane_ok[None, :]
        offsets = tl.multiple_of(base + first_col, (1, WIDTH_LANES)) + columns[None, :]

        a, ai = _regular_row_pair(source, offsets, mask, IW, POOL_H, 0)
        b, bi = _regular_row_pair(source, offsets, mask, IW, POOL_H, 2)
        lo, li = _merge_rows(a, ai, b, bi)
        # Omit entire subtrees when the height interval ends early.
        # A single last row needs no compare or synthetic tie candidate.
        score, dy = lo, li
        if POOL_H > 4:
            c, ci = _regular_row_pair(source, offsets, mask, IW, POOL_H, 4)
            hi, hix = c, ci
            if POOL_H > 6:
                if POOL_H > 7:
                    d, di = _regular_row_pair(source, offsets, mask, IW, POOL_H, 6)
                else:
                    d = tl.load(source + offsets + 6 * IW, mask, other=-float("inf"))
                    di = tl.full((BLOCK_ROWS, BLOCK_COLS * WIDTH_LANES), 6, tl.int32)
                hi, hix = _merge_rows(c, ci, d, di)
            score, dy = _merge_rows(lo, li, hi, hix)

        position = dy * WIDTH_LANES + lane[None, :]
        if score.dtype != tl.float32:
            # For 16-bit input, the signed rank and eight tie bits fit in
            # an exact FP32 integer. Up to 8 rows x 16 lanes need seven
            # position bits. The last bit restores the selected zero's sign.
            bits = score.to(tl.int16, bitcast=True).to(tl.int32)
            magnitude = bits & 0x7FFF
            inf: tl.constexpr = 0x7C00 if score.dtype == tl.float16 else 0x7F80
            nan = magnitude > inf
            # Arithmetic shift gives 0 or -1. Negate the magnitude for
            # negative values, keeping both zeros at the same rank.
            neg = bits >> 31
            rank = (magnitude ^ neg) - neg
            finite = (rank << 8) + ((127 - position) << 1)
            packed = tl.where(nan, (0x7FFF << 8) + (position << 1), finite) - neg
            keys = tl.reshape(packed.to(tl.float32), (windows, WIDTH_LANES))
            key = tl.reshape(tl.max(keys, 1).to(tl.int32), (BLOCK_ROWS, BLOCK_COLS))
            best = key >> 8
            location = (key >> 1) & 127
            winner = tl.where(best == 0x7FFF, location, 127 - location)
            raw = ((key & 1) << 15) | tl.abs(best)
            result = raw.to(tl.int16).to(score.dtype, bitcast=True)
        else:
            # Every stored window spans a full lane group. Padding lies in
            # separate groups, so it cannot participate in a valid reduction.
            nan = score != score
            scores = tl.reshape(
                tl.where(nan, float("inf"), score), (windows, WIDTH_LANES)
            )
            maximum = tl.max(scores, axis=1)
            tied = tl.reshape(
                scores == maximum[:, None], (BLOCK_ROWS, BLOCK_COLS * WIDTH_LANES)
            )
            # NaNs share the maximum with +inf but outrank every number.
            # Prefer the last NaN and the first occurrence of a finite tie.
            code = tl.where(nan, bound + 1 + position, bound - position)
            neg = score.to(tl.int32, bitcast=True) >> 31
            key = tl.where(tied, (code << 1) - neg, 0)
            key = tl.max(tl.reshape(key.to(tl.float32), (windows, WIDTH_LANES)), axis=1)
            key = tl.reshape(key.to(tl.int32), (BLOCK_ROWS, BLOCK_COLS))
            priority = key >> 1
            winning_nan = priority > bound
            winner = tl.where(winning_nan, priority - bound - 1, bound - priority)
            result = tl.reshape(maximum, (BLOCK_ROWS, BLOCK_COLS))
            bits = result.to(tl.int32, bitcast=True)
            bits = tl.where((bits & 0x7FFFFFFF) == 0, key << 31, bits)
            bits = tl.where(winning_nan, 0x7FC00000, bits)
            result = bits.to(tl.float32, bitcast=True)
        # winner = dy * WIDTH_LANES + dx. Extend the packed row stride
        # to IW without a vector division or a scalar remainder loop.
        row_bits = winner & -WIDTH_LANES
        local_offset = winner + row_bits * (IW // WIDTH_LANES - 1)
        out_col_ids = col_start + out_col[None, :]
        offset = local_offset + out_col_ids * POOL_W
        out = base_row[:, None] * OW + out_col_ids
        valid = row_ok[:, None] & (out_col_ids < OW)
        tl.store(values + out, result, valid)
        tl.store(indices + out, (height * POOL_H * IW + offset).to(tl.int64), valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "source",
        "output",
        "out_index",
        "PLANES",
        "IH",
        "IW",
        "OH",
        "OW",
    ]
)
def _adaptive_max_pool2d_small_kernel(
    source,
    output,
    out_index,
    PLANES,
    IH,
    IW,
    OH,
    OW,
    WIDE_BASE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEIGHT_TILE: tl.constexpr,
    OUTPUT_TILE: tl.constexpr,
    VALUE_DTYPE: tl.constexpr,
):
    row_tiles = ((PLANES - 1) // BLOCK_ROWS + 1) * OH
    for tile in range(tl.program_id(0), row_tiles, tl.num_programs(0)):
        # One height interval serves every plane in the tile. Walk backwards
        # so the partial group can read from plane zero, with only its
        # stores masked. The host ensures BLOCK_ROWS never exceeds PLANES.
        end_plane = PLANES - tile // OH * BLOCK_ROWS
        plane = tl.maximum(0, end_plane - BLOCK_ROWS) + tl.arange(0, BLOCK_ROWS)
        out_h = tile % OH
        row_valid = plane < end_plane
        row = plane * OH + out_h
        start_h = out_h * IH // OH
        end_h = ((out_h + 1) * IH + OH - 1) // OH
        h_lane = tl.arange(0, HEIGHT_TILE)
        h = start_h + h_lane
        w = tl.arange(0, WIDTH)
        base_plane = plane.to(tl.int64) if WIDE_BASE else plane
        offset = (base_plane[:, None] * IH + h[None, :]) * IW
        valid = h[None, :] < end_h
        dtype: tl.constexpr = VALUE_DTYPE
        if dtype == tl.float32:
            raw_type = tl.int32
            mask: tl.constexpr = 0x7FFFFFFF
            inf: tl.constexpr = 0x7F800000
        else:
            raw_type = tl.int16
            mask: tl.constexpr = 0x7FFF
            inf: tl.constexpr = 0x7C00 if dtype == tl.float16 else 0x7F80
        wire = tl.load(
            source + offset[:, :, None] + w[None, None, :],
            valid[:, :, None] & (w[None, None, :] < IW),
            other=0,
        )
        magnitude = wire & mask
        sign = (wire < 0).to(tl.int32)
        is_nan = magnitude > inf
        lane_valid = valid[:, :, None] & (w[None, None, :] < IW)
        cols = tl.arange(0, OUTPUT_TILE)
        start_w = cols * IW // OW
        end_w = ((cols + 1) * IW + OW - 1) // OW
        width_mask = (cols[:, None] < OW) & (w[None, :] >= start_w[:, None])
        width_mask = width_mask & (w[None, :] < end_w[:, None])
        store_valid = row_valid[:, None] & (cols[None, :] < OW)
        base_row = row.to(tl.int64) if WIDE_BASE else row
        output_offset = base_row[:, None] * OW + cols[None, :]

        if dtype != tl.float32 and HEIGHT_TILE * WIDTH <= 256:
            # A 16-bit value order and nine tie bits fit exactly in an FP32
            # integer, so both reductions can carry the winning position.
            magnitude_i32 = magnitude.to(tl.int32)
            rank = tl.where(
                is_nan, 0x7FFF, tl.where(sign != 0, -magnitude_i32, magnitude_i32)
            )
            position = h_lane[None, :, None] * IW + w[None, None, :]
            priority = tl.where(is_nan, position, 255 - position)
            key = (rank << 9) + priority * 2 + sign
            column = tl.max(
                tl.where(lane_valid, key.to(tl.float32), -16777216.0), axis=1
            )
            scores = tl.where(width_mask[None, :, :], column[:, None, :], -16777216.0)
            winner = tl.max(scores, axis=2).to(tl.int32)
            rank = winner >> 9
            priority = (winner & 511) >> 1
            nan_winner = rank == 0x7FFF
            best_index = tl.where(nan_winner, priority, 255 - priority)
            negative = (rank < 0) | ((rank == 0) & ((winner & 1) != 0))
            nan_bits: tl.constexpr = 0x7E00 if dtype == tl.float16 else 0x7FC0
            bits = tl.where(nan_winner, nan_bits, tl.abs(rank))
            raw_value = (bits | (negative.to(tl.int32) << 15)).to(tl.int16)
        else:
            # Equal zeros share a score. Restore the winner's sign from its key.
            fvalue = wire.to(dtype, bitcast=True).to(tl.float32)
            scores = tl.where(
                lane_valid, tl.where(is_nan, float("inf"), fvalue), -float("inf")
            )
            best = tl.max(scores, axis=1)
            # Carry the complete local offset through both axes. This avoids
            # reconstructing the winning row before reducing the width.
            index_bound: tl.constexpr = HEIGHT_TILE * WIDTH
            spatial = h_lane[None, :, None] * IW + w[None, None, :]
            priority = tl.where(
                is_nan, index_bound + spatial + 1, index_bound - spatial
            )
            key = (priority * 2 + sign).to(tl.float32)
            column_key = tl.max(
                tl.where((scores == best[:, None, :]) & lane_valid, key, 0.0), axis=1
            )
            window_score = tl.where(
                width_mask[None, :, :], best[:, None, :], -float("inf")
            )
            best_window = tl.max(window_score, axis=2)
            winners = width_mask[None, :, :] & (window_score == best_window[:, :, None])
            best_data = tl.max(
                tl.where(winners, column_key[:, None, :], 0.0), axis=2
            ).to(tl.int32)
            best_priority = best_data >> 1
            nan_winner = best_priority > index_bound
            best_index = tl.where(
                nan_winner, best_priority - index_bound - 1, index_bound - best_priority
            )
            value = tl.where(nan_winner, float("nan"), best_window).to(dtype)
            raw_value = value.to(raw_type, bitcast=True)
            if dtype == tl.float32:
                negative_zero: tl.constexpr = -0x80000000
            else:
                negative_zero: tl.constexpr = -0x8000
            raw_value = tl.where(
                best_window == 0, (best_data & 1) * negative_zero, raw_value
            )
        local = start_h * IW + best_index
        tl.store(output + output_offset, raw_value.to(raw_type), store_valid)
        tl.store(out_index + output_offset, local.to(tl.int64), store_valid)


def _max_window(length, output):
    # Boundary residues occur in multiples of gcd(length, output).
    quotient, remainder = divmod(length, output)
    return quotient + (remainder != 0) + (remainder > math.gcd(length, output))


def adaptive_max_pool2d(input: torch.Tensor, output_size):
    """Return adaptive maxima and flattened INT64 indices within each input plane.

    Accept CHW or NCHW. Tied finite values select the first position in row
    order, while NaNs select the last. Neither output aliases the input.
    """
    logger.debug("GEMS_ASCEND ADAPTIVE_MAX_POOL2D")
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    if len(output_size) != 2:
        raise ValueError("adaptive_max_pool2d expects two output dimensions")
    if input.ndim not in (3, 4) or any(size == 0 for size in input.shape[1:]):
        raise RuntimeError(
            "adaptive_max_pool2d expects a 3D or 4D input with nonempty spatial dimensions"
        )
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"adaptive_max_pool2d does not support {input.dtype} on Ascend"
        )

    channels, ih, iw = input.shape[-3:]
    oh, ow = output_size
    oh = ih if oh is None else oh
    ow = iw if ow is None else ow
    channels_last = (
        input.ndim == 4
        and not input.is_contiguous()
        and input.is_contiguous(memory_format=torch.channels_last)
    )
    if channels_last:
        storage_shape = (input.shape[0], oh, ow, channels)
    else:
        storage_shape = (*input.shape[:-2], oh, ow)
    output = torch.empty(storage_shape, dtype=input.dtype, device=input.device)
    indices = torch.empty(storage_shape, dtype=torch.int64, device=input.device)
    if channels_last:
        output = output.permute(0, 3, 1, 2)
        indices = indices.permute(0, 3, 1, 2)
    n_outputs = output.numel()
    if not n_outputs:
        return output, indices

    stride_n = input.stride(0) if input.ndim == 4 else 0
    stride_c, stride_h, stride_w = input.stride()[-3:]
    max_h, max_w = _max_window(ih, oh), _max_window(iw, ow)
    planes = n_outputs // (oh * ow)
    rows = planes * oh
    width_tile = triton.next_power_of_2(iw)
    height_tile = triton.next_power_of_2(max_h)
    output_tile = triton.next_power_of_2(ow)
    # Keep the window geometry local. Large batches only need wider GM bases.
    wide_base = max(input.numel(), n_outputs) >= 2**31
    # Ascend vector INT32 division can round the dividend through FP32.
    # Protect quotient and remainder before they lose exact integer precision.
    local_offsets = max(ih * iw, oh * ow, (ih + 1) * oh, (iw + 1) * ow) < 2**24

    with torch_device_fn.device(input.device):
        # Ascend publishes its queried vector core count as the 1D grid limit.
        cores = get_codegen_config().max_grid_size[0]
        # Copy modes: 0 reduces windows, 1 copies a flat tensor, and 2
        # walks a strided plane. Both copy modes allocate fresh outputs.
        copy = 0
        if ih == oh and iw == ow and not channels_last:
            if input.is_contiguous() and ih * iw < 2**31:
                copy = 1
            elif local_offsets:
                copy = 2
        if input.is_contiguous() and local_offsets and not copy:
            raw_dtype = torch.int32 if input.dtype == torch.float32 else torch.int16
            value_dtype = _VALUE_DTYPES[input.dtype]
            strip_elements = max(width_tile * height_tile, width_tile * output_tile)
            score_lanes = 32 // 4
            regular = (
                ih % oh == 0
                and iw % ow == 0
                and max_h <= 8
                and max_w in (score_lanes, 2 * score_lanes)
                and rows * triton.cdiv(ow, 128 // max_w) < 2**31
            )
            # Across two FP32 blocks the height tree needs separate lane
            # setup. Prefer the shared strip when all planes fit one wave.
            budget = 2048
            if input.dtype == torch.float32:
                budget = 4608 if strip_elements <= 256 else 4096
            elif regular and max_w > score_lanes:
                # With unpacked keys, a height-dominated tile can reuse
                # the input buffer before expanding the width mask.
                if height_tile * width_tile > 256 and output_tile <= height_tile:
                    budget = 4096
            capacity = min(128, budget // strip_elements)
            one_wave = strip_elements <= 2048 and planes <= capacity * (cores // oh)
            if regular and (max_w == score_lanes or not one_wave):
                # Pad whole output groups so the reduced keys can stay in
                # contiguous vectors instead of strided UB rows.
                block_cols = min(128 // max_w, output_tile)
                # Distribute planes over complete waves of width strips.
                # The 16-bit row buffers leave room for a larger live tree.
                tree_budget = 4096 if input.dtype == torch.float32 else 4608
                strips = oh * triton.cdiv(ow, block_cols)
                capacity = min(64, 4 * (tree_budget // (4 * block_cols * max_w)))
                waves = triton.cdiv(triton.cdiv(planes, capacity) * strips, cores)
                groups = max(1, waves * cores // strips)
                demand = triton.cdiv(planes, groups)
                block_rows = (
                    triton.next_power_of_2(demand)
                    if demand <= 8
                    else 4 * triton.cdiv(demand, 4)
                )
                tiles = triton.cdiv(planes, block_rows) * strips
                _regular_pool_kernel[(min(tiles, cores),)](
                    input,
                    output,
                    indices,
                    planes,
                    iw,
                    oh,
                    ow,
                    max_h,
                    max_w,
                    wide_base,
                    block_rows,
                    block_cols,
                    max_w,
                    multibuffer=False,
                )
                return output, indices
            if strip_elements <= 2048 and rows < 2**31:
                # Share plane groups across the minimum number of waves.
                waves = triton.cdiv(triton.cdiv(planes, capacity) * oh, cores)
                groups = max(1, waves * cores // oh)
                block_rows = min(capacity, 4 * triton.cdiv(planes, 4 * groups))
                if planes < block_rows:
                    block_rows = 1 << (planes.bit_length() - 1)
                tiles = triton.cdiv(planes, block_rows) * oh
                _adaptive_max_pool2d_small_kernel[(min(tiles, cores),)](
                    input.view(raw_dtype),
                    output.view(raw_dtype),
                    indices,
                    planes,
                    ih,
                    iw,
                    oh,
                    ow,
                    wide_base,
                    block_rows,
                    width_tile,
                    height_tile,
                    output_tile,
                    value_dtype,
                    num_warps=4,
                    multibuffer=False,
                )
                return output, indices

        input_span = sum(
            (size - 1) * stride for size, stride in zip(input.shape, input.stride())
        )
        plane_tile = 0
        if copy == 2:
            block_outputs = min(1024, triton.next_power_of_2(oh * ow))
            # Broadcast rows share the source. Bound each store to 4096 lanes.
            plane_tile = 4096 // block_outputs if stride_n == 0 else 1
            tiles = (
                triton.cdiv(planes // channels, plane_tile)
                * channels
                * triton.cdiv(oh * ow, block_outputs)
            )
        elif copy == 1:
            # There is one logical input per output, including for large batches.
            block_outputs = 4096
            tiles = triton.cdiv(n_outputs, block_outputs)
        elif (
            not channels_last
            and local_offsets
            and not wide_base
            and input_span < 2**31
            and (ih - 1) * stride_h + (iw - 1) * stride_w < 4096
        ):
            # The entire physical plane fits a 16 KiB FP32 buffer. Bound the
            # gather tile to keep all candidates and offsets in local memory.
            plane_tile = 4096
            block_outputs = 512
            tiles = planes * triton.cdiv(oh * ow, block_outputs)
        else:
            block_outputs = min(
                64, triton.next_power_of_2(triton.cdiv(n_outputs, cores))
            )
            tiles = triton.cdiv(n_outputs, block_outputs)
        _adaptive_max_pool2d_window_kernel[(min(tiles, cores),)](
            input,
            output,
            indices,
            n_outputs,
            channels,
            ih,
            iw,
            oh,
            ow,
            stride_n,
            stride_c,
            stride_h,
            stride_w,
            max_h,
            max_w,
            channels_last,
            input_span >= 2**31,
            n_outputs >= 2**24,
            not local_offsets,
            copy,
            plane_tile,
            block_outputs,
        )
    return output, indices
