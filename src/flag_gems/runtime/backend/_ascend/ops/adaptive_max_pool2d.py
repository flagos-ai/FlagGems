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
    BLOCK_OUTPUTS: tl.constexpr,
):
    if WIDE_OUTPUT:
        OW = OW.to(tl.int64)
        OH = OH.to(tl.int64)
    for tile in range(
        tl.program_id(0), tl.cdiv(N_OUTPUTS, BLOCK_OUTPUTS), tl.num_programs(0)
    ):
        pid = tile.to(tl.int64) if WIDE_OUTPUT else tile
        output_id = pid * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
        if CHANNELS_LAST:
            channel = output_id % CHANNELS
            ow = output_id // CHANNELS % OW
            oh = output_id // (CHANNELS * OW) % OH
            batch = output_id // (CHANNELS * OW * OH)
        else:
            ow = output_id % OW
            oh = output_id // OW % OH
            channel = output_id // (OW * OH) % CHANNELS
            batch = output_id // (OW * OH * CHANNELS)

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
        for step in range(MAX_H * MAX_W):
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


@libentry()
@triton.jit(do_not_specialize=["ROWS", "IW", "OH", "OW"])
def _adaptive_max_pool2d_uniform_kernel(
    source,
    output,
    indices,
    ROWS,
    IW,
    OH,
    OW,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    RELOAD_EXCEPTIONAL_ONLY: tl.constexpr,
):
    # One row of outputs covers eight adjacent full input rows.
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_WIDTH)
    base = row[:, None] * (8 * IW)
    offset = base + col[None, :]
    load_mask = (row[:, None] < ROWS) & (col[None, :] < IW)
    value = tl.load(source + offset, load_mask, other=0)
    _, nan = _ordered_value(value)
    running_max = tl.where(nan, float("inf"), value).to(value.dtype)
    winning_row = tl.zeros((BLOCK_ROWS, BLOCK_WIDTH), tl.int32)
    for dy in range(1, 8):
        value = tl.load(source + offset + dy * IW, load_mask, other=0)
        _, new_nan = _ordered_value(value)
        choose = (~nan & (value > running_max)) | new_nan
        running_max = tl.where(
            choose, tl.where(new_nan, float("inf"), value).to(value.dtype), running_max
        )
        winning_row = tl.where(choose, dy, winning_row)
        nan = nan | new_nan

    out_cols: tl.constexpr = BLOCK_WIDTH // 8
    num_windows: tl.constexpr = BLOCK_ROWS * out_cols
    window = tl.reshape(running_max, (num_windows, 8))
    max_value = tl.max(window, axis=1)
    local_offset = winning_row * 8 + col[None, :] % 8
    # For equal values prefer the first spatial position. For NaNs prefer the last.
    priority = tl.where(nan, local_offset + 65, 64 - local_offset).to(tl.float32)
    priority = tl.reshape(priority, (num_windows, 8))
    winner = tl.max(tl.where(window == max_value[:, None], priority, 0.0), axis=1)
    winner = tl.reshape(winner.to(tl.int32), (BLOCK_ROWS, out_cols))
    winner_nan = winner > 64
    winner = tl.where(winner_nan, winner - 65, 64 - winner)

    out_col = tl.arange(0, out_cols)
    out_mask = (row[:, None] < ROWS) & (out_col[None, :] < OW)
    offset = winner // 8 * IW + out_col[None, :] * 8 + winner % 8
    if RELOAD_EXCEPTIONAL_ONLY:
        # The resident maximum is exact except that we need the original
        # representation for signed zeros and NaNs.
        value = tl.reshape(max_value, (BLOCK_ROWS, out_cols))
        magnitude = value.to(tl.float32).to(tl.int32, bitcast=True) & 0x7FFFFFFF
        reload = out_mask & (winner_nan | (magnitude == 0))
        active = tl.max(tl.reshape(reload.to(tl.float32), (num_windows,)), axis=0)
        if active > 0:
            exact = tl.load(source + base + offset, reload, other=0)
            value = tl.where(reload, exact, value).to(value.dtype)
    else:
        value = tl.load(source + base + offset, out_mask, other=0)
    index = (row[:, None] % OH) * (8 * IW) + offset
    output_offset = row[:, None] * OW + out_col[None, :]
    tl.store(output + output_offset, value, out_mask)
    tl.store(indices + output_offset, index.to(tl.int64), out_mask)


@triton.jit
def _merge_pool_winners(
    left, left_index, left_nan, right, right_index, right_nan, VALUE: tl.constexpr
):
    if left.dtype != VALUE:
        greater = right.to(VALUE, bitcast=True) > left.to(VALUE, bitcast=True)
    else:
        greater = right > left
    later = right_nan | (greater & ~left_nan)
    values = tl.where(later, right, left).to(left.dtype)
    indices = tl.where(later, right_index, left_index)
    return values, indices, left_nan | right_nan


@triton.jit
def _pool_row_pair(source, offset, mask, IW, Y: tl.constexpr, VALUE: tl.constexpr):
    even = tl.load(source + offset + Y * IW, mask, other=0)
    odd = tl.load(source + offset + (Y + 1) * IW, mask, other=0)
    if even.dtype == VALUE:
        _, even_nan = _ordered_value(even)
        _, odd_nan = _ordered_value(odd)
    else:
        magnitude: tl.constexpr = 0x7FFFFFFF if VALUE == tl.float32 else 0x7FFF
        if VALUE == tl.float32:
            infinity: tl.constexpr = 0x7F800000
        else:
            infinity: tl.constexpr = 0x7C00 if VALUE == tl.float16 else 0x7F80
        even_nan = (even.to(tl.int32) & magnitude) > infinity
        odd_nan = (odd.to(tl.int32) & magnitude) > infinity
    return _merge_pool_winners(even, Y, even_nan, odd, Y + 1, odd_nan, VALUE)


@libentry()
@triton.jit(do_not_specialize=["P", "IW", "OH", "OW"])
def _balanced_uniform_kernel(
    source,
    values,
    indices,
    P,
    IW,
    OH,
    OW,
    BR: tl.constexpr,
    BW: tl.constexpr,
    VALUE: tl.constexpr,
):
    plane = tl.program_id(0) * BR + tl.arange(0, BR)
    height = tl.program_id(1)
    row = plane * OH + height
    base_index = height * (8 * IW)
    row_ok = plane < P

    columns = tl.arange(0, BW)
    base = row[:, None] * (8 * IW)
    offsets = base + columns[None, :]
    mask = row_ok[:, None] & (columns[None, :] < IW)

    # Merge eight rows in three stages, retaining each column's relative index.
    a, ai, an = _pool_row_pair(source, offsets, mask, IW, 0, VALUE)
    b, bi, bn = _pool_row_pair(source, offsets, mask, IW, 2, VALUE)
    lo, li, ln = _merge_pool_winners(a, ai, an, b, bi, bn, VALUE)
    c, ci, cn = _pool_row_pair(source, offsets, mask, IW, 4, VALUE)
    d, di, dn = _pool_row_pair(source, offsets, mask, IW, 6, VALUE)
    hi, hi_idx, hn = _merge_pool_winners(c, ci, cn, d, di, dn, VALUE)
    score, height_index, nan = _merge_pool_winners(lo, li, ln, hi, hi_idx, hn, VALUE)

    WINDOWS: tl.constexpr = BR * BW // 8
    RAW: tl.constexpr = source.dtype.element_ty != VALUE
    number = score.to(VALUE, bitcast=True) if RAW else score
    scores = tl.reshape(
        tl.where(nan, -float("inf"), number.to(tl.float32)), (WINDOWS, 8)
    )
    maximum = tl.max(scores, axis=1)
    # Every NaN outranks a number, and a later NaN outranks an earlier NaN.
    position = height_index * 8 + (columns[None, :] & 7)
    tied = tl.reshape(scores == maximum[:, None], (BR, BW))
    priority = tl.where(nan, 65 + position, tl.where(tied, 64 - position, 0))
    if RAW:
        # The low bit records the sign of the winning raw value.
        priority = 2 * priority + (score < 0).to(tl.int32)
    priority = tl.reshape(priority, (WINDOWS, 8))
    key = tl.max(priority.to(tl.float32), axis=1).to(tl.int32)
    if RAW:
        sign = key & 1
        key = key >> 1
    winning_nan = key > 64
    winner = tl.where(winning_nan, key - 65, 64 - key)
    winner = tl.reshape(winner, (BR, BW // 8))
    winning_nan = tl.reshape(winning_nan, (BR, BW // 8))
    result = tl.reshape(maximum, (BR, BW // 8))
    out_column = tl.arange(0, BW // 8)
    valid = row_ok[:, None] & (out_column[None, :] < OW)
    offset = winner // 8 * IW + out_column[None, :] * 8 + winner % 8
    if RAW:
        storage: tl.constexpr = source.dtype.element_ty
        neg_zero: tl.constexpr = -0x80000000 if VALUE == tl.float32 else -0x8000
        encoded = tl.where(winning_nan, float("nan"), result).to(VALUE)
        bits = encoded.to(storage, bitcast=True)
        signed_zero = tl.reshape(sign, (BR, BW // 8)) * neg_zero
        result = tl.where((result == 0) & ~winning_nan, signed_zero, bits).to(storage)
    else:
        reload = valid & (
            winning_nan | ((result.to(tl.int32, bitcast=True) & 0x7FFFFFFF) == 0)
        )
        if tl.max(tl.reshape(reload.to(tl.float32), (WINDOWS,)), axis=0) != 0:
            exact = tl.load(source + base + offset, reload, other=0)
            result = tl.where(reload, exact.to(tl.float32), result)
    out = row[:, None] * OW + out_column[None, :]
    tl.store(values + out, result, valid)
    tl.store(indices + out, (base_index + offset).to(tl.int64), valid)


@libentry()
@triton.jit(do_not_specialize=["ROWS", "IH", "IW", "OH", "OW"])
def _adaptive_max_pool2d_small_kernel(
    source,
    output,
    out_index,
    ROWS,
    IH,
    IW,
    OH,
    OW,
    BLOCK_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    POOL_H: tl.constexpr,
    POOL_W: tl.constexpr,
    OUT_W: tl.constexpr,
    VALUE_DTYPE: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    out_h = row % OH
    plane = row // OH
    row_valid = row < ROWS
    start_h = out_h * IH // OH
    end_h = ((out_h + 1) * IH + OH - 1) // OH
    h_lane = tl.arange(0, POOL_H)
    h = start_h[:, None] + h_lane[None, :]
    w = tl.arange(0, WIDTH)
    offset = (plane[:, None] * IH + h) * IW
    valid = row_valid[:, None] & (h < end_h[:, None])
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
    # Compare both zero signs as +0 and retain the selected sign in the index key.
    normalized = tl.where(magnitude == 0, 0, wire).to(raw_type)
    fvalue = normalized.to(dtype, bitcast=True).to(tl.float32)
    lane_valid = valid[:, :, None] & (w[None, None, :] < IW)
    scores = tl.where(lane_valid, tl.where(is_nan, float("inf"), fvalue), -float("inf"))
    best = tl.max(scores, axis=1)
    h_priorities = (
        2
        * tl.where(
            is_nan,
            POOL_H + h_lane[None, :, None] + 1,
            POOL_H - h_lane[None, :, None],
        )
        + sign
    ).to(tl.float32)
    best_h_priority = tl.max(
        tl.where((scores == best[:, None, :]) & lane_valid, h_priorities, 0.0),
        axis=1,
    )

    index_bound = POOL_H * IW
    if WIDTH * OUT_W <= 256:
        # Reuse the contiguous width strip for the seven overlapping windows.
        ow = tl.arange(0, OUT_W)
        start_w = ow * IW // OW
        end_w = ((ow + 1) * IW + OW - 1) // OW
        mask = (ow[:, None] < OW) & (w[None, :] >= start_w[:, None])
        mask = mask & (w[None, :] < end_w[:, None])
        window_score = tl.where(mask[None, :, :], best[:, None, :], -float("inf"))
        best_window = tl.max(window_score, axis=2)
        h_metadata = best_h_priority.to(tl.int32)
        h_choice = h_metadata >> 1
        nan_column = h_choice > POOL_H
        window_h = tl.where(nan_column, h_choice - POOL_H - 1, POOL_H - h_choice)
        spatial = window_h * IW + w[None, :]
        priority = tl.where(
            nan_column, index_bound + spatial + 1, index_bound - spatial
        )
        priority = priority * 2 + (h_metadata & 1)
        winners = mask[None, :, :] & (window_score == best_window[:, :, None])
        best_data = tl.max(
            tl.where(winners, priority[:, None, :], 0).to(tl.float32), axis=2
        ).to(tl.int32)
    else:
        linear = tl.arange(0, OUT_W * POOL_W)
        ow = linear // POOL_W
        start_w = ow * IW // OW
        end_w = ((ow + 1) * IW + OW - 1) // OW
        col = start_w + linear % POOL_W
        width_valid = (ow < OW) & (col < end_w)
        col = tl.where(width_valid, col, 0)
        gather_cols = col[None, :] + tl.zeros((BLOCK_ROWS, 1), tl.int32)
        window_values = tl.gather(best, gather_cols, axis=1)
        h_raw = tl.gather(best_h_priority, gather_cols, axis=1).to(tl.int32)
        h_priority = (h_raw >> 1).to(tl.float32)
        chosen_sign = h_raw & 1
        nan_column = h_priority > POOL_H
        window_h = tl.where(nan_column, h_priority - POOL_H - 1, POOL_H - h_priority)
        window_score = tl.where(width_valid[None, :], window_values, -float("inf"))
        window_score = tl.reshape(window_score, (BLOCK_ROWS, OUT_W, POOL_W))
        best_window = tl.max(window_score, axis=2)
        spatial = window_h * IW + col[None, :].to(tl.float32)
        priority = tl.where(
            nan_column, index_bound + spatial + 1, index_bound - spatial
        )
        priority = tl.where(width_valid[None, :], priority * 2 + chosen_sign, 0.0)
        priority = tl.reshape(priority, (BLOCK_ROWS, OUT_W, POOL_W))
        best_data = tl.max(
            tl.where(window_score == best_window[:, :, None], priority, 0.0), axis=2
        ).to(tl.int32)
    best_priority = best_data >> 1
    nan_winner = best_priority > index_bound
    best_index = tl.where(
        nan_winner, best_priority - index_bound - 1, index_bound - best_priority
    )
    local = start_h[:, None] * IW + best_index
    cols = tl.arange(0, OUT_W)
    store_valid = row_valid[:, None] & (cols[None, :] < OW)
    value = tl.where(nan_winner, float("nan"), best_window).to(dtype)
    raw_value = value.to(raw_type, bitcast=True)
    if dtype == tl.float32:
        negative_zero: tl.constexpr = -0x80000000
    else:
        negative_zero: tl.constexpr = -0x8000
    raw_value = tl.where(best_window == 0, (best_data & 1) * negative_zero, raw_value)
    output_offset = row[:, None] * OW + cols[None, :]
    tl.store(output + output_offset, raw_value.to(raw_type), store_valid)
    tl.store(out_index + output_offset, local.to(tl.int64), store_valid)


def _max_window(length, output):
    # Boundary residues occur in multiples of gcd(length, output).
    quotient, remainder = divmod(length, output)
    return quotient + (remainder != 0) + (remainder > math.gcd(length, output))


def adaptive_max_pool2d(input: torch.Tensor, output_size):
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

    oh, ow = output_size
    channels, ih, iw = input.shape[-3:]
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

    if (
        input.is_contiguous()
        and triton.cdiv(n_outputs // ow, 16) <= 65535
        and (ih, iw) == (8 * oh, 8 * ow)
        and iw <= 128
        and input.numel() < 2**31
    ):
        rows = n_outputs // ow
        planes = rows // oh
        block_rows = 32
        # Each program processes one output height across a tile of input planes.
        # Aligned output rows let independent programs write values and indices
        # without sharing a DMA block. The two existing unaligned layouts
        # retain their previously validated dispatch.
        row_aligned = (ow * output.element_size()) % 32 == 0 and (
            ow * indices.element_size()
        ) % 32 == 0
        if (
            planes >= 256
            and planes % block_rows == 0
            and (row_aligned or (oh, ow) in ((7, 7), (14, 14)))
        ):
            grid = (planes // block_rows, oh)
            source, target = input, output
            if ow == 7:
                raw_dtype = torch.int32 if input.dtype == torch.float32 else torch.int16
                source, target = input.view(raw_dtype), output.view(raw_dtype)
            with torch_device_fn.device(input.device):
                _balanced_uniform_kernel[grid](
                    source,
                    target,
                    indices,
                    planes,
                    iw,
                    oh,
                    ow,
                    block_rows,
                    triton.next_power_of_2(iw),
                    _VALUE_DTYPES[input.dtype],
                    multibuffer=False,
                )
            return output, indices
        reload_exceptional_only = iw >= 32 and rows >= 256
        block_rows = 32 if reload_exceptional_only or iw <= 64 else 16
        use_wide_tile = (
            reload_exceptional_only
            and iw > 64
            and input.dtype == torch.float16
            and rows % 64 == 0
        )
        if use_wide_tile:
            block_rows = 64
        launch_options = {"multibuffer": False} if use_wide_tile else {}
        with torch_device_fn.device(input.device):
            _adaptive_max_pool2d_uniform_kernel[(triton.cdiv(rows, block_rows),)](
                input,
                output,
                indices,
                rows,
                iw,
                oh,
                ow,
                block_rows,
                triton.next_power_of_2(iw),
                reload_exceptional_only,
                **launch_options,
            )
        return output, indices

    stride_n = input.stride(0) if input.ndim == 4 else 0
    stride_c, stride_h, stride_w = input.stride()[-3:]
    max_h, max_w = _max_window(ih, oh), _max_window(iw, ow)
    planes = n_outputs // (oh * ow)
    if (
        input.is_contiguous()
        and 16 <= ih <= 64
        and 16 <= iw <= 64
        and 4 <= oh <= 8
        and 4 <= ow <= 8
        and 4 <= min(max_h, max_w)
        and max(max_h, max_w) <= 8
        and planes <= 64
    ):
        block_rows = 4
        rows = planes * oh
        kh = triton.next_power_of_2(max_h)
        kw = triton.next_power_of_2(max_w)
        raw_dtype = torch.int32 if input.dtype == torch.float32 else torch.int16
        with torch_device_fn.device(input.device):
            _adaptive_max_pool2d_small_kernel[(triton.cdiv(rows, block_rows),)](
                input.view(raw_dtype),
                output.view(raw_dtype),
                indices,
                rows,
                ih,
                iw,
                oh,
                ow,
                block_rows,
                triton.next_power_of_2(iw),
                kh,
                kw,
                triton.next_power_of_2(ow),
                _VALUE_DTYPES[input.dtype],
                num_warps=4,
                multibuffer=False,
            )
        return output, indices
    input_span = sum(
        (size - 1) * stride for size, stride in zip(input.shape, input.stride())
    )
    block_outputs = min(128, triton.next_power_of_2(triton.cdiv(n_outputs, 40)))
    with torch_device_fn.device(input.device):
        _adaptive_max_pool2d_window_kernel[
            (min(65535, triton.cdiv(n_outputs, block_outputs)),)
        ](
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
            n_outputs + block_outputs >= 2**24,
            max(ih * iw, (ih + 1) * oh, (iw + 1) * ow) >= 2**24,
            block_outputs,
        )
    return output, indices
