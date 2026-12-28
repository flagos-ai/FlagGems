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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import get_device_properties
from flag_gems.utils.shape_utils import (
    MemOverlap,
    broadcastable_to,
    broadcasted_stride,
    has_internal_overlapping,
)

from .copy import _check_copy_overlap, copy_

logger = logging.getLogger(__name__)


@triton.jit
def _arctan2(y, x, PRECISE: tl.constexpr = False):
    y = y.to(tl.float32)
    x = x.to(tl.float32)
    y_bits = y.to(tl.int32, bitcast=True)
    x_bits = x.to(tl.int32, bitcast=True)
    ay = tl.abs(y)
    ax = tl.abs(x)
    small = tl.minimum(ay, ax, propagate_nan=tl.PropagateNan.ALL)
    large = tl.maximum(ay, ax, propagate_nan=tl.PropagateNan.ALL)

    # Reduce the ratio to [0, 1]. Replace undefined divisions on the axes
    # and the infinite diagonals with their limiting values.
    ratio = small / tl.where(large == 0.0, 1.0, large)
    ratio = tl.where(large == float("inf"), (small == large).to(tl.float32), ratio)
    square = ratio * ratio

    # Chebyshev interpolation of atan(sqrt(t))/sqrt(t) on t in [0, 1].
    if PRECISE:
        p = tl.fma(-0.00455979197272427, square, 0.0237805185480795)
        p = tl.fma(p, square, -0.0588297530721178)
        p = tl.fma(p, square, 0.0986886545301928)
        p = tl.fma(p, square, -0.1400329018274811)
        p = tl.fma(p, square, 0.1996696182925086)
        p = tl.fma(p, square, -0.3333181265560452)
        p = tl.fma(p, square, 0.99999988199649)
    else:
        # The degree-four fit has a maximum angle error of about 2e-5 radians.
        p = tl.fma(0.023286007732981773, square, -0.0907520179246645)
        p = tl.fma(p, square, 0.18446355750906354)
        p = tl.fma(p, square, -0.3315446193087207)
        p = tl.fma(p, square, 0.9999647984014692)
    angle = ratio * p

    angle = tl.where(ay > ax, 1.5707963267948966 - angle, angle)
    angle = tl.where(x_bits < 0, 3.141592653589793 - angle, angle)
    bits = angle.to(tl.int32, bitcast=True) | (y_bits & -2147483648)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _encode_binary64(value):
    bits = value.to(tl.float32).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    subnormal = fraction.to(tl.float32).to(tl.int32, bitcast=True)
    wide_exponent = tl.where(exponent == 255, 2047, exponent + 896)
    wide_exponent = tl.where(
        exponent == 0,
        tl.where(fraction == 0, 0, (subnormal >> 23) + 747),
        wide_exponent,
    )
    wide_fraction = tl.where(exponent == 0, subnormal & 0x7FFFFF, fraction)
    sign = ((bits >> 31).to(tl.int64) & 1) << 63
    return (
        sign | (wide_exponent.to(tl.int64) << 52) | (wide_fraction.to(tl.int64) << 29)
    )


@triton.jit
def _scale_binary64(bits, exponent, largest_exponent):
    high = ((bits >> 29) & 0x7FFFFF).to(tl.int32)
    low = (bits & 0x1FFFFFFF).to(tl.int32)
    fraction = tl.fma(
        high.to(tl.float32),
        1.1920928955078125e-7,
        low.to(tl.float32) * 2.220446049250313e-16,
    )
    mantissa = tl.where(exponent == 0, fraction, 1.0 + fraction)
    shift = tl.maximum(exponent, 1) - largest_exponent + 127
    scale = (tl.maximum(shift, 0) << 23).to(tl.float32, bitcast=True)
    value = mantissa * scale
    value = tl.where(
        exponent == 2047, tl.where((high | low) == 0, float("inf"), float("nan")), value
    )
    sign = (bits >> 32).to(tl.int32) & -2147483648
    return (value.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _arctan2_binary64(y, x):
    # Scale both coordinates by the same power of two before rounding to FP32.
    # The ratio is kept even when either original exponent is outside FP32.
    ey = ((y >> 52) & 0x7FF).to(tl.int32)
    ex = ((x >> 52) & 0x7FF).to(tl.int32)
    largest = tl.maximum(tl.maximum(ey, ex), 1)
    return _arctan2(
        _scale_binary64(y, ey, largest), _scale_binary64(x, ex, largest), True
    )


@triton.jit
def _negate_rhs(x, BINARY64: tl.constexpr):
    # Flip the sign bit, including +/- zero. FP64 is carried as raw bits.
    if BINARY64:
        return x ^ (-9223372036854775807 - 1)
    else:
        bits = x.to(tl.float32).to(tl.int32, bitcast=True)
        return (bits ^ -2147483648).to(tl.float32, bitcast=True)


@triton.jit
def _arctan2_values(y, x, Y_BINARY64: tl.constexpr, X_BINARY64: tl.constexpr):
    if Y_BINARY64 or X_BINARY64:
        if not Y_BINARY64:
            y = _encode_binary64(y)
        if not X_BINARY64:
            x = _encode_binary64(x)
        angle = _arctan2_binary64(y, x)
    else:
        angle = _arctan2(y, x)
    if Y_BINARY64:
        result = _encode_binary64(angle)
    else:
        result = angle
    return result


@triton.jit
def _broadcast_value(ptr, valid, BLOCK: tl.constexpr):
    # BiSheng cannot lower scalar FP16 fabs. Keep the half load vectorized.
    if ptr.dtype.element_ty == tl.float16:
        return tl.load(ptr + tl.zeros((BLOCK,), tl.int32), valid, other=0)
    else:
        return tl.full((BLOCK,), tl.load(ptr), ptr.dtype.element_ty)


@triton.jit
def _restore_gradient(value, shift, WIDE: tl.constexpr):
    # Delay the power-of-two adjustment until the last rounding. A wide
    # coordinate can have a tiny but still normal binary64 derivative.
    if WIDE:
        # Select on 32-bit fields. The Ascend vector select cannot take
        # binary64 data, and the normalized intermediates are FP32.
        bits = value.to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 255
        target = tl.maximum(0, tl.minimum(2047, exponent + 896 + shift))
        target = tl.where(exponent == 0, 0, tl.where(exponent == 255, 2047, target))
        keep = ((target > 0) & (target < 2047)) | (exponent == 255)
        fraction = tl.where(keep, bits & 0x7FFFFF, 0)
        sign = ((bits >> 31).to(tl.int64) & 1) << 63
        return sign | (target.to(tl.int64) << 52) | (fraction.to(tl.int64) << 29)
    else:
        # Mixed dtype output with FP32 range.
        step = tl.maximum(-126, tl.minimum(127, shift))
        factor = ((127 + step) << 23).to(tl.float32, bitcast=True)
        tail = tl.maximum(-127, tl.minimum(128, shift - step))
        extra = ((127 + tail) << 23).to(tl.float32, bitcast=True)
        return value * factor * extra


@triton.jit
def _wide_partials(y, x, grad, Y_WIDE: tl.constexpr, X_WIDE: tl.constexpr):
    if not Y_WIDE:
        y = _encode_binary64(y)
        grad = _encode_binary64(grad)
    if not X_WIDE:
        x = _encode_binary64(x)
    ey = ((y >> 52) & 2047).to(tl.int32)
    ex = ((x >> 52) & 2047).to(tl.int32)
    eg = ((grad >> 52) & 2047).to(tl.int32)
    common = tl.maximum(tl.maximum(ey, ex), 1)
    # Normalize the denominator and each numerator separately so squaring
    # 1e30 cannot overflow and a small coordinate need not round to zero.
    ys = _scale_binary64(y, ey, common)
    xs = _scale_binary64(x, ex, common)
    # Check the normalized coordinates, not their unscaled squares.
    # This preserves finite derivatives even far outside the FP32 range.
    norm = ys * ys + xs * xs
    inv = tl.where(norm == 0.0, 0.0, 1.0 / norm)
    g = _scale_binary64(grad, eg, tl.maximum(eg, 1))
    xm = _scale_binary64(x, ex, tl.maximum(ex, 1))
    ym = _scale_binary64(y, ey, tl.maximum(ey, 1))
    shift = tl.maximum(eg, 1) - 2 * common
    return (
        _restore_gradient(g * xm * inv, shift + tl.maximum(ex, 1), Y_WIDE),
        _restore_gradient(
            g * _negate_rhs(ym, False) * inv, shift + tl.maximum(ey, 1), X_WIDE
        ),
    )


@triton.jit
def _round_partial(value, dtype: tl.constexpr):
    if dtype == tl.bfloat16:
        # Preserve ATen's ties-to-even rounding before a broadcast reduction.
        bits = value.to(tl.int32, bitcast=True)
        bias = 32767 + ((bits >> 16) & 1)
        rounded = (bits + bias) & -65536
        special = (bits & 0x7F800000) == 0x7F800000
        return tl.where(special, bits, rounded).to(tl.float32, bitcast=True)
    else:
        return value.to(dtype).to(tl.float32)


@triton.jit
def _angle_gradients(y, x, grad, dy, dx, offsets, valid):
    # Match the rounding points of the individual ATen operations while
    # evaluating both partial derivatives in a single pass.
    yf = y.to(tl.float32)
    xf = x.to(tl.float32)
    g = grad.to(tl.float32)
    if x.dtype == y.dtype:
        yy = _round_partial(yf * yf, y.dtype)
        xx = _round_partial(xf * xf, x.dtype)
        radius = _round_partial(yy + xx, y.dtype)
        inv = _round_partial(1.0 / radius, y.dtype)
        gy = _round_partial(g * xf, y.dtype)
        gx = _round_partial(g * _negate_rhs(yf, False), y.dtype)
    else:
        radius = xf * xf + yf * yf
        inv = 1.0 / radius
        gy = g * xf
        gx = g * _negate_rhs(yf, False)
    # ATen masks a zero squared radius before multiplying
    # by either coordinate, so the signs of zero are retained.
    inv = tl.where(radius == 0.0, 0.0, inv)
    if dy is not None:
        tl.store(dy + offsets, _round_partial(gy * inv, y.dtype), valid)
    if dx is not None:
        tl.store(dx + offsets, _round_partial(gx * inv, x.dtype), valid)


@triton.jit(do_not_specialize=["numel"])
def _arctan2_flat(
    y_ptr,
    x_ptr,
    numel,
    BLOCK: tl.constexpr,
    X_SCALAR: tl.constexpr,
    Y_BINARY64: tl.constexpr,
    X_BINARY64: tl.constexpr,
    X_NEG: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    grad_ptr=None,
    dy_ptr=None,
    dx_ptr=None,
    GRAD_SCALAR: tl.constexpr = False,
):
    lanes = tl.arange(0, BLOCK)
    tiles = (numel - 1) // BLOCK + 1
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if WIDE_OFFSETS:
            start = tile.to(tl.int64) * BLOCK
        else:
            start = tile * BLOCK
        offsets = start + lanes
        valid = offsets < numel
        y = tl.load(y_ptr + offsets, valid, other=0)
        if X_SCALAR:
            x = _broadcast_value(x_ptr, valid, BLOCK)
        else:
            x = tl.load(x_ptr + offsets, valid, other=0)
        if X_NEG:
            x = _negate_rhs(x, X_BINARY64)
        if grad_ptr is None:
            result = _arctan2_values(y, x, Y_BINARY64, X_BINARY64)
            tl.store(y_ptr + offsets, result, valid)
        else:
            if GRAD_SCALAR:
                g = _broadcast_value(grad_ptr, valid, BLOCK)
            else:
                g = tl.load(grad_ptr + offsets, valid, other=0)
            if Y_BINARY64 or X_BINARY64:
                dy, dx = _wide_partials(y, x, g, Y_BINARY64, X_BINARY64)
                if dy_ptr is not None:
                    tl.store(dy_ptr + offsets, dy, valid)
                if dx_ptr is not None:
                    tl.store(dx_ptr + offsets, dx, valid)
            else:
                _angle_gradients(y, x, g, dy_ptr, dx_ptr, offsets, valid)


@triton.jit
def _logical_lane(span, stride):
    # UB offsets are small enough to recover the nearest lane in FP32.
    # Only exact multiples (checked in integer arithmetic) can be written.
    return (span.to(tl.float32) / stride.to(tl.float32) + 0.5).to(tl.int32)


@triton.jit
def _transpose_tile(
    y_ptr,
    x_ptr,
    row,
    start,
    rows,
    width,
    ys,
    xs,
    yr,
    BLOCK: tl.constexpr,
    X_NEG: tl.constexpr,
):
    # Read the RHS along its contiguous axis, transpose in UB, then update
    # disjoint row segments. The last lane of each segment belongs to the view.
    r = tl.arange(0, 16)
    c = tl.arange(0, BLOCK)
    span = tl.arange(0, 8 * BLOCK)
    n = tl.minimum(width - start, BLOCK)
    x = tl.load(
        x_ptr + (start + c[:, None]) * xs + (row + r[None, :]),
        (c[:, None] < n) & (r[None, :] < rows - row),
        other=0,
    )
    ptrs = y_ptr + (row + r[:, None]) * yr + start * ys + span[None, :]
    valid = (r[:, None] < rows - row) & (span[None, :] < (n - 1) * ys + 1)
    backing = tl.load(ptrs, valid, other=0)
    y = tl.gather(
        backing.to(tl.float32), tl.broadcast_to(c[None, :] * ys, (16, BLOCK)), axis=1
    )
    if X_NEG:
        x = _negate_rhs(x, False)
    angle = _arctan2(y, tl.trans(x))
    pos = _logical_lane(span, ys)
    values = tl.gather(
        angle,
        tl.broadcast_to(tl.minimum(pos, BLOCK - 1)[None, :], (16, BLOCK * 8)),
        axis=1,
    )
    write = valid & (pos * ys == span)[None, :]
    tl.store(ptrs, values, write)


@triton.jit(
    do_not_specialize=["rows", "width", "ys", "xs", "yr", "xr", "rank", "chunk"],
    do_not_specialize_on_alignment=["y_ptr", "x_ptr"],
)
def _arctan2_rows(
    y_ptr,
    x_ptr,
    rows,
    width,
    ys,
    xs,
    yr,
    xr,
    metadata,
    rank,
    chunk,
    TRANSPOSE: tl.constexpr,
    BLOCK: tl.constexpr,
    Y_DENSE: tl.constexpr,
    X_DENSE: tl.constexpr,
    X_REPEAT: tl.constexpr,
    X_NEG: tl.constexpr,
    grad_ptr=None,
    dy_ptr=None,
    dx_ptr=None,
    GRAD_SCALAR: tl.constexpr = False,
):
    # One scalar base calculation per row tile, without a layout tensor or
    # vector integer division. The inner axis can have gaps on either side.
    lanes = tl.arange(0, BLOCK)
    tiles = (width - 1) // chunk + 1
    if TRANSPOSE:
        for tile in range(
            tl.program_id(0), tl.cdiv(rows, 16) * tiles, tl.num_programs(0)
        ):
            row = tile // tiles
            _transpose_tile(
                y_ptr,
                x_ptr,
                row * 16,
                (tile - row * tiles) * BLOCK,
                rows,
                width,
                ys,
                xs,
                yr,
                BLOCK,
                X_NEG,
            )
    else:
        for tile in range(tl.program_id(0), rows * tiles, tl.num_programs(0)):
            row = tile // tiles
            start = (tile - row * tiles) * chunk
            count = tl.minimum(width - start, chunk)
            valid = lanes < count
            if metadata is None:
                y_base = y_ptr + row * yr
                x_base = x_ptr + row * xr
            else:
                y_base = y_ptr
                x_base = x_ptr
                for d in range(rank):
                    extent = tl.load(metadata + 3 * d)
                    coord = row % extent
                    row = row // extent
                    y_base += coord * tl.load(metadata + 3 * d + 1)
                    x_base += coord * tl.load(metadata + 3 * d + 2)
            if Y_DENSE:
                y = tl.load(y_base + start + lanes, valid, other=0)
            else:
                span = tl.arange(0, 2048)
                base = y_base + start * ys
                inside = span < (count - 1) * ys + 1
                backing = tl.load(base + span, inside, other=0)
                y = tl.gather(
                    backing.to(tl.float32), tl.where(valid, lanes, 0) * ys, axis=0
                )
            if X_REPEAT:
                x = _broadcast_value(x_base, valid, BLOCK)
            elif X_DENSE:
                x = tl.load(x_base + start + lanes, valid, other=0)
            else:
                physical = tl.arange(0, 2048)
                buf = tl.load(
                    x_base + start * xs + physical,
                    physical < (count - 1) * xs + 1,
                    other=0,
                )
                x = tl.gather(
                    buf.to(tl.float32), tl.where(valid, lanes, 0) * xs, axis=0
                )
            if X_NEG:
                x = _negate_rhs(x, False)
            if grad_ptr is not None:
                # Backward uses a contiguous snapshot and one logical row
                # per tile group. Load a broadcast RHS once per tile.
                offsets = row * width + start + lanes
                if GRAD_SCALAR:
                    g = _broadcast_value(grad_ptr, valid, BLOCK)
                else:
                    g = tl.load(grad_ptr + offsets, valid, other=0)
                _angle_gradients(y, x, g, dy_ptr, dx_ptr, offsets, valid)
            else:
                angle = _arctan2(y, x)
                if Y_DENSE:
                    tl.store(y_base + start + lanes, angle, valid)
                else:
                    pos = _logical_lane(span, ys)
                    values = tl.gather(angle, tl.minimum(pos, BLOCK - 1), axis=0)
                    write = inside & (pos * ys == span)
                    tl.store(base + span, values, write)


@triton.jit(
    do_not_specialize=["numel", "rank"],
    do_not_specialize_on_alignment=["y_ptr", "x_ptr"],
)
def _arctan2_strided(
    y_ptr,
    x_ptr,
    layout_ptr,
    numel,
    rank,
    BLOCK: tl.constexpr,
    Y_BINARY64: tl.constexpr,
    X_BINARY64: tl.constexpr,
    X_NEG: tl.constexpr,
    COPY_ONLY: tl.constexpr = False,
):
    lanes = tl.arange(0, BLOCK)
    tiles = (numel - 1) // BLOCK + 1
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        start = tile.to(layout_ptr.dtype.element_ty) * BLOCK
        valid = lanes < numel - start
        remaining = tl.where(valid, start + lanes, 0)
        y_offset = tl.zeros((BLOCK,), layout_ptr.dtype.element_ty)
        x_offset = tl.zeros((BLOCK,), layout_ptr.dtype.element_ty)
        for axis in range(rank):
            size = tl.load(layout_ptr + 3 * axis)
            y_stride = tl.load(layout_ptr + 3 * axis + 1)
            x_stride = tl.load(layout_ptr + 3 * axis + 2)
            coordinate = remaining % size
            remaining = remaining // size
            y_offset += coordinate * y_stride
            x_offset += coordinate * x_stride
        x = tl.load(x_ptr + x_offset, valid, other=0)
        if X_NEG:
            x = _negate_rhs(x, X_BINARY64)
        if COPY_ONLY:
            result = x
        else:
            y = tl.load(y_ptr + y_offset, valid, other=0)
            result = _arctan2_values(y, x, Y_BINARY64, X_BINARY64)
        tl.store(y_ptr + y_offset, result, valid)


def _layout(input, other):
    # Walk the least-strided destination axis first. Fuse adjacent axes when
    # each operand has a single stride throughout the combined dimension.
    x_strides = broadcasted_stride(other.shape, other.stride(), input.shape)
    axes = sorted(zip(input.stride(), x_strides, input.shape))
    layout = []
    for y_stride, x_stride, size in axes:
        if size == 1:
            continue
        if layout:
            inner_size, inner_y, inner_x = layout[-1]
            if (y_stride, x_stride) == (inner_size * inner_y, inner_size * inner_x):
                layout[-1] = (inner_size * size, inner_y, inner_x)
                continue
        layout.append((size, y_stride, x_stride))
    return layout


@lru_cache(maxsize=None)
def _vector_cores(device_index):
    properties = get_device_properties(device_index)
    if isinstance(properties, dict):
        return properties.get("num_vectorcore") or properties["vector_core_num"]
    return properties.vector_core_num


def _tile_size(numel, cores):
    if numel <= cores * 512:
        # A short launch does not need to fill every vector core.
        work = triton.cdiv(numel, max(1, cores // 4))
        return min(512, max(128, triton.next_power_of_2(work)))
    # Keep enough tiles to occupy the core grid as the working set grows.
    work = triton.next_power_of_2(numel // cores + 1) // 2
    return min(4096, max(512, work))


def _launch_views(y, x, layout, cores, y_wide, x_wide, x_neg):
    numel = y.numel()
    # Prove each segment has only one writer, including its unused lanes.
    y_last = x_last = 0
    disjoint = True
    for size, y_stride, x_stride in layout:
        disjoint = disjoint and y_stride > y_last
        y_last += (size - 1) * y_stride
        x_last += (size - 1) * x_stride
    largest = max(numel, y_last, x_last)
    if largest >= 2**31 or x_wide or y_wide or not disjoint:
        index_type = torch.int32 if largest < 2**31 else torch.int64
        metadata = torch.tensor(layout, dtype=index_type, device=y.device)
        # Bound gathered addresses and live angle temporaries in UB.
        block = 128
        grid = (min(cores, triton.cdiv(numel, block)),)
        _arctan2_strided[grid](
            y, x, metadata, numel, len(layout), block, y_wide, x_wide, x_neg
        )
        return

    width, ys, xs = layout[0]
    rows = numel // width
    _, yr, xr = layout[1] if len(layout) > 1 else (1, 0, 0)
    # The transpose tile holds 16 rows of 128 physical lanes.
    # Each strided row tile stages at most 2048 physical lanes.
    # Adapt its useful length at runtime, including sparse views
    # in which fewer than a vector of logical elements fit.
    transpose = len(layout) == 2 and xr == 1 and xs > 8 and ys <= 8
    step = max(ys, xs)
    metadata = (
        torch.tensor(layout[1:], dtype=torch.int32, device=y.device)
        if len(layout) > 2
        else None
    )
    if transpose:
        block = 16
    elif step > 1:
        block = 256
    else:
        block = min(
            1024,
            _tile_size(numel, cores),
            max(128, triton.next_power_of_2(width)),
        )
    chunk = block if transpose else min(block, max(1, 2048 // step))
    groups = triton.cdiv(rows, 16) if transpose else rows
    grid = (min(cores, groups * triton.cdiv(width, chunk)),)
    _arctan2_rows[grid](
        y,
        x,
        rows,
        width,
        ys,
        xs,
        yr,
        xr,
        metadata,
        len(layout) - 1,
        chunk,
        transpose,
        block,
        ys == 1,
        xs == 1,
        xs == 0,
        x_neg,
    )


def arctan2_(input, other):
    """Write atan2(input, other) in radians into a floating-point tensor.

    The right operand must broadcast to the destination. Return the original
    object with its dtype, layout and storage unchanged. Autograd supports
    first derivatives only. Binary64 uses exponent scaling with FP32
    mantissa arithmetic, not full double precision.
    """
    logger.debug("GEMS_ASCEND ARCTAN2_")
    if not input.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type "
            f"{input.dtype}"
        )
    if other.dtype.is_complex:
        raise RuntimeError("arctan2 is not implemented for complex tensors")
    if not broadcastable_to(other.shape, input.shape):
        raise RuntimeError("arctan2_ broadcast shape must match the destination")
    if input.device != other.device:
        if other.device.type != "cpu" or other.ndim != 0:
            raise RuntimeError("arctan2_ operands must be on the same device")
        # Like ATen, accept a CPU scalar on the accelerator path.
        other = other.to(input.device)
    if has_internal_overlapping(input) is MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location"
        )

    shared = input is not other and torch._C._is_alias_of(input, other)
    if (
        shared
        and torch.ops.aten.is_non_overlapping_and_dense(input)
        and torch.ops.aten.is_non_overlapping_and_dense(other)
    ):
        # Only the dense check is metadata-only. For general shared views
        # use the bounded snapshot below instead of a generic clone.
        _check_copy_overlap(input, other)
        shared = False

    if torch.is_grad_enabled() and (input.requires_grad or other.requires_grad):
        if input.requires_grad:
            if input.is_leaf:
                raise RuntimeError(
                    "a leaf Variable that requires grad is being used in an in-place operation."
                )
            base = input._base
            if base is not None and base.is_leaf and base.requires_grad:
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation."
                )
        return _InplaceArctan2.apply(input, other)
    _write_angles(input, _snapshot(other) if shared else other)
    # The composite alias has no automatic version update on this dispatch.
    torch.autograd.graph.increment_version(input)
    return input


def _snapshot(tensor):
    # A generic clone can exceed the Ascend grid limit for large tensors.
    dst = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    if tensor.is_contiguous() and not tensor.is_neg():
        return copy_(dst, tensor)
    # Some generic strided copies specialize on the shape and strides.
    # Reuse the dynamic gather for views and expanded right operands.
    if tensor.numel():
        neg = tensor.is_neg()
        src = tensor._neg_view() if neg else tensor
        layout = _layout(dst, src)
        wide = src.dtype == torch.float64
        last = sum((size - 1) * stride for size, _, stride in layout)
        index = torch.int64 if max(src.numel(), last) >= 2**31 else torch.int32
        with torch_device_fn.device(src.device):
            metadata = torch.tensor(layout, dtype=index, device=src.device)
            grid = (
                min(_vector_cores(src.device.index), triton.cdiv(src.numel(), 128)),
            )
            _arctan2_strided[grid](
                dst.view(torch.int64) if wide else dst,
                src.view(torch.int64) if wide else src,
                metadata,
                src.numel(),
                len(layout),
                128,
                wide,
                wide,
                neg,
                True,
            )
    return dst


class _InplaceArctan2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x):
        # Both coordinates must survive the overwrite, including self-aliases.
        original = _snapshot(y)
        if y is x:
            x = original
        elif torch._C._is_alias_of(y, x):
            x = _snapshot(x)
        ctx.save_for_backward(original, x)
        ctx.mark_dirty(y)
        _write_angles(y, x)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        y, x = ctx.saved_tensors
        need_y, need_x = ctx.needs_input_grad
        if not grad.numel():
            return (
                torch.zeros_like(y) if need_y else None,
                torch.zeros_like(x) if need_x else None,
            )
        # The engine sums the per-element RHS derivative to its input shape.
        scalar = x.numel() == 1
        grad_scalar = all(s == 0 for s in grad.stride())
        if grad.is_neg() or (not grad_scalar and not grad.is_contiguous()):
            grad = _snapshot(grad)
        dy = torch.empty_like(y) if need_y else None
        dx = torch.empty_like(y, dtype=x.dtype) if need_x else None
        y_wide = y.dtype == torch.float64
        x_wide = x.dtype == torch.float64
        numel = y.numel()
        with torch_device_fn.device(y.device):
            cores = _vector_cores(y.device.index)
            if not scalar and x.shape != y.shape:
                layout = _layout(y, x)
                if (
                    not (y_wide or x_wide or x.is_neg())
                    and x.is_contiguous()
                    and numel + 1024 <= 2**31
                    and len(layout) == 2
                    and layout[0][2] in (0, 1)
                ):
                    width, _, xs = layout[0]
                    rows, _, xr = layout[1]
                    block = min(1024, max(128, triton.next_power_of_2(width)))
                    grid = (min(cores, rows * triton.cdiv(width, block)),)
                    _arctan2_rows[grid](
                        y,
                        x,
                        rows,
                        width,
                        1,
                        xs,
                        width,
                        xr,
                        None,
                        1,
                        block,
                        False,
                        block,
                        True,
                        xs == 1,
                        xs == 0,
                        False,
                        grad,
                        dy,
                        dx,
                        grad_scalar,
                    )
                    return dy, dx
                x = x.expand(y.shape)
            if x.is_neg() or not x.is_contiguous():
                x = _snapshot(x)
            block = 128 if y_wide or x_wide else min(_tile_size(numel, cores), 2048)
            grid = (min(cores, triton.cdiv(numel, block)),)
            _arctan2_flat[grid](
                y.view(torch.int64) if y_wide else y,
                x.view(torch.int64) if x_wide else x,
                numel,
                block,
                scalar,
                y_wide,
                x_wide,
                False,
                numel + block > 2**31,
                grad.view(torch.int64) if y_wide else grad,
                dy.view(torch.int64) if y_wide and need_y else dy,
                dx.view(torch.int64) if x_wide and need_x else dx,
                grad_scalar,
            )
        return dy, dx


def _write_angles(input, other):
    # atan2(-y, x) = -atan2(y, x), so the destination's lazy sign
    # cancels between read and write. Only the RHS sign needs evaluation.
    x_neg = other.is_neg()
    if input.is_neg():
        input = input._neg_view()
    if x_neg:
        other = other._neg_view()
    numel = input.numel()
    if numel:
        y_wide = input.dtype == torch.float64
        x_wide = other.dtype == torch.float64
        y = input.view(torch.int64) if y_wide else input
        x = other.view(torch.int64) if x_wide else other
        same_shape = input.shape == other.shape
        scalar_rhs = other.numel() == 1 and not same_shape
        flat = input.is_contiguous() and (
            scalar_rhs or (same_shape and other.is_contiguous())
        )
        if not flat and (
            scalar_rhs or (same_shape and input.stride() == other.stride())
        ):
            flat = torch.ops.aten.is_non_overlapping_and_dense(input)
        with torch_device_fn.device(input.device):
            cores = _vector_cores(input.device.index)
            if flat:
                block = _tile_size(numel, cores)
                # Binary64 stages raw bits, exponents and scaled mantissas
                # for both operands. The normal 4096-lane tile exceeds UB.
                if y_wide or x_wide:
                    block = min(block, 1024)
                grid = (min(cores, triton.cdiv(numel, block)),)
                _arctan2_flat[grid](
                    y,
                    x,
                    numel,
                    block,
                    scalar_rhs,
                    y_wide,
                    x_wide,
                    x_neg,
                    numel + block > 2**31,
                )
            else:
                _launch_views(y, x, _layout(input, other), cores, y_wide, x_wide, x_neg)
