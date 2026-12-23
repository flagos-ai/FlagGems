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
from flag_gems.utils.codegen_config_utils import get_codegen_config

from .copy import copy_

logger = logging.getLogger(__name__)


@triton.jit
def _round_nearest_even(value):
    # Signed bias moves |value| below 2**23 to a binade with unit ULP.
    # Larger finite values are already integral. Keep the multiply separate.
    bias = tl.where(value < 0, -8388608.0, 8388608.0)
    rounded = (value + bias) - bias
    return tl.where(tl.abs(value) < 8388608.0, rounded, value)


@triton.jit
def _reciprocal(scale):
    raw = scale.to(tl.int32, bitcast=True)
    sign = raw & -2147483648
    fraction = raw & 0x007FFFFF
    exponent = ((raw >> 23) & 255).to(tl.int32)
    subnormal_bits = fraction.to(tl.float32).to(tl.int32, bitcast=True)
    mantissa = tl.where(exponent == 0, subnormal_bits & 0x007FFFFF, fraction)
    scale_exponent = tl.where(
        exponent == 0, (subnormal_bits >> 23).to(tl.int32) - 149, exponent
    )
    significand = mantissa | 0x00800000
    shift = tl.maximum(scale_exponent - 252, 0)
    normalized = (mantissa | 0x3F800000).to(tl.float32, bitcast=True)
    estimate = tl.fdiv(1.0, normalized)
    guess = (
        (estimate.to(tl.int32, bitcast=True) - 0x3F000000 + (1 << 23)) >> shift
    ).to(tl.int32)
    # The midpoint target is 2**(48-shift). Its low 32 bits are zero.
    # The FP32 estimate is within a few ULPs, so the exact signed residual
    # fits in 32 bits even though the uncentered product is wider.
    residual = significand * (2 * guess)
    rounded = (
        guess
        + (residual < -significand).to(tl.int32)
        - (residual > significand).to(tl.int32)
    )
    encoded = tl.where(
        scale_exponent >= 253,
        rounded,
        ((252 - scale_exponent) << 23) + rounded,
    )
    encoded = tl.where(scale_exponent < -1, 0x7F800000, encoded)
    encoded = tl.where(exponent == 255, tl.where(fraction == 0, 0, raw), encoded)
    return (encoded | sign).to(tl.float32, bitcast=True)


@triton.jit
def _quantize(x, scale, inverse, zero, quant_min, quant_max):
    scale = scale.to(tl.float32)
    value = x.to(tl.float32) * inverse
    zero_fp32 = zero.to(tl.float32)
    if zero.dtype.is_floating():
        q = _round_nearest_even(value + zero_fp32)
    else:
        q = _round_nearest_even(value) + zero_fp32
    # The target's ATen conversion maps NaN to zero and saturates overflow.
    q = tl.where(q == q, q, 0.0)
    lower = q >= quant_min
    upper = q <= quant_max
    clamped = tl.where(lower, tl.where(upper, q, quant_max), quant_min)
    return (clamped - zero_fp32) * scale, lower & upper


@triton.jit(
    do_not_specialize=[
        "row_size",
        "channels",
        "num_tiles",
        "tiles_per_row",
        "quant_min",
        "quant_max",
    ]
)
def _quantize_dense_rows(
    X,
    S,
    Z,
    Y,
    M,
    row_size,
    channels,
    num_tiles,
    tiles_per_row,
    quant_min,
    quant_max,
    BLOCK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    for tile in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        row = tile // tiles_per_row
        col = (tile % tiles_per_row) * BLOCK + lane
        valid = col < row_size
        base = row.to(tl.int64) if WIDE_OFFSETS else row
        offset = base * row_size + col
        channel = row % channels
        scale = tl.load(S + channel).to(tl.float32)
        inverse = _reciprocal(scale)
        zero = tl.load(Z + channel)

        x = tl.load(X + offset, valid, other=0).to(tl.float32)
        value, mask = _quantize(x, scale, inverse, zero, quant_min, quant_max)
        tl.store(Y + offset, value, valid)
        tl.store(M + offset, mask, valid)


@triton.jit(
    do_not_specialize=[
        "row_size",
        "num_rows",
        "num_column_tiles",
        "column_groups",
        "row_groups",
        "quant_min",
        "quant_max",
    ]
)
def _quantize_channel_last(
    X,
    S,
    Z,
    Y,
    M,
    row_size,
    num_rows,
    num_column_tiles,
    column_groups,
    row_groups,
    quant_min,
    quant_max,
    BLOCK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    for tile in tl.range(pid % column_groups, num_column_tiles, column_groups):
        col = tile * BLOCK + lane
        valid = col < row_size
        scale = tl.load(S + col, valid, other=1).to(tl.float32)
        inverse = _reciprocal(scale)
        zero = tl.load(Z + col, valid, other=0)
        for row in tl.range(pid // column_groups, num_rows, row_groups):
            base = row.to(tl.int64) if WIDE_OFFSETS else row
            offset = base * row_size + col
            x = tl.load(X + offset, valid, other=0).to(tl.float32)
            value, mask = _quantize(x, scale, inverse, zero, quant_min, quant_max)
            tl.store(Y + offset, value, valid)
            tl.store(M + offset, mask, valid)


@triton.jit(
    do_not_specialize=[
        "outer_dims",
        "spacing",
        "s_step",
        "z_step",
        "x_channel",
        "y_channel",
        "m_channel",
        "x_step",
        "y_step",
        "m_step",
        "channels",
        "width",
        "tiles",
        "tiles_per_row",
        "quant_min",
        "quant_max",
    ],
    do_not_specialize_on_alignment=["X", "S", "Z", "Y", "M"],
)
def _quantize_strided(
    X,
    S,
    Z,
    Y,
    M,
    layout,
    outer_dims,
    spacing,
    s_step,
    z_step,
    x_channel,
    y_channel,
    m_channel,
    x_step,
    y_step,
    m_step,
    channels,
    width,
    tiles,
    tiles_per_row,
    quant_min,
    quant_max,
    BLOCK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    # One row belongs to one channel. Decode the other dimensions once per
    # tile, keeping all extents and strides in runtime arguments.
    lane = tl.arange(0, BLOCK)
    for tile in tl.range(tl.program_id(0), tiles, tl.num_programs(0)):
        row_count = tiles // tiles_per_row
        # Consecutive programs own different rows, keeping the stores of
        # adjacent stripes apart. Each part covers one residue modulo spacing.
        row = tile % row_count
        channel = row % channels
        part = tile // row_count
        start = part // spacing * BLOCK * spacing + part % spacing
        active = (tl.maximum(width - start, 0) + spacing - 1) // spacing
        valid = lane < active
        c = channel.to(tl.int64) if WIDE_OFFSETS else channel
        scale = tl.load(S + c * s_step).to(tl.float32)
        inverse = _reciprocal(scale)
        zero = tl.load(Z + c * z_step)
        x_base = c * x_channel
        y_base = c * y_channel
        m_base = c * m_channel
        outer = row // channels
        if layout is not None:
            for dim in range(outer_dims):
                extent = tl.load(layout + 4 * dim)
                coord = outer % extent
                outer //= extent
                pos = coord.to(tl.int64) if WIDE_OFFSETS else coord
                x_base += pos * tl.load(layout + 4 * dim + 1)
                y_base += pos * tl.load(layout + 4 * dim + 2)
                m_base += pos * tl.load(layout + 4 * dim + 3)

        # Keep the starting offset separate from the affine lane index.
        # A two-dimensional transfer with a single live element per inner
        # block lets the backend use strided DMA without touching view gaps.
        first = start.to(tl.int64) if WIDE_OFFSETS else start
        idx = lane.to(tl.int64) if WIDE_OFFSETS else lane
        x_base += first * x_step
        y_base += first * y_step
        m_base += first * m_step
        x_off = x_base + idx * (spacing * x_step)
        y_off = y_base + idx * (spacing * y_step)
        m_off = m_base + idx * (spacing * m_step)
        pad_y = tl.arange(0, 8)
        if (x_step == 1) & (spacing == 1):
            x = tl.load(X + x_base + idx, valid, other=0).to(tl.float32)
        else:
            samples = tl.load(
                X + x_off[:, None] + pad_y[None, :],
                valid[:, None] & (pad_y[None, :] < 1),
                other=0,
            )
            x = tl.sum(samples.to(tl.float32), axis=1)
        value, mask = _quantize(x, scale, inverse, zero, quant_min, quant_max)
        if (y_step == 1) & (m_step == 1):
            tl.store(Y + y_base + idx, value, valid)
            tl.store(M + m_base + idx, mask, valid)
        else:
            pad_m = tl.arange(0, 32)
            tl.store(
                Y + y_off[:, None] + pad_y[None, :],
                value[:, None],
                valid[:, None] & (pad_y[None, :] < 1),
            )
            tl.store(
                M + m_off[:, None] + pad_m[None, :],
                mask[:, None],
                valid[:, None] & (pad_m[None, :] < 1),
            )


def _launch_strided(tensors, axis, quant_min, quant_max, cores):
    x, scale, zero, y, mask = tensors
    views = x, y, mask
    dims = [d for d in range(x.ndim) if d != axis]
    # Prefer contiguous input and then the longest available row.
    inner = max(dims, key=lambda d: (x.stride(d) == 1, x.size(d)), default=None)
    width = x.size(inner) if inner is not None else 1
    strides = (
        scale.stride(0),
        zero.stride(0),
        *(t.stride(axis) for t in views),
        *(t.stride(inner) if inner is not None else 1 for t in views),
    )
    layout = tuple(
        n
        for d in dims
        if d != inner
        for n in (x.size(d), *(t.stride(d) for t in views))
    )
    # Each lane needs a padded mask block and a value block in UB.
    # For an interleaved mask, two adjacent lanes can hit the same 32-byte
    # block. Sixteen stripes separate writers by at least 32 bytes even for
    # a stride of two. Unit stride can use a single contiguous transfer.
    mask_step = strides[-1]
    scatter = 1 < mask_step < 32
    block = 32 if scatter else 128
    spacing = min(width, 16) if scatter else 1
    tiles_per_row = triton.cdiv(width, block * spacing) * spacing
    tiles = x.numel() // width * tiles_per_row
    wide = x.numel() >= 2**31 or any(
        t.untyped_storage().nbytes() >= 2**31 for t in tensors
    )
    # Tuple arguments can re-specialize on each member's alignment. Pass
    # row strides individually and keep any outer dimensions in device data.
    outer = None
    if layout:
        outer = torch.tensor(
            layout, device=x.device, dtype=torch.int64 if wide else torch.int32
        )
    _quantize_strided[(min(tiles, cores),)](
        *tensors,
        outer,
        len(layout) // 4,
        spacing,
        *strides,
        x.size(axis),
        width,
        tiles,
        tiles_per_row,
        quant_min,
        quant_max,
        BLOCK=block,
        WIDE_OFFSETS=wide,
        enable_fp_fusion=False,
    )


def _launch_dense(
    input, scale, zero_point, out0, out1, inner, channels, quant_min, quant_max, cores
):
    channel_last = inner == 1
    row_size = channels if channel_last else inner

    elements = input.numel()
    rows = elements // row_size
    block = min(2048, max(32, triton.next_power_of_2(triton.cdiv(elements, cores))))
    block = min(block, max(32, triton.next_power_of_2(row_size)))
    tiles_per_row = triton.cdiv(row_size, block)
    tensors = input, scale, zero_point, out0, out1
    wide = elements >= 2**31
    if channel_last:
        column_groups = min(tiles_per_row, cores)
        row_groups = min(rows, cores // column_groups)
        _quantize_channel_last[(row_groups * column_groups,)](
            *tensors,
            row_size,
            rows,
            tiles_per_row,
            column_groups,
            row_groups,
            quant_min,
            quant_max,
            BLOCK=block,
            WIDE_OFFSETS=wide,
            enable_fp_fusion=False,
        )
    else:
        tiles = rows * tiles_per_row
        _quantize_dense_rows[(min(tiles, cores),)](
            *tensors,
            row_size,
            channels,
            tiles,
            tiles_per_row,
            quant_min,
            quant_max,
            BLOCK=block,
            WIDE_OFFSETS=wide,
            enable_fp_fusion=False,
        )


def _validate(input, scale, zero_point, axis, quant_min, quant_max, out0, out1):
    if not 0 <= axis < input.ndim:
        raise RuntimeError(f"Axis {axis} is out of range for a {input.ndim}-D input")
    if input.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise RuntimeError("input must be float16, float32 or bfloat16")
    if scale.ndim != 1 or zero_point.ndim != 1:
        raise RuntimeError("scale and zero_point must be one-dimensional")
    if scale.numel() != input.shape[axis] or zero_point.numel() != input.shape[axis]:
        raise RuntimeError("scale and zero_point must match the channel dimension")
    if scale.dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError("scale must be float32 or bfloat16")
    if zero_point.dtype not in (torch.int32, torch.float32, torch.float16):
        raise RuntimeError("zero_point must be int32, float32 or float16")
    if zero_point.dtype == torch.int32 and zero_point.numel() == 0:
        raise RuntimeError("integer zero_point must not be empty")
    if quant_min > quant_max:
        raise RuntimeError("quant_min must be less than or equal to quant_max")
    if out0.dtype != input.dtype or out1.dtype != torch.bool:
        raise RuntimeError("out0 must match the input dtype and out1 must be bool")
    if any(t.device != input.device for t in (scale, zero_point, out0, out1)):
        raise RuntimeError("all tensors must be on the same device")


def _resize_out(out, shape):
    if out.shape != shape:
        out.resize_(shape)
    elif torch._debug_has_internal_overlap(out) == 1:
        raise RuntimeError("multiple output elements refer to the same memory location")


def _requires_staging(input, scale, zero_point, out0, out1):
    # The ATen .out wrapper computes both results before copying them. Preserve
    # reads when an output aliases another tensor with a different index map.
    alias = torch._C._is_alias_of
    if alias(out0, input) and (
        out0.shape != input.shape
        or out0.stride() != input.stride()
        or out0.storage_offset() != input.storage_offset()
    ):
        return True
    return any(
        alias(out, qparam) for out in (out0, out1) for qparam in (scale, zero_point)
    ) or (alias(out1, input) or alias(out0, out1))


def _launch_quantization(
    input, scale, zero_point, axis, quant_min, quant_max, out0, out1
):
    elements = input.numel()
    if not elements:
        return

    channels = input.shape[axis]
    inner = math.prod(input.shape[axis + 1 :])
    tensors = input, scale, zero_point, out0, out1
    with torch_device_fn.device(input.device):
        cores = min(
            get_codegen_config().max_grid_size[0],
            torch_device_fn.get_device_properties(input.device).vector_core_num,
        )
        if all(t.is_contiguous() for t in tensors):
            _launch_dense(
                input,
                scale,
                zero_point,
                out0,
                out1,
                inner,
                channels,
                quant_min,
                quant_max,
                cores,
            )
        else:
            _launch_strided(tensors, axis, quant_min, quant_max, cores)


def fake_quantize_per_channel_affine_cachemask_out(
    input, scale, zero_point, axis, quant_min, quant_max, *, out0, out1
):
    """Write fake-quantized values and an inclusive range mask into two outputs.

    Scale and zero_point are vectors of length input.size(axis). For integer
    zero points rounding precedes the shift, while floating zero points shift
    before rounding. Both outputs retain their identity, even after resizing.
    """
    logger.debug("GEMS_ASCEND FAKE_QUANTIZE_PER_CHANNEL_AFFINE_CACHEMASK_OUT")
    _validate(input, scale, zero_point, axis, quant_min, quant_max, out0, out1)
    shape = input.shape
    if input.numel() and _requires_staging(input, scale, zero_point, out0, out1):
        staged0 = torch.empty(shape, dtype=out0.dtype, device=input.device)
        staged1 = torch.empty(shape, dtype=torch.bool, device=input.device)
        _launch_quantization(
            input, scale, zero_point, axis, quant_min, quant_max, staged0, staged1
        )
        _resize_out(out0, shape)
        copy_(out0, staged0)
        _resize_out(out1, shape)
        copy_(out1, staged1)
        return out0, out1
    _resize_out(out0, shape)
    _resize_out(out1, shape)
    _launch_quantization(
        input, scale, zero_point, axis, quant_min, quant_max, out0, out1
    )
    return out0, out1
