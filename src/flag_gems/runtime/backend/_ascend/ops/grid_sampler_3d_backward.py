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
from triton.language.extra.cann import extension

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import get_device_properties, libentry

logger = logging.getLogger(__name__)


@triton.jit
def _coordinate(g, size, align: tl.constexpr, padding: tl.constexpr):
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    direction = tl.full(g.shape, 1.0, tl.float32)
    original = g
    if padding == 2:
        # Reflection is a triangular wave of period four in normalized space.
        magnitude = tl.abs(g)
        phase = magnitude - tl.floor(magnitude * 0.25) * 4.0
        reflected = (phase > 1.0) & (phase <= 3.0)
        folded = tl.where(
            phase <= 1.0, phase, tl.where(reflected, 2.0 - phase, phase - 4.0)
        )
        g = tl.where(g < 0.0, -folded, folded)
        direction = tl.where(reflected, -1.0, 1.0)

    raw = tl.fma(g, scale, center)
    if padding == 0:
        mapped = tl.where((raw >= -1.0) & (raw <= size), raw, -2.0)
        interior = mapped == raw
    else:
        clamped = tl.minimum(tl.maximum(raw, 0.0), size - 1.0)
        mapped = tl.where(raw == raw, clamped, -2.0)
        interior = (raw > 0.0) & (raw < size - 1.0)
    if padding == 2 and align:
        singleton = size == 1
        g = tl.where(singleton, original, g)
        mapped = tl.where(singleton, 0.0, mapped)
        interior &= ~singleton
    return g, mapped, interior, tl.where(interior, scale * direction, 0.0)


@triton.jit
def _linear_axis(g, size, align: tl.constexpr, padding: tl.constexpr):
    folded, mapped, interior, multiplier = _coordinate(g, size, align, padding)
    floor = tl.floor(mapped)
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    # Split the normalized coordinate before scaling. This retains the low
    # fractional bits when Ascend lowers FP32 multiply-add as separate operations.
    hi = tl.floor(folded * 4096.0) * (1.0 / 4096.0)
    fraction = ((hi * scale) + (center - floor)) + (folded - hi) * scale
    fraction = tl.where(interior, fraction, mapped - floor)
    correction = tl.where(fraction < 0.0, -1, (fraction >= 1.0).to(tl.int32))
    return floor.to(tl.int32) + correction, fraction - correction, multiplier


@triton.jit
def _nearest_axis(g, size, align: tl.constexpr, padding: tl.constexpr):
    folded, mapped, interior, _ = _coordinate(g, size, align, padding)
    floor = tl.floor(mapped)
    midpoint = floor + 0.5
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    residual = tl.fma(folded, scale, center - midpoint)
    diff = tl.where((mapped == midpoint) & interior, residual, mapped - midpoint)
    i = floor.to(tl.int32)
    return i + ((diff > 0) | ((diff == 0) & ((i & 1) != 0))).to(tl.int32)


@triton.jit
def _blend(lo, hi, fraction):
    return lo * (1.0 - fraction) + hi * fraction


@triton.jit
def _decode_f64(lo, hi):
    sign = hi & (-2147483648)
    exp = (hi >> 20) & 0x7FF
    fraction_hi = hi & 0x000FFFFF
    fraction = (fraction_hi << 3) | ((lo >> 29) & 7)
    tail = lo & 0x1FFFFFFF
    round_up = (tail > 0x10000000) | ((tail == 0x10000000) & ((fraction & 1) != 0))
    normal = ((exp - 896) << 23) + fraction + round_up.to(tl.int32)

    shift = tl.maximum(1, tl.minimum(897 - exp, 24))
    leading = fraction | 0x00800000
    unit = 1 << (shift - 1)
    sub = leading >> shift
    sticky = ((leading & (unit - 1)) != 0) | (tail != 0)
    sub_round_up = ((leading & unit) != 0) & (sticky | ((sub & 1) != 0))
    subnormal = sub + sub_round_up.to(tl.int32)

    encoded = tl.where(exp >= 897, normal, subnormal)
    encoded = tl.where(exp < 873, 0, encoded)
    encoded = tl.where(exp > 1150, 0x7F800000, encoded)
    is_nan = (exp == 2047) & ((fraction_hi != 0) | (lo != 0))
    encoded = tl.where(is_nan, 0x7FC00000, encoded)
    return (sign | encoded).to(tl.float32, bitcast=True)


@triton.jit
def _encode_f64(value):
    bits = value.to(tl.int32, bitcast=True)
    sign = bits & (-2147483648)
    exp = (bits >> 23) & 0xFF
    fraction = bits & 0x007FFFFF
    norm = fraction
    adjustment = tl.full(exp.shape, 0, tl.int32)
    for power in tl.static_range(4, -1, -1):
        step = 1 << power
        shift = tl.where(norm < (1 << (24 - step)), step, 0)
        norm = norm << shift
        adjustment += shift
    subnormal = (exp == 0) & (fraction != 0)
    exponent = tl.where(exp == 0, tl.where(subnormal, 897 - adjustment, 0), exp + 896)
    exponent = tl.where(exp == 255, 2047, exponent)
    mantissa = tl.where(subnormal, norm & 0x007FFFFF, fraction)
    return mantissa << 29, sign | (exponent << 20) | (mantissa >> 3)


@triton.jit
def _load_value(src, offset, mask, fp64: tl.constexpr):
    if fp64:
        offset = 2 * offset.to(tl.int64)
        value = _decode_f64(
            tl.load(src + offset, mask, 0), tl.load(src + offset + 1, mask, 0)
        )
    else:
        value = tl.load(src + offset, mask, 0)
    return value


@triton.jit
def _store_value(dst, offset, value, mask, fp64: tl.constexpr):
    if fp64:
        lo, hi = _encode_f64(value)
        offset = 2 * offset.to(tl.int64)
        tl.store(dst + offset, lo, mask)
        tl.store(dst + offset + 1, hi, mask)
    else:
        tl.store(dst + offset, value, mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "batch",
        "channels",
        "volume",
        "height",
        "width",
        "pitch",
        "stride_n",
        "stride_c",
        "stride_d",
        "stride_h",
        "stride_w",
    ],
)
def _transpose_channels(
    Source,
    Target,
    batch,
    channels,
    volume,
    height,
    width,
    pitch,
    stride_n,
    stride_c,
    stride_d,
    stride_h,
    stride_w,
    block_c: tl.constexpr,
    block_p: tl.constexpr,
    reverse: tl.constexpr,
    strided: tl.constexpr,
    read_block: tl.constexpr,
    fp64: tl.constexpr,
    index_type: tl.constexpr,
):
    spatial_tiles = tl.cdiv(volume, block_p)
    channel_tiles = pitch // block_c if read_block else tl.cdiv(channels, block_c)
    batch_tiles = spatial_tiles * channel_tiles
    for tile in range(tl.program_id(0), batch * batch_tiles, tl.num_programs(0)):
        n = (tile // batch_tiles).to(index_type)
        c = (tile // spatial_tiles % channel_tiles) * block_c + tl.arange(0, block_c)
        p = (tile % spatial_tiles) * block_p + tl.arange(0, block_p)
        packed = (n * volume + p[:, None]) * pitch + c[None, :]
        valid = (c[:, None] < channels) & (p < volume)[None, :]
        if read_block:
            # Fold spatially affine slices into DMA rows. Select the requested
            # samples in UB and never load beyond the final logical element.
            row_start = (tile % spatial_tiles) * block_p
            col = tl.arange(0, read_block)
            offset = row_start.to(index_type) * stride_w + col
            base = n * stride_n + c.to(index_type) * stride_c
            end = (volume - 1).to(index_type) * stride_w
            data = tl.load(
                Source + base[:, None] + offset[None, :],
                (c[:, None] < channels) & (offset[None, :] <= end),
                0,
            )
            if read_block == block_p:
                value = data
            elif read_block == 2 * block_p:
                # A pair of interleaved streams fits a single split in UB.
                value, _ = tl.split(tl.reshape(data, (block_c, block_p, 2)))
            else:
                lane = tl.arange(0, block_p) * stride_w
                index = tl.broadcast_to(lane[None, :], (block_c, block_p))
                value = tl.gather(data, index, axis=1)
            tl.store(Target + packed, tl.trans(value), (p < volume)[:, None])
        else:
            if strided:
                z = p // (height * width)
                y = p // width % height
                x = p % width
                spatial = (
                    z.to(index_type) * stride_d
                    + y.to(index_type) * stride_h
                    + x.to(index_type) * stride_w
                )
                original = (
                    n * stride_n
                    + c[:, None].to(index_type) * stride_c
                    + spatial[None, :]
                )
            else:
                original = (n * channels + c[:, None]) * volume + p[None, :]
            if reverse:
                value = tl.load(Source + packed, (p < volume)[:, None], 0)
                _store_value(Target, original, tl.trans(value), valid, fp64)
            else:
                value = _load_value(Source, original, valid, fp64)
                tl.store(Target + packed, tl.trans(value), (p < volume)[:, None])


@triton.jit
def _packed_corner(
    Vol,
    Acc,
    v,
    n,
    d,
    h,
    w,
    ix,
    iy,
    iz,
    c,
    u,
    weight,
    scatter: tl.constexpr,
    gather: tl.constexpr,
    index_type: tl.constexpr,
):
    value = tl.full(c.shape, 0.0, tl.float32)
    if (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (iz >= 0) & (iz < d):
        base = (((n.to(index_type) * d + iz) * h + iy) * w + ix) * v + c
        if scatter:
            tl.atomic_add(Acc + base, u * weight, sem="relaxed")
        if gather:
            value = tl.load(Vol + base).to(tl.float32)
    return value


@libentry()
@triton.jit(
    do_not_specialize=[
        "d",
        "h",
        "w",
        "points",
        "n_batch",
        "pitch",
        "channel_tiles",
        "out_plane",
        "out_width",
        "gs_n",
        "gs_d",
        "gs_h",
        "gs_w",
        "gs_coord",
    ]
)
def _packed_backward(
    Volume,
    Upstream,
    Grid,
    Accum,
    Out,
    d,
    h,
    w,
    points,
    n_batch,
    pitch,
    channel_tiles,
    out_plane,
    out_width,
    gs_n,
    gs_d,
    gs_h,
    gs_w,
    gs_coord,
    block_c: tl.constexpr,
    split_channels: tl.constexpr,
    strided_grid: tl.constexpr,
    nearest: tl.constexpr,
    index_type: tl.constexpr,
    align: tl.constexpr,
    padding: tl.constexpr,
    block: tl.constexpr,
    scatter: tl.constexpr,
    gather: tl.constexpr,
):
    pblocks = tl.cdiv(points, block)
    batch_tiles = pblocks * channel_tiles
    for tile in range(tl.program_id(0), n_batch * batch_tiles, tl.num_programs(0)):
        n = tile // batch_tiles
        ct = (tile // pblocks) % channel_tiles
        start = (tile % pblocks) * block
        local = tl.arange(0, block)
        interleaved = tl.arange(0, block * 4)
        row = (n.to(index_type) * points + start) * 3
        valid = interleaved < tl.minimum(block, points - start) * 3
        if strided_grid:
            p = start + local
            z_out = p // out_plane
            y_out = (p % out_plane) // out_width
            x_out = p % out_width
            offset = (
                n.to(index_type) * gs_n
                + z_out.to(index_type) * gs_d
                + y_out.to(index_type) * gs_h
                + x_out.to(index_type) * gs_w
            )
            gx = tl.load(Grid + offset, p < points, 0).to(tl.float32)
            gy = tl.load(Grid + offset + gs_coord, p < points, 0).to(tl.float32)
            gz = tl.load(Grid + offset + gs_coord * 2, p < points, 0).to(tl.float32)
        else:
            raw = tl.load(Grid + row + interleaved, valid, 0).to(tl.float32)
            gx = tl.gather(raw, local * 3, 0)
            gy = tl.gather(raw, local * 3 + 1, 0)
            gz = tl.gather(raw, local * 3 + 2, 0)
        ch = ct * block_c + tl.arange(0, block_c)
        if nearest:
            xs = _nearest_axis(gx, w, align, padding)
            ys = _nearest_axis(gy, h, align, padding)
            zs = _nearest_axis(gz, d, align, padding)
            for k in range(tl.minimum(block, points - start)):
                x = extension.get_element(xs, (k,))
                y = extension.get_element(ys, (k,))
                z = extension.get_element(zs, (k,))
                p_global = n.to(index_type) * points + start + k
                u = tl.load(Upstream + p_global * pitch + ch).to(tl.float32)
                _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x,
                    y,
                    z,
                    ch,
                    u,
                    1.0,
                    True,
                    False,
                    index_type,
                )
        else:
            x0, fx, mx = _linear_axis(gx, w, align, padding)
            y0, fy, my = _linear_axis(gy, h, align, padding)
            z0, fz, mz = _linear_axis(gz, d, align, padding)
            rx = tl.full((block,), 0.0, tl.float32)
            ry = tl.full((block,), 0.0, tl.float32)
            rz = tl.full((block,), 0.0, tl.float32)
            for k in range(tl.minimum(block, points - start)):
                x = extension.get_element(x0, (k,))
                y = extension.get_element(y0, (k,))
                z = extension.get_element(z0, (k,))
                tx = extension.get_element(fx, (k,))
                ty = extension.get_element(fy, (k,))
                tz = extension.get_element(fz, (k,))
                wx, wy, wz = 1 - tx, 1 - ty, 1 - tz
                p_global = n.to(index_type) * points + start + k
                u = tl.load(Upstream + p_global * pitch + ch).to(tl.float32)
                v000 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x,
                    y,
                    z,
                    ch,
                    u,
                    wx * wy * wz,
                    scatter,
                    gather,
                    index_type,
                )
                v100 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x + 1,
                    y,
                    z,
                    ch,
                    u,
                    tx * wy * wz,
                    scatter,
                    gather,
                    index_type,
                )
                v010 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x,
                    y + 1,
                    z,
                    ch,
                    u,
                    wx * ty * wz,
                    scatter,
                    gather,
                    index_type,
                )
                v110 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x + 1,
                    y + 1,
                    z,
                    ch,
                    u,
                    tx * ty * wz,
                    scatter,
                    gather,
                    index_type,
                )
                v001 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x,
                    y,
                    z + 1,
                    ch,
                    u,
                    wx * wy * tz,
                    scatter,
                    gather,
                    index_type,
                )
                v101 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x + 1,
                    y,
                    z + 1,
                    ch,
                    u,
                    tx * wy * tz,
                    scatter,
                    gather,
                    index_type,
                )
                v011 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x,
                    y + 1,
                    z + 1,
                    ch,
                    u,
                    wx * ty * tz,
                    scatter,
                    gather,
                    index_type,
                )
                v111 = _packed_corner(
                    Volume,
                    Accum,
                    pitch,
                    n,
                    d,
                    h,
                    w,
                    x + 1,
                    y + 1,
                    z + 1,
                    ch,
                    u,
                    tx * ty * tz,
                    scatter,
                    gather,
                    index_type,
                )
                if gather:
                    x_lo = _blend(v100 - v000, v110 - v010, ty)
                    x_hi = _blend(v101 - v001, v111 - v011, ty)
                    y_lo = _blend(v010 - v000, v110 - v100, tx)
                    y_hi = _blend(v011 - v001, v111 - v101, tx)
                    z_lo = _blend(v001 - v000, v101 - v100, tx)
                    z_hi = _blend(v011 - v010, v111 - v110, tx)
                    dx = tl.sum(u * _blend(x_lo, x_hi, tz), 0)
                    dy = tl.sum(u * _blend(y_lo, y_hi, tz), 0)
                    dz = tl.sum(u * _blend(z_lo, z_hi, ty), 0)
                    rx = extension.insert_slice(
                        rx, tl.full((1,), 0.0, tl.float32) + dx, (k,), (1,), (1,)
                    )
                    ry = extension.insert_slice(
                        ry, tl.full((1,), 0.0, tl.float32) + dy, (k,), (1,), (1,)
                    )
                    rz = extension.insert_slice(
                        rz, tl.full((1,), 0.0, tl.float32) + dz, (k,), (1,), (1,)
                    )
            if gather:
                index = tl.minimum(interleaved // 3, block - 1)
                axis = interleaved % 3
                out = tl.where(
                    axis == 0,
                    tl.gather(rx * mx, index, 0),
                    tl.where(
                        axis == 1,
                        tl.gather(ry * my, index, 0),
                        tl.gather(rz * mz, index, 0),
                    ),
                )
                if split_channels:
                    partial = (
                        (n.to(index_type) * channel_tiles + ct) * points + start
                    ) * 3
                    tl.store(Out + partial + interleaved, out, valid)
                else:
                    tl.store(Out + row + interleaved, out, valid)


@libentry()
@triton.jit(do_not_specialize=["total", "points", "channel_tiles"])
def _reduce_grid(
    Partial,
    Output,
    total,
    points,
    channel_tiles,
    block: tl.constexpr,
    fp64: tl.constexpr,
    index_type: tl.constexpr,
):
    row = points * 3
    for tile in range(tl.program_id(0), tl.cdiv(total, block), tl.num_programs(0)):
        i = tile.to(index_type) * block + tl.arange(0, block)
        start = (i // row) * channel_tiles * row + i % row
        value = tl.full((block,), 0.0, tl.float32)
        for channel_tile in range(channel_tiles):
            value += tl.load(
                Partial + start + channel_tile.to(index_type) * row, i < total, 0
            )
        _store_value(Output, i, value, i < total, fp64)


def _storage(tensor, fp64):
    return triton.reinterpret(tensor, tl.int32) if fp64 else tensor


def _max_offset(tensor):
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )


def _layout(source, target, dense, pitch, block_c, cores, reverse, fp64, index_type):
    batch, channels, depth, height, width = dense.shape
    volume = depth * height * width
    # The FP64 software conversion keeps both words and their bitfields in UB.
    # Bound its live intermediates separately from plain strided and dense copies.
    strided = not dense.is_contiguous()
    tile_elements = 256 if fp64 else 4096 if strided else 16384
    block_p = min(256, tile_elements // block_c)
    read_block = 0
    if strided and not fp64:
        sd, sh, sw = dense.stride()[-3:]
        # Bound dense reads to one aligned transaction per sample.
        if (
            0 < sw <= 32 // dense.element_size()
            and sh == width * sw
            and sd == height * sh
        ):
            expansion = triton.next_power_of_2(sw)
            # Keep at least a vector of spatial positions in UB while
            # limiting the source tile to 8192 elements (32 KiB for FP32).
            block_c = min(block_c, 128 // expansion)
            block_p = min(256, 8192 // (expansion * block_c))
            read_block = block_p * expansion
    tiles = batch * triton.cdiv(volume, block_p) * (pitch // block_c)
    _transpose_channels[(min(cores * 4, tiles),)](
        _storage(source, fp64 and not reverse),
        _storage(target, fp64 and reverse),
        batch,
        channels,
        volume,
        height,
        width,
        pitch,
        *dense.stride(),
        block_c,
        block_p,
        reverse,
        strided,
        read_block,
        fp64,
        index_type,
    )


def grid_sampler_3d_backward(
    grad_output,
    input,
    grid,
    interpolation_mode,
    padding_mode,
    align_corners,
    output_mask,
):
    """Return fresh NCDHW input and NDHW3 grid gradients for 3D sampling.

    Interpolation is trilinear (0) or nearest (1). Padding is zeros (0),
    border (1) or reflection (2). As in the generic FlagGems API, masked
    outputs are zero tensors. Accumulation uses FP32 even for FP64 storage.
    """
    logger.debug("GEMS_ASCEND GRID_SAMPLER_3D_BACKWARD")
    if interpolation_mode not in (0, 1) or padding_mode not in (0, 1, 2):
        raise ValueError("Invalid interpolation or padding mode for 3D grid sampling")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError(
            "3D grid sampling on Ascend requires a supported floating-point dtype"
        )
    if grad_output.dtype != input.dtype or grid.dtype != input.dtype:
        raise TypeError("grad_output, input and grid must have the same dtype")

    if input.ndim != 5 or grid.ndim != 5 or grid.shape[-1] != 3:
        raise ValueError("Expected NCDHW input and NDHW3 grid")
    n, channels = input.shape[:2]
    grid_batch, out_d, out_h, out_w, _ = grid.shape
    if grid_batch != n or grad_output.shape != (n, channels, out_d, out_h, out_w):
        raise ValueError("The shapes of grad_output, input and grid must match")
    if grid.device != input.device or grad_output.device != input.device:
        raise ValueError("grad_output, input and grid must be on the same device")
    need_input, need_grid = output_mask
    nearest = interpolation_mode == 1
    empty = not input.numel() or not grid.numel()
    output_options = {"device": input.device, "dtype": input.dtype}
    if empty or (not need_input and (nearest or not need_grid)):
        return torch.zeros(input.shape, **output_options), torch.zeros(
            grid.shape, **output_options
        )

    n, channels, depth, height, width = input.shape
    volume = depth * height * width
    points = out_d * out_h * out_w
    gather = need_grid and not nearest
    fp64 = input.dtype == torch.float64
    packed_dtype = torch.float32 if fp64 else input.dtype
    packed_element_size = 4 if fp64 else input.element_size()
    alignment = 32 // packed_element_size
    # Channel tiles are DMA-aligned and bounded by the transpose UB budget.
    block_c = min(128, max(alignment, triton.next_power_of_2(channels)))
    props = get_device_properties(input.device.index)
    # For split channels, avoid padding a full extra half tile when the
    # packed volume and FP32 accumulation no longer fit in L2 together.
    l2 = getattr(props, "L2_cache_size", 0) or 0
    padded = triton.cdiv(channels, block_c) * block_c
    working_set = (
        n
        * volume
        * padded
        * ((packed_element_size if gather else 0) + (4 if need_input else 0))
    )
    if (
        channels > block_c
        and padded - channels >= block_c // 2
        and 0 < l2 < working_set
    ):
        block_c //= 2
    channel_tiles = triton.cdiv(channels, block_c)
    pitch = channel_tiles * block_c
    split_channels = channel_tiles > 1
    finish_grid = gather and (split_channels or fp64)
    index_type = (
        tl.int64
        if max(
            n * max(volume, points) * pitch,
            n * points * 3 * channel_tiles,
            *map(_max_offset, (input, grad_output, grid)),
        )
        >= 2**31
        else tl.int32
    )
    options = {"device": input.device, "dtype": packed_dtype}
    with torch_device_fn.device(input.device):
        # FlagGems exposes either torch_npu properties or the Triton driver dict.
        cores = (
            props["num_vectorcore"]
            if isinstance(props, dict)
            else props.vector_core_num
        )
        if cores <= 0:
            raise RuntimeError("Expected a positive Ascend vector core count")
        # Use smaller spatial tiles when a 16-point tile cannot fill one wave.
        block_p = 4 if n * channel_tiles * triton.cdiv(points, 16) < cores else 16
        tiles = n * channel_tiles * triton.cdiv(points, block_p)
        packed_input = torch.empty((n, volume, pitch), **options) if gather else None
        packed_upstream = torch.empty((n, points, pitch), **options)
        if gather:
            _layout(
                input,
                packed_input,
                input,
                pitch,
                block_c,
                cores,
                False,
                fp64,
                index_type,
            )
        _layout(
            grad_output,
            packed_upstream,
            grad_output,
            pitch,
            block_c,
            cores,
            False,
            fp64,
            index_type,
        )
        grid_input = grid
        if fp64:
            # Keep FP64 word conversion outside the interpolation kernel.
            coordinate_pitch = 32 // packed_element_size
            grid_input = torch.empty((*grid.shape[:-1], coordinate_pitch), **options)
            grid_ncdhw = grid.permute(0, 4, 1, 2, 3)
            _layout(
                grid_ncdhw,
                grid_input,
                grid_ncdhw,
                coordinate_pitch,
                coordinate_pitch,
                cores,
                False,
                True,
                index_type,
            )
        accum = (
            torch.zeros((n, volume, pitch), device=input.device, dtype=torch.float32)
            if need_input
            else packed_upstream
        )
        grad_grid = (
            torch.empty(grid.shape, **output_options)
            if gather
            else torch.zeros(grid.shape, **output_options)
        )
        partial = (
            torch.empty(
                (n, channel_tiles, points, 3), device=input.device, dtype=torch.float32
            )
            if finish_grid
            else grad_grid
        )
        _packed_backward[(min(cores, tiles),)](
            packed_input if gather else packed_upstream,
            packed_upstream,
            grid_input,
            accum,
            partial,
            depth,
            height,
            width,
            points,
            n,
            pitch,
            channel_tiles,
            out_h * out_w,
            out_w,
            *grid_input.stride(),
            block_c,
            split_channels,
            fp64 or not grid.is_contiguous(),
            nearest,
            index_type,
            align_corners,
            padding_mode,
            block_p,
            need_input,
            gather,
            enable_fp_fusion=False,
        )
        if finish_grid:
            _reduce_grid[(min(cores, triton.cdiv(grid.numel(), 128)),)](
                partial,
                _storage(grad_grid, fp64),
                grid.numel(),
                points,
                channel_tiles,
                128,
                fp64,
                index_type,
            )
        if need_input:
            grad_input = torch.empty(input.shape, **output_options)
            _layout(
                accum,
                grad_input,
                grad_input,
                pitch,
                block_c,
                cores,
                True,
                fp64,
                index_type,
            )
        else:
            grad_input = torch.zeros(input.shape, **output_options)
    return grad_input, grad_grid
