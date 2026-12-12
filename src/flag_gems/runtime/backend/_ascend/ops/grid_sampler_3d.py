# Copyright 2026, The FlagOS Contributors.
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

logger = logging.getLogger(__name__)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _fold_grid(g, pad: tl.constexpr):
    if pad == 2:
        # Reflection in normalized grid coordinates is an odd triangle wave.
        magnitude = tl.abs(g)
        phase = magnitude - tl.floor(magnitude * 0.25) * 4.0
        folded = tl.where(
            phase <= 1.0, phase, tl.where(phase <= 3.0, 2.0 - phase, phase - 4.0)
        )
        g = tl.where(g < 0.0, -folded, folded)
    return g


@triton.jit
def _coordinate(g, size, align: tl.constexpr, pad: tl.constexpr):
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    folded = _fold_grid(g, pad)
    raw = tl.fma(folded, scale, center)
    if pad == 0:
        bounded = tl.where((raw >= -1.0) & (raw <= size), raw, -2.0)
        bounded = tl.where(raw != raw, 0.0, bounded)
    else:
        bounded = tl.maximum(
            0.0, tl.minimum(tl.where(raw != raw, size - 1.0, raw), size - 1.0)
        )
    return folded, raw, bounded


@triton.jit
def _nearest_index(g, size, align: tl.constexpr, pad: tl.constexpr):
    folded, _, coord = _coordinate(g, size, align, pad)
    lo = tl.floor(coord)
    midpoint = lo + 0.5
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    # Resolve coordinates rounded to a half integer by the first FP32 FMA.
    residual = tl.fma(folded, scale, center - midpoint)
    difference = tl.where(coord == midpoint, residual, coord - midpoint)
    index = lo.to(tl.int32)
    increment = (difference > 0.0) | ((difference == 0.0) & ((index & 1) != 0))
    return index + increment.to(tl.int32)


@triton.jit
def _linear_axis(
    g, size, align: tl.constexpr, pad: tl.constexpr, precise: tl.constexpr = True
):
    folded, raw, coord = _coordinate(g, size, align, pad)
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    integral = tl.floor(coord)
    if precise:
        # Subtract the integral part in the FMA so the fractional bits are
        # retained even when the absolute coordinate is near the end of a volume.
        residual = tl.fma(folded, scale, center - integral)
        if pad == 0:
            residual = tl.where((raw >= -1.0) & (raw <= size), residual, 0.0)
        else:
            residual = tl.where((raw >= 0.0) & (raw <= size - 1.0), residual, 0.0)
        correction = tl.where(residual < 0.0, -1, tl.where(residual >= 1.0, 1, 0))
        lower = integral.to(tl.int32) + correction
        fraction = residual - correction.to(residual.dtype)
        if pad != 0:
            fraction = tl.where((lower < 0) | (lower >= size - 1), 0.0, fraction)
            lower = tl.maximum(0, tl.minimum(lower, size - 1))
    else:
        lower = integral.to(tl.int32)
        fraction = coord - integral
    upper = lower + 1
    return (
        lower,
        upper,
        fraction,
        (lower >= 0) & (lower < size),
        (upper >= 0) & (upper < size),
        raw != raw,
    )


@triton.jit
def _load_pair(base, x0, x1, m0, m1, frac, acc_dtype: tl.constexpr):
    a = tl.load(base + x0, m0, other=0).to(acc_dtype)
    b = tl.load(base + x1, m1, other=0).to(acc_dtype)
    return a * (1.0 - frac) + b * frac


@triton.jit
def _trilinear(
    base,
    gx,
    gy,
    gz,
    active,
    depth,
    height,
    width,
    stride_d,
    stride_h,
    stride_w,
    offset_dtype: tl.constexpr,
    acc_dtype: tl.constexpr,
    align: tl.constexpr,
    pad: tl.constexpr,
):
    x0, x1, fx, mx0, mx1, nx = _linear_axis(gx, width, align, pad)
    y0, y1, fy, my0, my1, ny = _linear_axis(gy, height, align, pad)
    z0, z1, fz, mz0, mz1, nz = _linear_axis(gz, depth, align, pad)
    x0 = x0.to(offset_dtype) * stride_w
    x1 = x1.to(offset_dtype) * stride_w
    y0 = y0.to(offset_dtype) * stride_h
    y1 = y1.to(offset_dtype) * stride_h
    z0 = z0.to(offset_dtype) * stride_d
    z1 = z1.to(offset_dtype) * stride_d
    v00 = _load_pair(
        base + z0 + y0,
        x0,
        x1,
        active & mz0 & my0 & mx0,
        active & mz0 & my0 & mx1,
        fx,
        acc_dtype,
    )
    v01 = _load_pair(
        base + z0 + y1,
        x0,
        x1,
        active & mz0 & my1 & mx0,
        active & mz0 & my1 & mx1,
        fx,
        acc_dtype,
    )
    v10 = _load_pair(
        base + z1 + y0,
        x0,
        x1,
        active & mz1 & my0 & mx0,
        active & mz1 & my0 & mx1,
        fx,
        acc_dtype,
    )
    v11 = _load_pair(
        base + z1 + y1,
        x0,
        x1,
        active & mz1 & my1 & mx0,
        active & mz1 & my1 & mx1,
        fx,
        acc_dtype,
    )
    v0 = v00 * (1.0 - fy) + v01 * fy
    v1 = v10 * (1.0 - fy) + v11 * fy
    value = v0 * (1.0 - fz) + v1 * fz
    if pad == 0:
        supported = (mx0 | mx1) & (my0 | my1) & (mz0 | mz1)
        value = tl.where(supported & (nx | ny | nz), float("nan"), value)
    return value


@triton.jit(
    do_not_specialize=[
        "planes",
        "channels",
        "depth",
        "height",
        "width",
        "od",
        "oh",
        "ow",
        "stride_n",
        "stride_c",
        "stride_d",
        "stride_h",
        "stride_w",
        "grid_n",
        "grid_d",
        "grid_h",
        "grid_w",
        "grid_xyz",
    ]
)
def _grid_sampler_3d(
    inp,
    grid,
    out,
    planes,
    channels,
    depth,
    height,
    width,
    od,
    oh,
    ow,
    stride_n,
    stride_c,
    stride_d,
    stride_h,
    stride_w,
    grid_n,
    grid_d,
    grid_h,
    grid_w,
    grid_xyz,
    contiguous_grid: tl.constexpr,
    mode: tl.constexpr,
    pad: tl.constexpr,
    align: tl.constexpr,
    wide_offsets: tl.constexpr,
    block: tl.constexpr,
):
    points = od * oh * ow
    plane_tiles = tl.cdiv(points, block)
    offset_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    # Use the device computation type while preserving the tensor storage dtype.
    acc_dtype: tl.constexpr = tl.float32
    for tile in range(tl.program_id(0), planes * plane_tiles, tl.num_programs(0)):
        tile = tile.to(offset_dtype)
        plane = tile // plane_tiles
        point = (tile % plane_tiles) * block + tl.arange(0, block)
        active = point < points
        n = plane // channels
        c = plane % channels
        if contiguous_grid:
            g = (n * points + point) * 3
        else:
            g = (
                n * grid_n
                + (point // (oh * ow)) * grid_d
                + ((point // ow) % oh) * grid_h
                + (point % ow) * grid_w
            )
        gx = tl.load(grid + g, active, other=0).to(acc_dtype)
        gy = tl.load(grid + g + grid_xyz, active, other=0).to(acc_dtype)
        gz = tl.load(grid + g + 2 * grid_xyz, active, other=0).to(acc_dtype)
        base = inp + n * stride_n + c * stride_c
        if mode == 1:
            ix = _nearest_index(gx, width, align, pad)
            iy = _nearest_index(gy, height, align, pad)
            iz = _nearest_index(gz, depth, align, pad)
            valid = (
                (ix >= 0)
                & (ix < width)
                & (iy >= 0)
                & (iy < height)
                & (iz >= 0)
                & (iz < depth)
            )
            offset = (
                ix.to(offset_dtype) * stride_w
                + iy.to(offset_dtype) * stride_h
                + iz.to(offset_dtype) * stride_d
            )
            value = tl.load(base + offset, active & valid, other=0)
        else:
            value = _trilinear(
                base,
                gx,
                gy,
                gz,
                active,
                depth,
                height,
                width,
                stride_d,
                stride_h,
                stride_w,
                offset_dtype,
                acc_dtype,
                align,
                pad,
            )
        tl.store(out + plane * points + point, value, active)


@triton.jit
def _ub_load(source, indices, valid, bf16: tl.constexpr):
    value = tl.gather(source, tl.where(valid, indices, 0), axis=0)
    if bf16:
        # Gather copies bits. Keep BF16 planes in their compact representation
        # on compilers that widen a BF16 gather source to FP32.
        value = value.to(tl.bfloat16, bitcast=True)
    value = value.to(tl.float32)
    return tl.where(valid, value, 0)


@triton.jit
def _ub_pair(source, offsets, valid, x0, x1, mx0, mx1, fx, bf16: tl.constexpr):
    a = _ub_load(source, offsets + x0, valid & mx0, bf16)
    b = _ub_load(source, offsets + x1, valid & mx1, bf16)
    return a * (1.0 - fx) + b * fx


@triton.jit(
    do_not_specialize=[
        "channels",
        "points",
        "width",
        "height",
        "depth",
        "tiles_per_chunk",
        "chunks",
    ]
)
def _staged(
    inp,
    grid,
    out,
    channels,
    points,
    width,
    height,
    depth,
    align: tl.constexpr,
    input_block: tl.constexpr,
    output_block: tl.constexpr,
    precise_x: tl.constexpr,
    precise_y: tl.constexpr,
    precise_z: tl.constexpr,
    tiles_per_chunk,
    chunks,
):
    plane = tl.program_id(0) // chunks
    chunk = tl.program_id(0) % chunks
    n = plane // channels
    volume = depth * height * width
    src_lane = tl.arange(0, input_block)
    bf16: tl.constexpr = inp.dtype.element_ty == tl.bfloat16
    source = tl.load(inp + plane * volume + src_lane, src_lane < volume, other=0)
    if bf16:
        source = source.to(tl.float16, bitcast=True)
    out_lane = tl.arange(0, output_block)
    grid_lane = tl.arange(0, output_block * 4)

    for tile in range(tiles_per_chunk):
        start = (chunk * tiles_per_chunk + tile) * output_block
        point = start + out_lane
        mask = point < points
        grid_values = tl.load(
            grid + (n * points + start) * 3 + grid_lane,
            (grid_lane < output_block * 3) & (grid_lane < (points - start) * 3),
            other=0,
        )
        gx = tl.gather(grid_values, out_lane * 3, axis=0).to(tl.float32)
        gy = tl.gather(grid_values, out_lane * 3 + 1, axis=0).to(tl.float32)
        gz = tl.gather(grid_values, out_lane * 3 + 2, axis=0).to(tl.float32)
        x0, x1, fx, mx0, mx1, nx = _linear_axis(gx, width, align, 0, precise_x)
        y0, y1, fy, my0, my1, ny = _linear_axis(gy, height, align, 0, precise_y)
        z0, z1, fz, mz0, mz1, nz = _linear_axis(gz, depth, align, 0, precise_z)

        m00 = mask & my0 & mz0
        m01 = mask & my1 & mz0
        m10 = mask & my0 & mz1
        m11 = mask & my1 & mz1
        a00 = _ub_pair(
            source, (z0 * height + y0) * width, m00, x0, x1, mx0, mx1, fx, bf16
        )
        a01 = _ub_pair(
            source, (z0 * height + y1) * width, m01, x0, x1, mx0, mx1, fx, bf16
        )
        a10 = _ub_pair(
            source, (z1 * height + y0) * width, m10, x0, x1, mx0, mx1, fx, bf16
        )
        a11 = _ub_pair(
            source, (z1 * height + y1) * width, m11, x0, x1, mx0, mx1, fx, bf16
        )
        a0 = a00 * (1.0 - fy) + a01 * fy
        a1 = a10 * (1.0 - fy) + a11 * fy
        value = a0 * (1.0 - fz) + a1 * fz
        supported = (mx0 | mx1) & (my0 | my1) & (mz0 | mz1)
        value = tl.where(supported & (nx | ny | nz), float("nan"), value)
        tl.store(out + plane * points + point, value, mask)


@triton.jit(do_not_specialize=["spatial", "channels"])
def _transpose_channels(
    inp,
    out,
    spatial,
    channels,
    transpose_back: tl.constexpr,
    space_block: tl.constexpr,
    channel_block: tl.constexpr,
):
    tiles = tl.cdiv(spatial, space_block)
    n = tl.program_id(0) // tiles
    tile = tl.program_id(0) % tiles
    p = tile * space_block + tl.arange(0, space_block)
    c = tl.arange(0, channel_block)
    if transpose_back:
        valid = (p[:, None] < spatial) & (c[None, :] < channels)
        data = tl.load(
            inp + (n * spatial + p[:, None]) * channels + c[None, :], valid, other=0
        )
        tl.store(
            out + (n * channels + c[:, None]) * spatial + p[None, :],
            tl.trans(data),
            tl.trans(valid),
        )
    else:
        valid = (c[:, None] < channels) & (p[None, :] < spatial)
        data = tl.load(
            inp + (n * channels + c[:, None]) * spatial + p[None, :], valid, other=0
        )
        tl.store(
            out + (n * spatial + p[:, None]) * channels + c[None, :],
            tl.trans(data),
            tl.trans(valid),
        )


@triton.jit(do_not_specialize=["points", "batch", "w", "h", "d"])
def _grid_descriptors(
    grid,
    indices,
    weights,
    points,
    batch,
    w,
    h,
    d,
    align: tl.constexpr,
    block: tl.constexpr,
):
    tiles = tl.cdiv(points, block)
    total = batch * points
    n = tl.program_id(0) // tiles
    tile = tl.program_id(0) % tiles
    p = tile * block + tl.arange(0, block)
    start = tile * block * 3
    lane = tl.arange(0, block * 4)
    values = tl.load(
        grid + n * points * 3 + start + lane,
        (lane < 3 * block) & (start + lane < 3 * points),
        other=0,
    )
    xyz = tl.arange(0, block) * 3
    gx = tl.gather(values, xyz, 0).to(tl.float32)
    gy = tl.gather(values, xyz + 1, 0).to(tl.float32)
    gz = tl.gather(values, xyz + 2, 0).to(tl.float32)
    x0, _, fx, mx0, mx1, nx = _linear_axis(gx, w, align, 0)
    y0, _, fy, my0, my1, ny = _linear_axis(gy, h, align, 0)
    z0, _, fz, mz0, mz1, nz = _linear_axis(gz, d, align, 0)
    # Two validity bits per axis. Zero discards the whole point and bit six
    # marks a NaN coordinate whose other axes admit at least one neighbor.
    flags = (
        mx0.to(tl.int32)
        | (mx1.to(tl.int32) << 1)
        | (my0.to(tl.int32) << 2)
        | (my1.to(tl.int32) << 3)
        | (mz0.to(tl.int32) << 4)
        | (mz1.to(tl.int32) << 5)
    )
    supported = (mx0 | mx1) & (my0 | my1) & (mz0 | mz1)
    flags = tl.where(supported, tl.where(nx | ny | nz, 64, flags), 0)
    index = n * points + p
    tl.store(indices + index, flags, p < points)
    tl.store(indices + total + index, (z0 * h + y0) * w + x0, p < points)
    tl.store(weights + index, fx, p < points)
    tl.store(weights + total + index, fy, p < points)
    tl.store(weights + 2 * total + index, fz, p < points)


@triton.jit
def _channels_value(base, flags, fx, fy, fz, dx, dy, dz):
    a00 = _load_pair(
        base, 0, dx, (flags & 21) == 21, (flags & 22) == 22, fx, tl.float32
    )
    a01 = _load_pair(
        base + dy, 0, dx, (flags & 25) == 25, (flags & 26) == 26, fx, tl.float32
    )
    a10 = _load_pair(
        base + dz, 0, dx, (flags & 37) == 37, (flags & 38) == 38, fx, tl.float32
    )
    a11 = _load_pair(
        base + dz + dy, 0, dx, (flags & 41) == 41, (flags & 42) == 42, fx, tl.float32
    )
    a0 = a00 * (1.0 - fy) + a01 * fy
    a1 = a10 * (1.0 - fy) + a11 * fy
    return a0 * (1.0 - fz) + a1 * fz


@triton.jit(do_not_specialize=["points", "batch", "w", "h", "d"])
def _sample_packed_channels(
    inp,
    indices,
    weights,
    out,
    points,
    batch,
    channels: tl.constexpr,
    w,
    h,
    d,
    block: tl.constexpr,
):
    tiles = tl.cdiv(points, block)
    total = batch * points
    n = tl.program_id(0) // tiles
    first = tl.program_id(0) % tiles * block
    c = tl.arange(0, channels)
    base = inp + n * d * h * w * channels + c
    for point in range(first, tl.minimum(first + block, points)):
        p = n * points + point
        flags = tl.load(indices + p)
        if flags:
            value = tl.full((channels,), float("nan"), tl.float32)
            if flags != 64:
                offset = tl.load(indices + total + p)
                fx = tl.load(weights + p)
                fy = tl.load(weights + total + p)
                fz = tl.load(weights + 2 * total + p)
                value = _channels_value(
                    base + offset * channels,
                    flags,
                    fx,
                    fy,
                    fz,
                    channels,
                    w * channels,
                    w * h * channels,
                )
            tl.store(out + p * channels + c, value)


def _launch_packed(inp, grid, out, points, align):
    n, c, d, h, w = inp.shape
    volume = d * h * w
    packed = torch.empty((n, volume, c), dtype=inp.dtype, device=inp.device)
    sampled = torch.zeros((n, points, c), dtype=inp.dtype, device=inp.device)
    indices = torch.empty((2, n, points), dtype=torch.int32, device=inp.device)
    weights = torch.empty((3, n, points), dtype=torch.float32, device=inp.device)
    transpose_block = 256 if inp.element_size() == 4 else 512
    grid_block = 128
    sample_block = 64
    with torch_device_fn.device(inp.device):
        _transpose_channels[(n * triton.cdiv(volume, transpose_block),)](
            inp,
            packed,
            volume,
            c,
            False,
            transpose_block,
            c,
        )
        _grid_descriptors[(n * triton.cdiv(points, grid_block),)](
            grid,
            indices,
            weights,
            points,
            n,
            w,
            h,
            d,
            align,
            grid_block,
            enable_fp_fusion=False,
        )
        _sample_packed_channels[(n * triton.cdiv(points, sample_block),)](
            packed,
            indices,
            weights,
            sampled,
            points,
            n,
            c,
            w,
            h,
            d,
            sample_block,
            enable_fp_fusion=False,
        )
        _transpose_channels[(n * triton.cdiv(points, transpose_block),)](
            sampled,
            out,
            points,
            c,
            True,
            transpose_block,
            c,
        )


def grid_sampler_3d(
    input, grid, interpolation_mode=0, padding_mode=0, align_corners=False
):
    """Sample a 3-D input volume with trilinear or nearest interpolation."""
    logger.debug("GEMS_ASCEND GRID_SAMPLER_3D")
    if input.ndim != 5 or grid.ndim != 5 or grid.shape[-1] != 3:
        raise ValueError(
            "grid_sampler_3d expects 5-D input and grid with grid.shape[-1] == 3"
        )
    if input.shape[0] != grid.shape[0]:
        raise ValueError("grid_sampler_3d expects matching batch sizes")
    if input.device != grid.device or input.dtype != grid.dtype:
        raise ValueError("grid_sampler_3d expects matching devices and dtypes")
    if interpolation_mode not in (0, 1) or padding_mode not in (0, 1, 2):
        raise ValueError(
            "grid_sampler_3d received an invalid interpolation or padding mode"
        )
    if input.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "Ascend grid_sampler_3d expects float16, bfloat16, or float32 input and grid"
        )

    n, channels, *in_shape = input.shape
    if min(in_shape) == 0:
        raise ValueError("grid_sampler_3d expects nonempty input spatial dimensions")
    out_shape = tuple(grid.shape[1:4])
    out = torch.empty((n, channels, *out_shape), dtype=input.dtype, device=input.device)
    count = out.numel()
    if not count:
        return out

    d, h, w = in_shape
    points = math.prod(out_shape)
    volume = d * h * w
    dense_trilinear = (
        interpolation_mode == padding_mode == 0
        and input.is_contiguous()
        and grid.is_contiguous()
        and max(input.numel(), grid.numel(), count) < 2**31
    )
    if dense_trilinear and volume <= 32768:
        # Dense source transfers plus vector gather avoid scalar GM reads.
        block = 32 if points <= 64 else 128 if points <= 1024 else 256
        # Use longer, full output tiles when reusing a resident source plane.
        # FP32 needs smaller tiles because the source occupies twice the UB.
        if volume > 4096 and max(in_shape) <= 32 and points % 1024 == 0:
            block = 512 if input.element_size() == 4 else 1024
        tiles = triton.cdiv(points, block)
        chunks = tiles if volume <= 4096 else 1
        if n * channels * chunks <= 65535:
            with torch_device_fn.device(input.device):
                _staged[(n * channels * chunks,)](
                    input,
                    grid,
                    out,
                    channels,
                    points,
                    w,
                    h,
                    d,
                    align_corners,
                    triton.next_power_of_2(volume),
                    block,
                    w > 32,
                    h > 32,
                    d > 32,
                    triton.cdiv(tiles, chunks),
                    chunks,
                    enable_fp_fusion=False,
                )
            return out

    if (
        dense_trilinear
        and volume > 32768
        and channels in (8, 16, 32)
        and points >= 512
        and points % 128 == 0
        and volume % 256 == 0
        and n * triton.cdiv(max(volume, points), 64) <= 65535
    ):
        _launch_packed(input, grid, out, points, align_corners)
        return out

    block = 256
    max_index = max(
        count + block,
        max(in_shape),
        *(
            sum((extent - 1) * stride for extent, stride in zip(t.shape, t.stride()))
            for t in (input, grid)
        ),
    )
    with torch_device_fn.device(input.device):
        tile_count = n * channels * triton.cdiv(points, block)
        _grid_sampler_3d[(min(tile_count, 4096),)](
            input,
            grid,
            out,
            n * channels,
            channels,
            *in_shape,
            *out_shape,
            *input.stride(),
            *grid.stride(),
            grid.is_contiguous(),
            interpolation_mode,
            padding_mode,
            align_corners,
            max_index >= 2**31,
            block,
            enable_fp_fusion=False,
        )
    return out
