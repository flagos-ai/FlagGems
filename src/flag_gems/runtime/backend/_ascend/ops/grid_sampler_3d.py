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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_FILL_BLOCK = 4096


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
def _linear_axis(g, size, align: tl.constexpr, pad: tl.constexpr):
    folded, raw, coord = _coordinate(g, size, align, pad)
    center = (size - 1) * 0.5
    scale = center if align else size * 0.5
    integral = tl.floor(coord)
    # Subtract the integral part in the FMA to retain fractional bits.
    residual = tl.fma(folded, scale, center - integral)
    if pad == 0:
        residual = tl.where((raw >= -1.0) & (raw <= size), residual, 0.0)
    else:
        residual = tl.where((raw >= 0.0) & (raw <= size - 1.0), residual, 0.0)
    correction = tl.where(residual < 0.0, -1, tl.where(residual >= 1.0, 1, 0))
    lower = integral.to(tl.int32) + correction
    fraction = residual - correction.to(tl.float32)
    if pad != 0:
        fraction = tl.where((lower < 0) | (lower >= size - 1), 0.0, fraction)
        lower = tl.maximum(0, tl.minimum(lower, size - 1))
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
def _tap(source, offset, valid, staged: tl.constexpr, bf16: tl.constexpr):
    if staged:
        value = tl.gather(source, tl.where(valid, offset, 0), axis=0)
        if bf16:
            # The FP16 gather preserves BF16 bits without widening the UB tile.
            value = value.to(tl.bfloat16, bitcast=True)
        value = tl.where(valid, value.to(tl.float32), 0.0)
    else:
        value = tl.load(source + offset, valid, other=0).to(tl.float32)
    return value


@triton.jit
def _pair(
    source, offset, x0, x1, m0, m1, frac, staged: tl.constexpr, bf16: tl.constexpr
):
    a = _tap(source, offset + x0, m0, staged, bf16)
    b = _tap(source, offset + x1, m1, staged, bf16)
    return a * (1.0 - frac) + b * frac


@triton.jit
def _interpolate(
    source,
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
    align: tl.constexpr,
    pad: tl.constexpr,
    staged: tl.constexpr,
    bf16: tl.constexpr,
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
    v00 = _pair(
        source,
        z0 + y0,
        x0,
        x1,
        active & mz0 & my0 & mx0,
        active & mz0 & my0 & mx1,
        fx,
        staged,
        bf16,
    )
    v01 = _pair(
        source,
        z0 + y1,
        x0,
        x1,
        active & mz0 & my1 & mx0,
        active & mz0 & my1 & mx1,
        fx,
        staged,
        bf16,
    )
    v10 = _pair(
        source,
        z1 + y0,
        x0,
        x1,
        active & mz1 & my0 & mx0,
        active & mz1 & my0 & mx1,
        fx,
        staged,
        bf16,
    )
    v11 = _pair(
        source,
        z1 + y1,
        x0,
        x1,
        active & mz1 & my1 & mx0,
        active & mz1 & my1 & mx1,
        fx,
        staged,
        bf16,
    )
    v0 = v00 * (1.0 - fy) + v01 * fy
    v1 = v10 * (1.0 - fy) + v11 * fy
    value = v0 * (1.0 - fz) + v1 * fz
    if pad == 0:
        supported = (mx0 | mx1) & (my0 | my1) & (mz0 | mz1)
        value = tl.where(supported & (nx | ny | nz), float("nan"), value)
    return value


@triton.jit
def _grid_xyz(grid, first, remaining, step, block: tl.constexpr):
    # Load one bounded span, then deinterleave XYZ in UB. The last
    # logical coordinate may also be the end of the underlying storage.
    lane = tl.arange(0, block)
    k = tl.arange(0, block * 8)
    count = tl.minimum(block, remaining) * 3
    coords = tl.load(grid + first * 3 * step + k, k < (count - 1) * step + 1, other=0)
    if grid.dtype.element_ty == tl.bfloat16:
        coords = coords.to(tl.float16, bitcast=True)
    gx = tl.gather(coords, lane * 3 * step, axis=0)
    gy = tl.gather(coords, (lane * 3 + 1) * step, axis=0)
    gz = tl.gather(coords, (lane * 3 + 2) * step, axis=0)
    if grid.dtype.element_ty == tl.bfloat16:
        gx = gx.to(tl.bfloat16, bitcast=True)
        gy = gy.to(tl.bfloat16, bitcast=True)
        gz = gz.to(tl.bfloat16, bitcast=True)
    return gx.to(tl.float32), gy.to(tl.float32), gz.to(tl.float32)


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
        "tiles_per_chunk",
    ],
)
def _sample_planes(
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
    tiles_per_chunk,
    compact_grid: tl.constexpr,
    contiguous_grid: tl.constexpr,
    mode: tl.constexpr,
    pad: tl.constexpr,
    align: tl.constexpr,
    wide_offsets: tl.constexpr,
    source_block: tl.constexpr,
    block: tl.constexpr,
):
    offset_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    staged: tl.constexpr = source_block > 0
    bf16: tl.constexpr = inp.dtype.element_ty == tl.bfloat16
    points = od.to(offset_dtype) * oh * ow
    tiles = tl.cdiv(points, block)
    chunks = tl.cdiv(tiles, tiles_per_chunk)
    lane = tl.arange(0, block)
    for task in range(
        tl.program_id(0).to(offset_dtype),
        planes.to(offset_dtype) * chunks,
        tl.num_programs(0),
    ):
        plane = task // chunks
        n = plane // channels
        c = plane % channels
        source = inp + n * stride_n + c * stride_c
        if staged:
            src_lane = tl.arange(0, source_block)
            span = (
                (depth - 1) * stride_d
                + (height - 1) * stride_h
                + (width - 1) * stride_w
                + 1
            )
            source = tl.load(source + src_lane, src_lane < span, other=0)
            if bf16:
                source = source.to(tl.float16, bitcast=True)
        first = (task % chunks) * tiles_per_chunk
        for tile in range(first, tl.minimum(first + tiles_per_chunk, tiles)):
            start = tile * block
            point = start + lane
            active = point < points
            if staged and contiguous_grid:
                grid_lane = tl.arange(0, block * 4)
                values = tl.load(
                    grid + (n * points + start) * 3 + grid_lane,
                    (grid_lane < block * 3) & (start * 3 + grid_lane < 3 * points),
                    other=0,
                )
                gx = tl.gather(values, lane * 3, axis=0).to(tl.float32)
                gy = tl.gather(values, lane * 3 + 1, axis=0).to(tl.float32)
                gz = tl.gather(values, lane * 3 + 2, axis=0).to(tl.float32)
            elif staged and compact_grid:
                gx, gy, gz = _grid_xyz(
                    grid, n * points + start, points - start, grid_xyz, block
                )
            else:
                if contiguous_grid:
                    g = (n * points + point) * 3
                else:
                    g = (
                        n * grid_n
                        + (point // (oh.to(offset_dtype) * ow)) * grid_d
                        + ((point // ow) % oh) * grid_h
                        + (point % ow) * grid_w
                    )
                gx = tl.load(grid + g, active, other=0).to(tl.float32)
                gy = tl.load(grid + g + grid_xyz, active, other=0).to(tl.float32)
                gz = tl.load(grid + g + 2 * grid_xyz, active, other=0).to(tl.float32)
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
                value = tl.load(source + offset, active & valid, other=0)
            else:
                value = _interpolate(
                    source,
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
                    align,
                    pad,
                    staged,
                    bf16,
                )
            tl.store(out + plane * points + point, value, active)


@triton.jit
def _prepare_grid(
    grid,
    grid_step,
    indices,
    weights,
    total,
    points,
    w,
    h,
    d,
    align: tl.constexpr,
    point_block: tl.constexpr,
):
    # Compute each coordinate once for all channel tiles. Keep batch
    # division scalar even when the flattened offset exceeds 2**24.
    tiles = tl.cdiv(points, point_block)
    for tile in range(tl.program_id(0), total // points * tiles, tl.num_programs(0)):
        batch = tile // tiles
        start = (tile % tiles) * point_block
        first = batch * points + start
        gx, gy, gz = _grid_xyz(grid, first, points - start, grid_step, point_block)
        x0, _, fx, mx0, mx1, nx = _linear_axis(gx, w, align, 0)
        y0, _, fy, my0, my1, ny = _linear_axis(gy, h, align, 0)
        z0, _, fz, mz0, mz1, nz = _linear_axis(gz, d, align, 0)
        # A validity bit per side of each axis. Reserve bit six for NaN.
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
        offsets = ((batch * d + z0) * h + y0) * w + x0
        lane = tl.arange(0, point_block)
        i = first + lane
        tl.store(indices + i, flags, lane < points - start)
        tl.store(indices + total + i, offsets, lane < points - start)
        tl.store(weights + i, fx, lane < points - start)
        tl.store(weights + total + i, fy, lane < points - start)
        tl.store(weights + 2 * total + i, fz, lane < points - start)


@triton.jit(
    do_not_specialize=[
        "total_tiles",
        "spatial",
        "channels",
        "sample_elements",
        "input_step",
        "grid_step",
        "points",
        "total",
        "w",
        "h",
        "d",
    ]
)
def _transpose_channels(
    inp,
    out,
    sampled,
    grid,
    indices,
    weights,
    input_step,
    grid_step,
    total,
    points,
    w,
    h,
    d,
    align: tl.constexpr,
    total_tiles,
    spatial,
    channels,
    sample_elements,
    transpose_back: tl.constexpr,
    has_gaps: tl.constexpr,
    fill_block: tl.constexpr,
    space_block: tl.constexpr,
    channel_block: tl.constexpr,
):
    space_tiles = tl.cdiv(spatial, space_block)
    channel_tiles = tl.cdiv(channels, channel_block)
    packed_channels = channel_tiles * channel_block
    # Index the plane by tile, never by dividing a large flattened lane
    # offset. Construct the store mask in destination order for partial tiles.
    for tile in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        n = tile // (space_tiles * channel_tiles)
        p = (tile % space_tiles) * space_block + tl.arange(0, space_block)
        c = (tile // space_tiles % channel_tiles) * channel_block + tl.arange(
            0, channel_block
        )
        if transpose_back:
            valid = (p[:, None] < spatial) & (c[None, :] < channels)
            data = tl.load(
                inp + (n * spatial + p[:, None]) * packed_channels + c[None, :],
                valid,
                other=0,
            )
            tl.store(
                out + (n * channels + c[:, None]) * spatial + p[None, :],
                tl.trans(data),
                (c[:, None] < channels) & (p[None, :] < spatial),
            )
        else:
            if has_gaps:
                start = (tile % space_tiles) * space_block
                k = tl.arange(0, space_block * 2)
                count = tl.minimum(space_block, spatial - start)
                base = ((n * channels + c) * spatial + start) * input_step
                buf = tl.load(
                    inp + base[:, None] + k[None, :],
                    (c[:, None] < channels)
                    & (k[None, :] < (count - 1) * input_step + 1),
                    other=0,
                )
                if inp.dtype.element_ty == tl.bfloat16:
                    buf = buf.to(tl.float16, bitcast=True)
                idx = (
                    tl.arange(0, channel_block)[:, None] * (space_block * 2)
                    + tl.arange(0, space_block)[None, :] * input_step
                )
                data = tl.reshape(
                    tl.gather(
                        tl.reshape(buf, (channel_block * space_block * 2,)),
                        tl.reshape(idx, (channel_block * space_block,)),
                        axis=0,
                    ),
                    (channel_block, space_block),
                )
                if inp.dtype.element_ty == tl.bfloat16:
                    data = data.to(tl.bfloat16, bitcast=True)
            else:
                valid = (c[:, None] < channels) & (p[None, :] < spatial)
                data = tl.load(
                    inp + (n * channels + c[:, None]) * spatial + p[None, :],
                    valid,
                    other=0,
                )
            tl.store(
                out + (n * spatial + p[:, None]) * packed_channels + c[None, :],
                tl.trans(data),
                p[:, None] < spatial,
            )

    if not transpose_back:
        # Clear sampled storage in contiguous bursts independent of transpose geometry.
        lane = tl.arange(0, fill_block)
        for tile in range(
            tl.program_id(0), tl.cdiv(sample_elements, fill_block), tl.num_programs(0)
        ):
            i = tile * fill_block + lane
            tl.store(sampled + i, 0, i < sample_elements)

        _prepare_grid(
            grid, grid_step, indices, weights, total, points, w, h, d, align, 256
        )


@triton.jit
def _packed_value(base, flags, fx, fy, fz, stride_x, stride_y, stride_z):
    v00 = _pair(
        base, 0, 0, stride_x, (flags & 21) == 21, (flags & 22) == 22, fx, False, False
    )
    v01 = _pair(
        base,
        stride_y,
        0,
        stride_x,
        (flags & 25) == 25,
        (flags & 26) == 26,
        fx,
        False,
        False,
    )
    v10 = _pair(
        base,
        stride_z,
        0,
        stride_x,
        (flags & 37) == 37,
        (flags & 38) == 38,
        fx,
        False,
        False,
    )
    v11 = _pair(
        base,
        stride_z + stride_y,
        0,
        stride_x,
        (flags & 41) == 41,
        (flags & 42) == 42,
        fx,
        False,
        False,
    )
    v0 = v00 * (1.0 - fy) + v01 * fy
    v1 = v10 * (1.0 - fy) + v11 * fy
    return v0 * (1.0 - fz) + v1 * fz


@triton.jit(do_not_specialize=["total", "packed_channels", "w", "h"])
def _sample_packed_channels(
    inp,
    indices,
    weights,
    out,
    total,
    packed_channels,
    w,
    h,
    channel_block: tl.constexpr,
):
    stride_y = w * packed_channels
    stride_z = h * stride_y
    c = tl.arange(0, channel_block)
    # Consecutive points share descriptor cache lines. Assign the channel
    # tile once per group, keeping the inner loop free of channel induction.
    chunk = tl.minimum(64, tl.cdiv(total, tl.num_programs(0)))
    tiles = tl.cdiv(total, chunk)
    for tile in range(
        tl.program_id(0), tiles * (packed_channels // channel_block), tl.num_programs(0)
    ):
        start = (tile // tiles) * channel_block
        first = tile % tiles * chunk
        for point in range(first, tl.minimum(first + chunk, total)):
            flag = tl.load(indices + point)
            if flag != 0:
                offset = tl.load(indices + total + point)
                fx = tl.load(weights + point)
                fy = tl.load(weights + total + point)
                fz = tl.load(weights + 2 * total + point)
                value = tl.full((channel_block,), float("nan"), tl.float32)
                # Interior points need no per-tap masks.
                if flag == 0b111111:
                    value = _packed_value(
                        inp + offset * packed_channels + start + c,
                        0b111111,
                        fx,
                        fy,
                        fz,
                        packed_channels,
                        stride_y,
                        stride_z,
                    )
                elif flag != 64:
                    value = _packed_value(
                        inp + offset * packed_channels + start + c,
                        flag,
                        fx,
                        fy,
                        fz,
                        packed_channels,
                        stride_y,
                        stride_z,
                    )
                tl.store(out + point * packed_channels + start + c, value)


@lru_cache(maxsize=None)
def _vector_cores(device_index):
    # One persistent program per vector core. Older torch-npu releases
    # expose the count through the Triton driver only.
    props = torch_device_fn.get_device_properties(device_index)
    cores = getattr(props, "vector_core_num", None)
    if not cores:
        cores = triton.runtime.driver.active.utils.get_device_properties(device_index)[
            "num_vectorcore"
        ]
    if int(cores) <= 0:
        raise RuntimeError("grid_sampler_3d requires a positive vector core count")
    return int(cores)


def _launch_packed(inp, grid, out, points, volume, align, cores, channel_block):
    n, channels, d, h, w = inp.shape
    channel_tiles = triton.cdiv(channels, channel_block)
    packed_channels = channel_tiles * channel_block
    packed = torch.empty(
        (n, volume, packed_channels), dtype=inp.dtype, device=inp.device
    )
    sampled = torch.empty(
        (n, points, packed_channels), dtype=inp.dtype, device=inp.device
    )
    # Bound one DMA row to 1 KiB and the full tile with gaps to 32 KiB.
    transpose_block = min(
        1024 // inp.element_size(), 32768 // (channel_block * inp.element_size())
    )
    total = n * points
    # Two integer and three FP32 planes hold support, base offset and
    # fractions. The input transpose prepares them before sampling.
    indices = torch.empty((2, total), dtype=torch.int32, device=inp.device)
    weights = torch.empty((3, total), dtype=torch.float32, device=inp.device)

    has_gaps = not inp.is_contiguous()
    if has_gaps:
        transpose_block //= 2
    input_tiles = n * channel_tiles * triton.cdiv(volume, transpose_block)
    output_tiles = n * channel_tiles * triton.cdiv(points, transpose_block)
    sample_elements = n * points * packed_channels
    prepare_tiles = max(input_tiles, triton.cdiv(sample_elements, _FILL_BLOCK))
    _transpose_channels[(min(prepare_tiles, cores),)](
        inp,
        packed,
        sampled,
        grid,
        indices,
        weights,
        inp.stride(-1),
        grid.stride(-1),
        total,
        points,
        w,
        h,
        d,
        align,
        input_tiles,
        volume,
        channels,
        sample_elements,
        False,
        has_gaps,
        _FILL_BLOCK,
        transpose_block,
        channel_block,
        enable_fp_fusion=False,
    )
    _sample_packed_channels[(min(total, cores),)](
        packed,
        indices,
        weights,
        sampled,
        total,
        packed_channels,
        w,
        h,
        channel_block,
        enable_fp_fusion=False,
    )
    _transpose_channels[(min(output_tiles, cores),)](
        sampled,
        out,
        sampled,
        grid,
        indices,
        weights,
        inp.stride(-1),
        grid.stride(-1),
        total,
        points,
        w,
        h,
        d,
        align,
        output_tiles,
        points,
        channels,
        0,
        True,
        False,
        _FILL_BLOCK,
        transpose_block,
        channel_block,
        enable_fp_fusion=False,
    )


def _compact(t):
    # One logical tile plus at most one tile of gaps in the same UB buffer.
    step = t.stride(-1)
    if step <= 0 or step > 2:
        return False
    for size, stride in zip(reversed(t.shape), reversed(t.stride())):
        if size > 1 and stride != step:
            return False
        step *= size
    return True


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

    points = math.prod(out_shape)
    volume = math.prod(in_shape)
    element_bytes = input.element_size()
    max_index = max(
        count + 1024,
        *(
            sum((extent - 1) * stride for extent, stride in zip(t.shape, t.stride()))
            for t in (input, grid)
        ),
    )
    wide_offsets = max_index >= 2**31
    contiguous_grid = grid.is_contiguous()
    trilinear = interpolation_mode == padding_mode == 0 and not wide_offsets
    # Gather from the enclosing address span, including gaps in strided
    # planes. Leave UB space for the coordinate and interpolation vectors.
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(in_shape, input.stride()[2:])
    )
    compact_grid = _compact(grid)
    source_block = triton.next_power_of_2(span) if trilinear else 0
    if source_block * element_bytes > 128 * 1024:
        source_block = 0

    with torch_device_fn.device(input.device):
        cores = _vector_cores(input.device.index)
        # One DMA transaction to one FP32 vector per channel group.
        channel_block = min(
            64, max(32 // element_bytes, triton.next_power_of_2(channels))
        )
        packed_channels = triton.cdiv(channels, channel_block) * channel_block
        # Bound the copy by the worst-case traffic of eight scattered tap reads.
        if (
            trilinear
            and _compact(input)
            and compact_grid
            and not source_block
            and volume * element_bytes <= points * 8 * 32
            and n * max(volume, points) * packed_channels + _FILL_BLOCK < 2**31
        ):
            _launch_packed(
                input,
                grid,
                out,
                points,
                volume,
                align_corners,
                cores,
                channel_block,
            )
            return out

        block = 256
        if source_block:
            block = min(512, max(32, triton.next_power_of_2(points)))
        tiles = triton.cdiv(points, block)
        # Keep a resident source plane across tiles once planes fill a wave.
        tiles_per_chunk = (
            triton.cdiv(tiles, triton.cdiv(cores, n * channels)) if source_block else 1
        )
        tile_count = n * channels * triton.cdiv(tiles, tiles_per_chunk)
        _sample_planes[(min(tile_count, cores),)](
            input,
            grid,
            out,
            n * channels,
            channels,
            *in_shape,
            *out_shape,
            *input.stride(),
            *grid.stride(),
            tiles_per_chunk,
            compact_grid,
            contiguous_grid,
            interpolation_mode,
            padding_mode,
            align_corners,
            wide_offsets,
            source_block,
            block,
            enable_fp_fusion=False,
        )
    return out
