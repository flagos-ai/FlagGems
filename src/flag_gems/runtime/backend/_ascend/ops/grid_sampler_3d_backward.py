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
from flag_gems.utils import libentry

from ._grid_sampler_3d_backward_cast import _from_fp64, _to_fp64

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
def _corner(
    input_base,
    grad_base,
    upstream,
    z,
    y,
    x,
    weight,
    mask,
    volume,
    strides,
    index_type: tl.constexpr,
    scatter: tl.constexpr,
    sample: tl.constexpr,
):
    d = volume[0]
    h = volume[1]
    w = volume[2]
    valid = (z >= 0) & (z < d) & (y >= 0) & (y < h) & (x >= 0) & (x < w)
    z = tl.where(valid, z, 0).to(index_type)[None, :]
    y = tl.where(valid, y, 0).to(index_type)[None, :]
    x = tl.where(valid, x, 0).to(index_type)[None, :]
    active = mask & valid[None, :]
    if scatter:
        offset = (z * h + y) * w + x
        tl.atomic_add(
            grad_base + offset, upstream * weight[None, :], active, sem="relaxed"
        )
    if sample:
        sd = strides[2]
        sh = strides[3]
        sw = strides[4]
        value = tl.load(input_base + z * sd + y * sh + x * sw, active, 0).to(tl.float32)
    else:
        value = upstream
    return value


@triton.jit
def _blend(lo, hi, fraction):
    return lo * (1.0 - fraction) + hi * fraction


@libentry()
@triton.jit(
    do_not_specialize=[
        "batch",
        "channels",
        "input_depth",
        "input_height",
        "input_width",
        "output_depth",
        "output_height",
        "output_width",
        "input_n",
        "input_c",
        "input_d",
        "input_h",
        "input_w",
        "grid_n",
        "grid_d",
        "grid_h",
        "grid_w",
        "grid_xyz",
        "grad_n",
        "grad_c",
        "grad_d",
        "grad_h",
        "grad_w",
        "channel_tiles",
        "spatial_tiles",
    ]
)
def _backward(
    GradOutput,
    Input,
    Grid,
    GradInput,
    GradGrid,
    batch,
    channels,
    input_depth,
    input_height,
    input_width,
    output_depth,
    output_height,
    output_width,
    input_n,
    input_c,
    input_d,
    input_h,
    input_w,
    grid_n,
    grid_d,
    grid_h,
    grid_w,
    grid_xyz,
    grad_n,
    grad_c,
    grad_d,
    grad_h,
    grad_w,
    channel_tiles,
    spatial_tiles,
    block_c: tl.constexpr,
    block_s: tl.constexpr,
    nearest: tl.constexpr,
    padding: tl.constexpr,
    align: tl.constexpr,
    scatter: tl.constexpr,
    grid_gradient: tl.constexpr,
    index_type: tl.constexpr,
):
    volume = (input_depth, input_height, input_width)
    output = (output_depth, output_height, output_width)
    is_ = (input_n, input_c, input_d, input_h, input_w)
    gs = (grid_n, grid_d, grid_h, grid_w, grid_xyz)
    os = (grad_n, grad_c, grad_d, grad_h, grad_w)
    id_ = volume[0]
    ih = volume[1]
    iw = volume[2]
    od = output[0]
    oh = output[1]
    ow = output[2]
    points = od * oh * ow
    for tile in range(
        tl.program_id(0), batch * channel_tiles * spatial_tiles, tl.num_programs(0)
    ):
        tile = tile.to(index_type)
        n = tile // (spatial_tiles.to(index_type) * channel_tiles)
        ct = (tile // spatial_tiles) % channel_tiles
        s = ((tile % spatial_tiles) * block_s + tl.arange(0, block_s)).to(index_type)
        c = (ct * block_c + tl.arange(0, block_c)).to(index_type)
        z_out = s // (oh * ow)
        y_out = s // ow % oh
        x_out = s % ow
        point_mask = s < points
        mask = (c[:, None] < channels) & point_mask[None, :]

        grid_offset = n * gs[0] + z_out * gs[1] + y_out * gs[2] + x_out * gs[3]
        gx = tl.load(Grid + grid_offset, point_mask, 0).to(tl.float32)
        gy = tl.load(Grid + grid_offset + gs[4], point_mask, 0).to(tl.float32)
        gz = tl.load(Grid + grid_offset + 2 * gs[4], point_mask, 0).to(tl.float32)
        go_spatial = z_out * os[2] + y_out * os[3] + x_out * os[4]
        go_base = n * os[0] + c * os[1]
        upstream = tl.load(
            GradOutput + go_base[:, None] + go_spatial[None, :], mask, 0
        ).to(tl.float32)
        grad_base = GradInput + ((n * channels + c) * id_ * ih * iw)[:, None]

        if nearest:
            x = _nearest_axis(gx, iw, align, padding)
            y = _nearest_axis(gy, ih, align, padding)
            z = _nearest_axis(gz, id_, align, padding)
            _corner(
                Input,
                grad_base,
                upstream,
                z,
                y,
                x,
                tl.full(gx.shape, 1.0, tl.float32),
                mask,
                volume,
                is_,
                index_type,
                True,
                False,
            )
        else:
            x0, tx, dx = _linear_axis(gx, iw, align, padding)
            y0, ty, dy = _linear_axis(gy, ih, align, padding)
            z0, tz, dz = _linear_axis(gz, id_, align, padding)
            x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
            wx, wy, wz = 1.0 - tx, 1.0 - ty, 1.0 - tz
            w00, w01, w10, w11 = wy * wz, wy * tz, ty * wz, ty * tz
            ib = Input + (n * is_[0] + c * is_[1])[:, None]
            v000 = _corner(
                ib,
                grad_base,
                upstream,
                z0,
                y0,
                x0,
                wx * w00,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v100 = _corner(
                ib,
                grad_base,
                upstream,
                z0,
                y0,
                x1,
                tx * w00,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v010 = _corner(
                ib,
                grad_base,
                upstream,
                z0,
                y1,
                x0,
                wx * w10,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v110 = _corner(
                ib,
                grad_base,
                upstream,
                z0,
                y1,
                x1,
                tx * w10,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v001 = _corner(
                ib,
                grad_base,
                upstream,
                z1,
                y0,
                x0,
                wx * w01,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v101 = _corner(
                ib,
                grad_base,
                upstream,
                z1,
                y0,
                x1,
                tx * w01,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v011 = _corner(
                ib,
                grad_base,
                upstream,
                z1,
                y1,
                x0,
                wx * w11,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )
            v111 = _corner(
                ib,
                grad_base,
                upstream,
                z1,
                y1,
                x1,
                tx * w11,
                mask,
                volume,
                is_,
                index_type,
                scatter,
                grid_gradient,
            )

            if grid_gradient:
                tx, ty, tz = tx[None, :], ty[None, :], tz[None, :]
                x_lo = _blend(v100 - v000, v110 - v010, ty)
                x_hi = _blend(v101 - v001, v111 - v011, ty)
                y_lo = _blend(v010 - v000, v110 - v100, tx)
                y_hi = _blend(v011 - v001, v111 - v101, tx)
                z_lo = _blend(v001 - v000, v101 - v100, tx)
                z_hi = _blend(v011 - v010, v111 - v110, tx)
                grad_x = tl.sum(upstream * _blend(x_lo, x_hi, tz), 0) * dx
                grad_y = tl.sum(upstream * _blend(y_lo, y_hi, tz), 0) * dy
                grad_z = tl.sum(upstream * _blend(z_lo, z_hi, ty), 0) * dz
                if channel_tiles == 1:
                    go = GradGrid + (n * points + s) * 3
                    tl.store(go, grad_x, point_mask)
                    tl.store(go + 1, grad_y, point_mask)
                    tl.store(go + 2, grad_z, point_mask)
                else:
                    partial = GradGrid + (n * channel_tiles + ct) * 3 * points + s
                    tl.store(partial, grad_x, point_mask)
                    tl.store(partial + points, grad_y, point_mask)
                    tl.store(partial + points * 2, grad_z, point_mask)


@libentry()
@triton.jit(do_not_specialize=["total", "points", "tiles"])
def _reduce_grid(
    Partial,
    GradGrid,
    total,
    points,
    tiles,
    block_t: tl.constexpr,
    block_s: tl.constexpr,
):
    tile = tl.arange(0, block_t)
    for start in range(tl.program_id(0), tl.cdiv(total, block_s), tl.num_programs(0)):
        s = start * block_s + tl.arange(0, block_s)
        n = s // (points * 3)
        axis = s % 3
        p = s // 3 % points
        idx = ((n[None, :] * tiles + tile[:, None]) * 3 + axis[None, :]) * points + p[
            None, :
        ]
        value = tl.load(
            Partial + idx, (s < total)[None, :] & (tile < tiles)[:, None], 0.0
        )
        tl.store(GradGrid + s, tl.sum(value, 0), s < total)


@libentry()
@triton.jit(do_not_specialize=["size"])
def _convert_grad_input(Accum, Output, size, block: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(size, block), tl.num_programs(0)):
        i = tile * block + tl.arange(0, block)
        tl.store(Output + i, tl.load(Accum + i, i < size, 0), i < size)


@libentry()
@triton.jit(do_not_specialize=["m", "c"])
def _transpose_channels(
    From,
    To,
    m,
    c,
    padded: tl.constexpr,
    reverse: tl.constexpr,
    block: tl.constexpr,
):
    pblocks = tl.cdiv(m, block)
    n = tl.program_id(0) // pblocks
    p = tl.program_id(0) % pblocks * block + tl.arange(0, block)
    ch = tl.arange(0, padded)
    ncp = n * c * m + ch[:, None] * m + p[None, :]
    npc = (n * m + p[:, None]) * padded + ch[None, :]
    ncp_mask = (ch[:, None] < c) & (p < m)[None, :]
    if reverse:
        vals = tl.load(From + npc, (p < m)[:, None], 0)
        tl.store(To + ncp, tl.trans(vals), ncp_mask)
    else:
        vals = tl.load(From + ncp, ncp_mask, 0)
        tl.store(To + npc, tl.trans(vals), (p < m)[:, None])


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
):
    value = tl.full(c.shape, 0.0, tl.float32)
    if (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (iz >= 0) & (iz < d):
        base = (((n * d + iz) * h + iy) * w + ix) * v + c
        if scatter:
            tl.atomic_add(Acc + base, u * weight, sem="relaxed")
        if gather:
            value = tl.load(Vol + base).to(tl.float32)
    return value


@libentry()
@triton.jit(do_not_specialize=["d", "h", "w", "points", "n_batch"])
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
    channels: tl.constexpr,
    align: tl.constexpr,
    padding: tl.constexpr,
    block: tl.constexpr,
    scatter: tl.constexpr,
    gather: tl.constexpr,
):
    pblocks = tl.cdiv(points, block)
    for tile in range(tl.program_id(0), n_batch * pblocks, tl.num_programs(0)):
        n = tile // pblocks
        start = (tile % pblocks) * block
        local = tl.arange(0, block)
        interleaved = tl.arange(0, block * 4)
        grid_ptr = Grid + (n * points + start) * 3
        raw = tl.load(
            grid_ptr + interleaved,
            (interleaved < block * 3) & (start * 3 + interleaved < points * 3),
            0.0,
        ).to(tl.float32)
        gx = tl.gather(raw, local * 3, 0)
        gy = tl.gather(raw, local * 3 + 1, 0)
        gz = tl.gather(raw, local * 3 + 2, 0)
        x0, fx, mx = _linear_axis(gx, w, align, padding)
        y0, fy, my = _linear_axis(gy, h, align, padding)
        z0, fz, mz = _linear_axis(gz, d, align, padding)
        ch = tl.arange(0, channels)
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
            p_global = n * points + start + k
            u = tl.load(Upstream + p_global * channels + ch).to(tl.float32)
            v000 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v100 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v010 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v110 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v001 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v101 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v011 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            )
            v111 = _packed_corner(
                Volume,
                Accum,
                channels,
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
            tl.store(
                Out + (n * points + start) * 3 + interleaved,
                out,
                (interleaved < block * 3) & (start * 3 + interleaved < points * 3),
            )


def _launch_packed(
    grad_output, input, grid, padding, align, scatter, gather, padded, points, volume
):
    n, c, d, h, w = input.shape
    spatial_tile = 4 if points <= 128 else 16
    programs = min(40, n * triton.cdiv(points, spatial_tile))
    layout_tile = 128 if padded >= 128 else 256
    volume_grid = (n * triton.cdiv(volume, layout_tile),)
    options = {"device": input.device, "dtype": input.dtype}
    with torch_device_fn.device(input.device):
        packed_input = input
        if gather:
            packed_input = torch.empty((n, volume, padded), **options)
            _transpose_channels[volume_grid](
                input, packed_input, volume, c, padded, False, layout_tile
            )
        packed_upstream = torch.empty((n, points, padded), **options)
        _transpose_channels[(n * triton.cdiv(points, layout_tile),)](
            grad_output, packed_upstream, points, c, padded, False, layout_tile
        )
        accum = (
            torch.zeros((n, volume, padded), device=input.device, dtype=torch.float32)
            if scatter
            else input
        )
        grad_grid = (
            torch.empty(grid.shape, **options)
            if gather
            else torch.zeros(grid.shape, **options)
        )
        _packed_backward[(programs,)](
            packed_input,
            packed_upstream,
            grid,
            accum,
            grad_grid,
            d,
            h,
            w,
            points,
            n,
            padded,
            align,
            padding,
            spatial_tile,
            scatter,
            gather,
            enable_fp_fusion=False,
        )
        if scatter:
            grad_input = torch.empty(input.shape, **options)
            _transpose_channels[volume_grid](
                accum, grad_input, volume, c, padded, True, layout_tile
            )
        else:
            grad_input = torch.zeros(input.shape, **options)
    return grad_input, grad_grid


def _max_offset(tensor):
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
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
    """Compute the input and coordinate gradients of 3D grid sampling."""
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

    if input.dtype == torch.float64:
        # Preserve the FP32 arithmetic and FP64 storage used by the generic op.
        with torch_device_fn.device(input.device):
            grad_input, grad_grid = _dispatch_backward(
                _from_fp64(grad_output),
                _from_fp64(input),
                _from_fp64(grid),
                nearest,
                padding_mode,
                align_corners,
                need_input,
                need_grid,
            )
            return _to_fp64(grad_input), _to_fp64(grad_grid)

    return _dispatch_backward(
        grad_output,
        input,
        grid,
        nearest,
        padding_mode,
        align_corners,
        need_input,
        need_grid,
    )


def _dispatch_backward(
    grad_output,
    input,
    grid,
    nearest,
    padding_mode,
    align_corners,
    need_input,
    need_grid,
):
    n, channels, depth, height, width = input.shape
    _, out_d, out_h, out_w, _ = grid.shape
    output_options = {"device": input.device, "dtype": input.dtype}
    points = out_d * out_h * out_w
    volume = depth * height * width
    padded = max(32 // input.element_size(), triton.next_power_of_2(channels))
    if (
        not nearest
        and padded <= 128
        and n * max(points, volume) * padded < 2**31
        and input.is_contiguous()
        and grid.is_contiguous()
        and grad_output.is_contiguous()
    ):
        return _launch_packed(
            grad_output,
            input,
            grid,
            padding_mode,
            align_corners,
            need_input,
            need_grid,
            padded,
            points,
            volume,
        )

    block_c = min(8, triton.next_power_of_2(channels))
    block_s = 16 if points <= 512 else 32
    channel_tiles = triton.cdiv(channels, block_c)
    spatial_tiles = triton.cdiv(points, block_s)
    programs = min(64, n * channel_tiles * spatial_tiles)
    index_type = (
        tl.int64
        if max(
            grid.numel(), input.numel(), *map(_max_offset, (grad_output, input, grid))
        )
        >= 2**31
        else tl.int32
    )
    with torch_device_fn.device(input.device):
        accum = (
            torch.zeros(input.shape, device=input.device, dtype=torch.float32)
            if need_input
            else None
        )
        grad_grid = (
            torch.zeros(grid.shape, **output_options)
            if nearest or not need_grid
            else torch.empty(grid.shape, **output_options)
        )
        partial = (
            torch.empty(
                (n, channel_tiles, 3, points), device=input.device, dtype=torch.float32
            )
            if not nearest and need_grid and channel_tiles > 1
            else grad_grid
        )
        _backward[(programs,)](
            grad_output,
            input,
            grid,
            accum if need_input else input,
            partial,
            n,
            channels,
            *(depth, height, width),
            *(out_d, out_h, out_w),
            *input.stride(),
            *grid.stride(),
            *grad_output.stride(),
            channel_tiles,
            spatial_tiles,
            block_c,
            block_s,
            nearest,
            padding_mode,
            align_corners,
            need_input,
            need_grid,
            index_type,
            enable_fp_fusion=False,
        )
        if not nearest and need_grid and channel_tiles > 1:
            _reduce_grid[(min(64, triton.cdiv(grid.numel(), 128)),)](
                partial,
                grad_grid,
                grid.numel(),
                points,
                channel_tiles,
                triton.next_power_of_2(channel_tiles),
                128,
            )
        grad_input = accum if need_input else torch.zeros(input.shape, **output_options)
        if need_input and input.dtype != torch.float32:
            grad_input = torch.empty(input.shape, **output_options)
            _convert_grad_input[(min(64, triton.cdiv(input.numel(), 1024)),)](
                accum, grad_input, input.numel(), 1024
            )
    return grad_input, grad_grid
