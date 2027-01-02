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

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _grid_sampler_cubic_weight(t, a: tl.constexpr):
    # Keys cubic convolution (a=-0.75), same as grid_sampler_2d.
    ad = tl.abs(t)
    ad2 = ad * ad
    ad3 = ad2 * ad
    w1 = (a + 2.0) * ad3 - (a + 3.0) * ad2 + 1.0
    w2 = a * ad3 - 5.0 * a * ad2 + 8.0 * a * ad - 4.0 * a
    return tl.where(ad <= 1.0, w1, tl.where(ad < 2.0, w2, 0.0))


@triton.jit
def _grid_sampler_round_half_to_even(x):
    """Round half to even (banker's rounding), matching PyTorch's nearbyint.

    The parity check stays entirely in the float domain (no int cast).
    """
    r = tl.floor(x)
    d = x - r
    is_odd = tl.abs(r - 2.0 * tl.floor(r / 2.0)) > 0.5
    return tl.where((d > 0.5) | ((tl.abs(d - 0.5) < 1e-10) & is_odd), r + 1.0, r)


@triton.jit
def _grid_sampler_reflect_coord(coord, n, align_corners: tl.constexpr):
    """Reflect a continuous (pixel-space) coordinate into the valid range.

    align_corners=True:  reflect over [0, n-1] (twice_low=0, twice_high=2n-2).
    align_corners=False: reflect over [-0.5, n-0.5] (twice_low=-1, twice_high=2n-1).
    span is the HALF-period: the triangle wave folds every span and the flip
    parity picks the mirror. Mirrors grid_sampler_2d._reflect_coord.
    """
    if align_corners:
        min = 0.0
        span = n - 1.0
    else:
        min = -0.5
        span = n * 1.0
    in_abs = tl.abs(coord - min)
    extra = in_abs % span
    flips = tl.floor(in_abs / span)
    ref = tl.where(flips % 2 == 0, extra, span - extra) + min
    ref = tl.where(span == 0, 0.0, ref)
    return tl.minimum(tl.maximum(ref, 0.0), n - 1)


@triton.jit
def _grid_sampler_reflect_int_index(idx, n, align_corners: tl.constexpr):
    """Reflect an integer tap index into [0, n-1] (multi-period safe)."""
    if align_corners:
        p = 2 * (n - 1)
        idx_mod = tl.where(p == 0, 0, idx - tl.floor(idx / p) * p)
        return tl.where(idx_mod >= n, p - idx_mod, idx_mod).to(tl.int32)
    else:
        p = 2 * n
        x = idx + 0.5
        x_mod = x - tl.floor(x / p) * p
        x_mod = tl.where(x_mod > n, p - x_mod, x_mod)
        return (x_mod - 0.5).to(tl.int32)


@libentry()
@triton.jit
def grid_sampler_4d_kernel(
    input_ptr,
    grid_ptr,
    output_ptr,
    N,
    C,
    IH,
    IW,
    OH,
    OW,
    interpolation_mode: tl.constexpr,
    padding_mode: tl.constexpr,
    align_corners: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = idx < total

    ow = idx % OW
    oh = idx // OW % OH
    c = idx // OW // OH % C
    n = idx // OW // OH // C % N

    # Grid coordinates: loaded in fp32 regardless of tensor dtype (matching
    # the reference, which always computes coordinates in float precision).
    # NaN grid entries are replaced with a sentinel outside [-1, 1] so the
    # padding branches produce a deterministic result; zeros padding then
    # yields 0 (PyTorch semantics) and border/reflection yield edge values.
    grid_offset = ((n * OH + oh) * OW + ow) * 2
    gx = tl.load(grid_ptr + grid_offset, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(grid_ptr + grid_offset + 1, mask=mask, other=0.0).to(tl.float32)
    # torch's CUDA clip/reflection propagate NaN as 0 (fmaxf/fminf drop NaN),
    # i.e. a NaN coordinate samples the (0, 0) edge pixel: border/reflection
    # return input[0] and zeros padding returns 0. Sentinel -1 before the
    # padding branches reproduces exactly that (clamp(-1)=0, reflect(-1)=0).
    # torch's bilinear/nearest coordinate paths fold NaN to the 0 edge via
    # CUDA fmaxf/fminf, but the bicubic path propagates NaN through the cubic
    # weights. Keep the raw grid for bicubic and sentinel -1 (edge coordinate)
    # for bilinear/nearest; zeros-padding additionally masks NaN taps to 0.
    grid_nan = (gx != gx) | (gy != gy)

    gx_raw = gx
    gy_raw = gy
    gx = tl.where(gx != gx, -1.0, gx)
    gy = tl.where(gy != gy, -1.0, gy)

    if align_corners:
        x = (gx + 1) * (IW - 1) / 2
        y = (gy + 1) * (IH - 1) / 2
    else:
        x = gx * (IW / 2) + (IW - 1) / 2
        y = gy * (IH / 2) + (IH - 1) / 2

    if interpolation_mode == 0:  # Bilinear
        if padding_mode == 2:
            x = _grid_sampler_reflect_coord(x, IW, align_corners)
            y = _grid_sampler_reflect_coord(y, IH, align_corners)
        x0 = tl.floor(x).to(tl.int32)
        y0 = tl.floor(y).to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        wx1 = x - x0.to(tl.float32)
        wy1 = y - y0.to(tl.float32)
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        if padding_mode == 0:  # Zeros
            x0c = x0
            y0c = y0
            x1c = x1
            y1c = y1
            # NaN grid -> every tap invalid (torch zeros+NaN yields 0).
            x0v = (x0 >= 0) & (x0 < IW) & ~grid_nan
            y0v = (y0 >= 0) & (y0 < IH)
            x1v = (x1 >= 0) & (x1 < IW) & ~grid_nan
            y1v = (y1 >= 0) & (y1 < IH)
        elif padding_mode == 1:  # Border
            x0c = tl.minimum(tl.maximum(x0, 0), IW - 1)
            y0c = tl.minimum(tl.maximum(y0, 0), IH - 1)
            x1c = tl.minimum(tl.maximum(x1, 0), IW - 1)
            y1c = tl.minimum(tl.maximum(y1, 0), IH - 1)
            x0v = True
            y0v = True
            x1v = True
            y1v = True
        else:  # Reflection: reflect each integer tap independently
            x0c = _grid_sampler_reflect_int_index(x0.to(tl.float32), IW, align_corners)
            y0c = _grid_sampler_reflect_int_index(y0.to(tl.float32), IH, align_corners)
            x1c = _grid_sampler_reflect_int_index(x1.to(tl.float32), IW, align_corners)
            y1c = _grid_sampler_reflect_int_index(y1.to(tl.float32), IH, align_corners)
            x0v = True
            y0v = True
            x1v = True
            y1v = True

        nc_off = (n * C + c).to(tl.int64) * IH * IW
        v00 = tl.load(
            input_ptr + nc_off + y0c.to(tl.int64) * IW + x0c,
            mask=mask & x0v & y0v,
            other=0.0,
        )
        v01 = tl.load(
            input_ptr + nc_off + y0c.to(tl.int64) * IW + x1c,
            mask=mask & x1v & y0v,
            other=0.0,
        )
        v10 = tl.load(
            input_ptr + nc_off + y1c.to(tl.int64) * IW + x0c,
            mask=mask & x0v & y1v,
            other=0.0,
        )
        v11 = tl.load(
            input_ptr + nc_off + y1c.to(tl.int64) * IW + x1c,
            mask=mask & x1v & y1v,
            other=0.0,
        )

        result = v00 * wx0 * wy0 + v01 * wx1 * wy0 + v10 * wx0 * wy1 + v11 * wx1 * wy1
        # torch CUDA quirk: bilinear + zeros + align_corners=True keeps NaN
        # weights (a NaN grid yields NaN there); every other zeros case yields 0.
        if padding_mode == 0 and align_corners:
            result = tl.where(grid_nan, float("nan"), result)

    elif interpolation_mode == 1:  # Nearest
        if padding_mode == 2:
            x = _grid_sampler_reflect_coord(x, IW, align_corners)
            y = _grid_sampler_reflect_coord(y, IH, align_corners)
        # Round to nearest even (matching PyTorch's nearbyint).
        x_floor = tl.floor(x)
        y_floor = tl.floor(y)
        x_frac = x - x_floor
        y_frac = y - y_floor
        x_floor_int = x_floor.to(tl.int32)
        y_floor_int = y_floor.to(tl.int32)
        x_is_half = x_frac == 0.5
        y_is_half = y_frac == 0.5
        x_up = (x_frac > 0.5) | (x_is_half & ((x_floor_int & 1) == 1))
        y_up = (y_frac > 0.5) | (y_is_half & ((y_floor_int & 1) == 1))
        x_near = x_floor_int + x_up.to(tl.int32)
        y_near = y_floor_int + y_up.to(tl.int32)

        if padding_mode == 0:  # Zeros
            # NaN grid -> out of range (torch zeros+NaN yields 0).
            x_in = (x_near >= 0) & (x_near < IW) & ~grid_nan
            y_in = (y_near >= 0) & (y_near < IH)
            x_near = tl.minimum(tl.maximum(x_near, 0), IW - 1)
            y_near = tl.minimum(tl.maximum(y_near, 0), IH - 1)
            pixel_mask = mask & x_in & y_in
        else:  # Border / Reflection: coordinates are already clipped in-range
            x_near = tl.minimum(tl.maximum(x_near, 0), IW - 1)
            y_near = tl.minimum(tl.maximum(y_near, 0), IH - 1)
            pixel_mask = mask

        offset = ((n * C + c) * IH + y_near) * IW + x_near
        result = tl.load(input_ptr + offset, mask=pixel_mask, other=0.0)

    else:  # Bicubic
        # NaN grid values must propagate (torch bicubic keeps NaN), so the
        # bicubic path works on the raw coordinates without the sentinel.
        if align_corners:
            x = (gx_raw + 1) * (IW - 1) / 2
            y = (gy_raw + 1) * (IH - 1) / 2
        else:
            x = gx_raw * (IW / 2) + (IW - 1) / 2
            y = gy_raw * (IH / 2) + (IH - 1) / 2
        a: tl.constexpr = -0.75
        x_base_f = tl.floor(x)
        y_base_f = tl.floor(y)
        x_base = x_base_f.to(tl.int32)
        y_base = y_base_f.to(tl.int32)
        tx = x - x_base_f
        ty = y - y_base_f

        wx0 = _grid_sampler_cubic_weight(tx + 1.0, a)
        wx1 = _grid_sampler_cubic_weight(tx, a)
        wx2 = _grid_sampler_cubic_weight(tx - 1.0, a)
        wx3 = _grid_sampler_cubic_weight(tx - 2.0, a)
        wy0 = _grid_sampler_cubic_weight(ty + 1.0, a)
        wy1 = _grid_sampler_cubic_weight(ty, a)
        wy2 = _grid_sampler_cubic_weight(ty - 1.0, a)
        wy3 = _grid_sampler_cubic_weight(ty - 2.0, a)

        ix0 = x_base - 1
        ix1 = x_base
        ix2 = x_base + 1
        ix3 = x_base + 2
        iy0 = y_base - 1
        iy1 = y_base
        iy2 = y_base + 1
        iy3 = y_base + 2

        if padding_mode == 0:  # Zeros
            ix0c = ix0
            ix1c = ix1
            ix2c = ix2
            ix3c = ix3
            iy0c = iy0
            iy1c = iy1
            iy2c = iy2
            iy3c = iy3
            ix0v = (ix0 >= 0) & (ix0 < IW)
            ix1v = (ix1 >= 0) & (ix1 < IW)
            ix2v = (ix2 >= 0) & (ix2 < IW)
            ix3v = (ix3 >= 0) & (ix3 < IW)
            iy0v = (iy0 >= 0) & (iy0 < IH)
            iy1v = (iy1 >= 0) & (iy1 < IH)
            iy2v = (iy2 >= 0) & (iy2 < IH)
            iy3v = (iy3 >= 0) & (iy3 < IH)
        elif padding_mode == 1:  # Border
            ix0c = tl.minimum(tl.maximum(ix0, 0), IW - 1)
            ix1c = tl.minimum(tl.maximum(ix1, 0), IW - 1)
            ix2c = tl.minimum(tl.maximum(ix2, 0), IW - 1)
            ix3c = tl.minimum(tl.maximum(ix3, 0), IW - 1)
            iy0c = tl.minimum(tl.maximum(iy0, 0), IH - 1)
            iy1c = tl.minimum(tl.maximum(iy1, 0), IH - 1)
            iy2c = tl.minimum(tl.maximum(iy2, 0), IH - 1)
            iy3c = tl.minimum(tl.maximum(iy3, 0), IH - 1)
            ix0v = True
            ix1v = True
            ix2v = True
            ix3v = True
            iy0v = True
            iy1v = True
            iy2v = True
            iy3v = True
        else:  # Reflection
            ix0c = _grid_sampler_reflect_int_index(
                ix0.to(tl.float32), IW, align_corners
            )
            ix1c = _grid_sampler_reflect_int_index(
                ix1.to(tl.float32), IW, align_corners
            )
            ix2c = _grid_sampler_reflect_int_index(
                ix2.to(tl.float32), IW, align_corners
            )
            ix3c = _grid_sampler_reflect_int_index(
                ix3.to(tl.float32), IW, align_corners
            )
            iy0c = _grid_sampler_reflect_int_index(
                iy0.to(tl.float32), IH, align_corners
            )
            iy1c = _grid_sampler_reflect_int_index(
                iy1.to(tl.float32), IH, align_corners
            )
            iy2c = _grid_sampler_reflect_int_index(
                iy2.to(tl.float32), IH, align_corners
            )
            iy3c = _grid_sampler_reflect_int_index(
                iy3.to(tl.float32), IH, align_corners
            )
            ix0v = True
            ix1v = True
            ix2v = True
            ix3v = True
            iy0v = True
            iy1v = True
            iy2v = True
            iy3v = True

        nc_off = (n * C + c).to(tl.int64) * IH * IW
        p00 = tl.load(
            input_ptr + nc_off + iy0c.to(tl.int64) * IW + ix0c,
            mask=mask & ix0v & iy0v,
            other=0.0,
        )
        p01 = tl.load(
            input_ptr + nc_off + iy0c.to(tl.int64) * IW + ix1c,
            mask=mask & ix1v & iy0v,
            other=0.0,
        )
        p02 = tl.load(
            input_ptr + nc_off + iy0c.to(tl.int64) * IW + ix2c,
            mask=mask & ix2v & iy0v,
            other=0.0,
        )
        p03 = tl.load(
            input_ptr + nc_off + iy0c.to(tl.int64) * IW + ix3c,
            mask=mask & ix3v & iy0v,
            other=0.0,
        )
        p10 = tl.load(
            input_ptr + nc_off + iy1c.to(tl.int64) * IW + ix0c,
            mask=mask & ix0v & iy1v,
            other=0.0,
        )
        p11 = tl.load(
            input_ptr + nc_off + iy1c.to(tl.int64) * IW + ix1c,
            mask=mask & ix1v & iy1v,
            other=0.0,
        )
        p12 = tl.load(
            input_ptr + nc_off + iy1c.to(tl.int64) * IW + ix2c,
            mask=mask & ix2v & iy1v,
            other=0.0,
        )
        p13 = tl.load(
            input_ptr + nc_off + iy1c.to(tl.int64) * IW + ix3c,
            mask=mask & ix3v & iy1v,
            other=0.0,
        )
        p20 = tl.load(
            input_ptr + nc_off + iy2c.to(tl.int64) * IW + ix0c,
            mask=mask & ix0v & iy2v,
            other=0.0,
        )
        p21 = tl.load(
            input_ptr + nc_off + iy2c.to(tl.int64) * IW + ix1c,
            mask=mask & ix1v & iy2v,
            other=0.0,
        )
        p22 = tl.load(
            input_ptr + nc_off + iy2c.to(tl.int64) * IW + ix2c,
            mask=mask & ix2v & iy2v,
            other=0.0,
        )
        p23 = tl.load(
            input_ptr + nc_off + iy2c.to(tl.int64) * IW + ix3c,
            mask=mask & ix3v & iy2v,
            other=0.0,
        )
        p30 = tl.load(
            input_ptr + nc_off + iy3c.to(tl.int64) * IW + ix0c,
            mask=mask & ix0v & iy3v,
            other=0.0,
        )
        p31 = tl.load(
            input_ptr + nc_off + iy3c.to(tl.int64) * IW + ix1c,
            mask=mask & ix1v & iy3v,
            other=0.0,
        )
        p32 = tl.load(
            input_ptr + nc_off + iy3c.to(tl.int64) * IW + ix2c,
            mask=mask & ix2v & iy3v,
            other=0.0,
        )
        p33 = tl.load(
            input_ptr + nc_off + iy3c.to(tl.int64) * IW + ix3c,
            mask=mask & ix3v & iy3v,
            other=0.0,
        )

        row0 = (p00 * wx0 + p01 * wx1 + p02 * wx2 + p03 * wx3) * wy0
        row1 = (p10 * wx0 + p11 * wx1 + p12 * wx2 + p13 * wx3) * wy1
        row2 = (p20 * wx0 + p21 * wx1 + p22 * wx2 + p23 * wx3) * wy2
        row3 = (p30 * wx0 + p31 * wx1 + p32 * wx2 + p33 * wx3) * wy3
        result = row0 + row1 + row2 + row3
        # torch bicubic propagates NaN grid values to the output under every
        # padding mode (NaN survives the cubic weights).
        result = tl.where(grid_nan, float("nan"), result)

    out_offset = ((n * C + c) * OH + oh) * OW + ow
    tl.store(output_ptr + out_offset, result, mask=mask)


@libentry()
@triton.jit
def grid_sampler_5d_kernel(
    input_ptr,
    grid_ptr,
    output_ptr,
    N,
    C,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    interpolation_mode: tl.constexpr,
    padding_mode: tl.constexpr,
    align_corners: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OD * OH * OW
    mask = idx < total

    ow = idx % OW
    oh = idx // OW % OH
    od = idx // OW // OH % OD
    c = idx // OW // OH // OD % C
    n = idx // OW // OH // OD // C % N

    grid_offset = (((n * OD + od) * OH + oh) * OW + ow) * 3
    gx = tl.load(grid_ptr + grid_offset, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(grid_ptr + grid_offset + 1, mask=mask, other=0.0).to(tl.float32)
    gz = tl.load(grid_ptr + grid_offset + 2, mask=mask, other=0.0).to(tl.float32)
    # NaN grid entries: sentinel -1, see the 4D kernel comment.
    grid_nan = (gx != gx) | (gy != gy) | (gz != gz)
    gx = tl.where(gx != gx, -1.0, gx)
    gy = tl.where(gy != gy, -1.0, gy)
    gz = tl.where(gz != gz, -1.0, gz)

    if align_corners:
        x = (gx + 1) * (IW - 1) / 2
        y = (gy + 1) * (IH - 1) / 2
        z = (gz + 1) * (ID - 1) / 2
    else:
        x = gx * (IW / 2) + (IW - 1) / 2
        y = gy * (IH / 2) + (IH - 1) / 2
        z = gz * (ID / 2) + (ID - 1) / 2

    if interpolation_mode == 0:  # Trilinear (bilinear in 5D)
        if padding_mode == 2:
            x = _grid_sampler_reflect_coord(x, IW, align_corners)
            y = _grid_sampler_reflect_coord(y, IH, align_corners)
            z = _grid_sampler_reflect_coord(z, ID, align_corners)
        x0 = tl.floor(x).to(tl.int32)
        y0 = tl.floor(y).to(tl.int32)
        z0 = tl.floor(z).to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        z1 = z0 + 1
        wx1 = x - x0.to(tl.float32)
        wy1 = y - y0.to(tl.float32)
        wz1 = z - z0.to(tl.float32)
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1
        wz0 = 1.0 - wz1

        if padding_mode == 0:  # Zeros: each corner masked by its own coords only
            x0c = x0
            y0c = y0
            z0c = z0
            x1c = x1
            y1c = y1
            z1c = z1
            # NaN grid -> every corner invalid (torch zeros+NaN yields 0).
            m000 = (
                (x0 >= 0)
                & (x0 < IW)
                & (y0 >= 0)
                & (y0 < IH)
                & (z0 >= 0)
                & (z0 < ID)
                & ~grid_nan
            )
            m100 = (
                (x1 >= 0)
                & (x1 < IW)
                & (y0 >= 0)
                & (y0 < IH)
                & (z0 >= 0)
                & (z0 < ID)
                & ~grid_nan
            )
            m010 = (
                (x0 >= 0)
                & (x0 < IW)
                & (y1 >= 0)
                & (y1 < IH)
                & (z0 >= 0)
                & (z0 < ID)
                & ~grid_nan
            )
            m110 = (
                (x1 >= 0)
                & (x1 < IW)
                & (y1 >= 0)
                & (y1 < IH)
                & (z0 >= 0)
                & (z0 < ID)
                & ~grid_nan
            )
            m001 = (
                (x0 >= 0)
                & (x0 < IW)
                & (y0 >= 0)
                & (y0 < IH)
                & (z1 >= 0)
                & (z1 < ID)
                & ~grid_nan
            )
            m101 = (
                (x1 >= 0)
                & (x1 < IW)
                & (y0 >= 0)
                & (y0 < IH)
                & (z1 >= 0)
                & (z1 < ID)
                & ~grid_nan
            )
            m011 = (
                (x0 >= 0)
                & (x0 < IW)
                & (y1 >= 0)
                & (y1 < IH)
                & (z1 >= 0)
                & (z1 < ID)
                & ~grid_nan
            )
            m111 = (
                (x1 >= 0)
                & (x1 < IW)
                & (y1 >= 0)
                & (y1 < IH)
                & (z1 >= 0)
                & (z1 < ID)
                & ~grid_nan
            )
        elif padding_mode == 1:  # Border: clamp each corner
            x0c = tl.minimum(tl.maximum(x0, 0), IW - 1)
            y0c = tl.minimum(tl.maximum(y0, 0), IH - 1)
            z0c = tl.minimum(tl.maximum(z0, 0), ID - 1)
            x1c = tl.minimum(tl.maximum(x1, 0), IW - 1)
            y1c = tl.minimum(tl.maximum(y1, 0), IH - 1)
            z1c = tl.minimum(tl.maximum(z1, 0), ID - 1)
            m000 = True
            m100 = True
            m010 = True
            m110 = True
            m001 = True
            m101 = True
            m011 = True
            m111 = True
        else:  # Reflection: reflect each integer tap independently
            x0c = _grid_sampler_reflect_int_index(x0.to(tl.float32), IW, align_corners)
            y0c = _grid_sampler_reflect_int_index(y0.to(tl.float32), IH, align_corners)
            z0c = _grid_sampler_reflect_int_index(z0.to(tl.float32), ID, align_corners)
            x1c = _grid_sampler_reflect_int_index(x1.to(tl.float32), IW, align_corners)
            y1c = _grid_sampler_reflect_int_index(y1.to(tl.float32), IH, align_corners)
            z1c = _grid_sampler_reflect_int_index(z1.to(tl.float32), ID, align_corners)
            m000 = True
            m100 = True
            m010 = True
            m110 = True
            m001 = True
            m101 = True
            m011 = True
            m111 = True

        base = (n * C + c).to(tl.int64) * ID * IH * IW
        v000 = tl.load(
            input_ptr + base + z0c.to(tl.int64) * IH * IW + y0c.to(tl.int64) * IW + x0c,
            mask=mask & m000,
            other=0.0,
        )
        v100 = tl.load(
            input_ptr + base + z0c.to(tl.int64) * IH * IW + y0c.to(tl.int64) * IW + x1c,
            mask=mask & m100,
            other=0.0,
        )
        v010 = tl.load(
            input_ptr + base + z0c.to(tl.int64) * IH * IW + y1c.to(tl.int64) * IW + x0c,
            mask=mask & m010,
            other=0.0,
        )
        v110 = tl.load(
            input_ptr + base + z0c.to(tl.int64) * IH * IW + y1c.to(tl.int64) * IW + x1c,
            mask=mask & m110,
            other=0.0,
        )
        v001 = tl.load(
            input_ptr + base + z1c.to(tl.int64) * IH * IW + y0c.to(tl.int64) * IW + x0c,
            mask=mask & m001,
            other=0.0,
        )
        v101 = tl.load(
            input_ptr + base + z1c.to(tl.int64) * IH * IW + y0c.to(tl.int64) * IW + x1c,
            mask=mask & m101,
            other=0.0,
        )
        v011 = tl.load(
            input_ptr + base + z1c.to(tl.int64) * IH * IW + y1c.to(tl.int64) * IW + x0c,
            mask=mask & m011,
            other=0.0,
        )
        v111 = tl.load(
            input_ptr + base + z1c.to(tl.int64) * IH * IW + y1c.to(tl.int64) * IW + x1c,
            mask=mask & m111,
            other=0.0,
        )

        result = (
            v000 * wx0 * wy0 * wz0
            + v100 * wx1 * wy0 * wz0
            + v010 * wx0 * wy1 * wz0
            + v110 * wx1 * wy1 * wz0
            + v001 * wx0 * wy0 * wz1
            + v101 * wx1 * wy0 * wz1
            + v011 * wx0 * wy1 * wz1
            + v111 * wx1 * wy1 * wz1
        )

    else:  # Nearest (bicubic is 4D-only)
        if padding_mode == 2:
            x = _grid_sampler_reflect_coord(x, IW, align_corners)
            y = _grid_sampler_reflect_coord(y, IH, align_corners)
            z = _grid_sampler_reflect_coord(z, ID, align_corners)
        x_floor = tl.floor(x)
        y_floor = tl.floor(y)
        z_floor = tl.floor(z)
        x_frac = x - x_floor
        y_frac = y - y_floor
        z_frac = z - z_floor
        x_floor_int = x_floor.to(tl.int32)
        y_floor_int = y_floor.to(tl.int32)
        z_floor_int = z_floor.to(tl.int32)
        x_is_half = x_frac == 0.5
        y_is_half = y_frac == 0.5
        z_is_half = z_frac == 0.5
        x_up = (x_frac > 0.5) | (x_is_half & ((x_floor_int & 1) == 1))
        y_up = (y_frac > 0.5) | (y_is_half & ((y_floor_int & 1) == 1))
        z_up = (z_frac > 0.5) | (z_is_half & ((z_floor_int & 1) == 1))
        x_near = x_floor_int + x_up.to(tl.int32)
        y_near = y_floor_int + y_up.to(tl.int32)
        z_near = z_floor_int + z_up.to(tl.int32)

        if padding_mode == 0:  # Zeros
            # NaN grid -> out of range (torch zeros+NaN yields 0).
            x_in = (x_near >= 0) & (x_near < IW) & ~grid_nan
            y_in = (y_near >= 0) & (y_near < IH)
            z_in = (z_near >= 0) & (z_near < ID)
            x_near = tl.minimum(tl.maximum(x_near, 0), IW - 1)
            y_near = tl.minimum(tl.maximum(y_near, 0), IH - 1)
            z_near = tl.minimum(tl.maximum(z_near, 0), ID - 1)
            pixel_mask = mask & x_in & y_in & z_in
        else:
            x_near = tl.minimum(tl.maximum(x_near, 0), IW - 1)
            y_near = tl.minimum(tl.maximum(y_near, 0), IH - 1)
            z_near = tl.minimum(tl.maximum(z_near, 0), ID - 1)
            pixel_mask = mask

        offset = ((((n * C + c) * ID + z_near) * IH + y_near) * IW) + x_near
        result = tl.load(input_ptr + offset, mask=pixel_mask, other=0.0)

    out_offset = ((((n * C + c) * OD + od) * OH + oh) * OW) + ow
    tl.store(output_ptr + out_offset, result, mask=mask)


def grid_sampler(
    input: torch.Tensor,
    grid: torch.Tensor,
    interpolation_mode: int = 0,
    padding_mode: int = 0,
    align_corners: bool = False,
):
    """Samples the input tensor at normalized grid coordinates.

    Uses bilinear, nearest, or bicubic interpolation with zeros, border, or
    reflection padding. 4D (N, C, IH, IW) inputs use bilinear/nearest/bicubic
    interpolation; 5D (N, C, ID, IH, IW) inputs use trilinear/nearest.

    Args:
        input: 4D (N, C, IH, IW) or 5D (N, C, ID, IH, IW) tensor.
        grid: (N, OH, OW, 2) or (N, OD, OH, OW, 3) flow field in [-1, 1].
        interpolation_mode: 0=Bilinear, 1=Nearest, 2=Bicubic (4D only).
        padding_mode: 0=Zeros, 1=Border, 2=Reflection.
        align_corners: If True, extrema (-1, 1) refer to the corner pixel centers.
    """
    logger.debug("GEMS_ENFLAME_GCU400 GRID_SAMPLER")

    if input.ndim not in (4, 5):
        raise ValueError(
            f"grid_sampler(): expected 4D or 5D input, but got {input.ndim}D input"
        )
    if grid.shape[-1] != input.ndim - 2:
        raise ValueError(
            f"grid_sampler(): expected grid to have {input.ndim - 2} in its last "
            f"dimension, but got {grid.shape[-1]}"
        )
    if grid.shape[0] != input.shape[0]:
        raise ValueError(
            f"grid_sampler(): expected grid and input to have the same size of "
            f"the first dimension, but got grid.size(0) = {grid.shape[0]} and "
            f"input.size(0) = {input.shape[0]}"
        )
    if interpolation_mode not in (0, 1, 2):
        raise ValueError(
            f"grid_sampler(): expected interpolation_mode to be 0, 1 or 2, "
            f"but got {interpolation_mode}"
        )
    if padding_mode not in (0, 1, 2):
        raise ValueError(
            f"grid_sampler(): expected padding_mode to be 0, 1 or 2, "
            f"but got {padding_mode}"
        )
    if interpolation_mode == 2 and input.ndim == 5:
        raise ValueError("grid_sampler(): bicubic interpolation only supports 4D input")

    N = input.shape[0]
    C = input.shape[1]
    output_shape = input.shape[0:2] + grid.shape[1:-1]
    output = torch.empty(output_shape, dtype=input.dtype, device=input.device)

    if output.numel() == 0:
        return output

    input_strided = input if input.is_contiguous() else input.contiguous()
    grid_strided = grid if grid.is_contiguous() else grid.contiguous()

    def grid_fn(meta):
        return (triton.cdiv(output.numel(), meta["BLOCK_SIZE"]),)

    if input.ndim == 4:
        IH, IW = input.shape[2], input.shape[3]
        OH, OW = grid.shape[1], grid.shape[2]
        grid_sampler_4d_kernel[grid_fn](
            input_strided,
            grid_strided,
            output,
            N,
            C,
            IH,
            IW,
            OH,
            OW,
            interpolation_mode,
            padding_mode,
            align_corners,
            # BLOCK_SIZE=1024 balances occupancy and register pressure for
            # typical image-size grids (matches grid_sampler_2d).
            BLOCK_SIZE=1024,
        )
    else:
        ID, IH, IW = input.shape[2], input.shape[3], input.shape[4]
        OD, OH, OW = grid.shape[1], grid.shape[2], grid.shape[3]
        grid_sampler_5d_kernel[grid_fn](
            input_strided,
            grid_strided,
            output,
            N,
            C,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            interpolation_mode,
            padding_mode,
            align_corners,
            # Volumetric 5D data is far more memory-bound, so the block stays smaller than the 4D one, but it must
            # cover the 128 lanes of a 4-warp program: BLOCK_SIZE=64 left half of every program idle (0.58x of aten
            # on (1, 8, 16, 16, 16) vs 0.79x for fp32, i.e. the idle lanes, not the gathers, set the rate).
            BLOCK_SIZE=256,
        )

    return output
