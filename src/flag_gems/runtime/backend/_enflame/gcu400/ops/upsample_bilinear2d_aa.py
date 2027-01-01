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

"""GCU400-specific upsample_bilinear2d_aa implementation.

The common implementation uses a 2D (cdiv(OW, BLOCK_X), cdiv(OH, BLOCK_Y)) grid; with large OH
grid.y exceeds GCU400's 255 hardware limit and raises OutOfResources. Here the 2D tiles are
flattened into a 1D task queue, with a fixed program count plus an in-kernel stride loop over all
output tiles, removing the grid dimension limit and decoupling program count from output size.

Downsampling (scale < 1) widens the antialiasing support window beyond the 2 upsampling taps, so
it uses a separate kernel that walks the whole (interpolate_h x interpolate_w) source window.
"""

import logging
import math
import warnings
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn

logger = logging.getLogger(__name__)

GCU_NUM_PROGRAMS = 48
BLOCK_X = 256
BLOCK_Y = 8


@triton.jit(
    do_not_specialize=[
        "N",
        "C",
        "OH",
        "OW",
        "IH",
        "IW",
        "reciprocal_scale_h",
        "reciprocal_scale_w",
        "num_h",
        "den_h",
        "num_w",
        "den_w",
        "num_tiles_x",
        "num_tiles",
    ]
)
def _upsample_bilinear2d_aa_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OH,
    OW,
    IH,
    IW,
    reciprocal_scale_h,
    reciprocal_scale_w,
    num_h,
    den_h,
    num_w,
    den_w,
    num_tiles_x,
    num_tiles,
    EXACT_H: tl.constexpr,
    EXACT_W: tl.constexpr,
    WIDE_H: tl.constexpr,
    WIDE_W: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_SIZE_X: tl.constexpr,
    BLOCK_SIZE_Y: tl.constexpr,
):
    pid = tl.program_id(0)
    range_x = tl.arange(0, BLOCK_SIZE_X)
    range_y = tl.arange(0, BLOCK_SIZE_Y)

    # Each program strides over several output tiles; tile count does not grow with output size.
    for tile_id in tl.range(pid, num_tiles, NUM_PROGRAMS):
        tile_y = tile_id // num_tiles_x
        tile_x = tile_id % num_tiles_x
        oh = tile_y * BLOCK_SIZE_Y + range_y
        ow = tile_x * BLOCK_SIZE_X + range_x
        out_mask = (oh[:, None] < OH) & (ow[None, :] < OW)

        # Antialiased bilinear, upsampling: support window is 2 source pixels per output pixel.
        center_w = (ow + 0.5) * reciprocal_scale_w
        center_h = (oh + 0.5) * reciprocal_scale_h
        if EXACT_W:
            if WIDE_W:
                # Widen before multiplying: long axes overflow int32 in the
                # exact src/dst rational (e.g. IW=32768, OW=65536). Kept behind
                # a host-side flag so normal sizes stay on int32 arithmetic.
                ow64 = ow.to(tl.int64)
                num_w64 = num_w.to(tl.int64)
                den_w64 = den_w.to(tl.int64)
                start_num_w = (2 * ow64 + 1) * num_w64 - den_w64
                end_num_w = (2 * ow64 + 1) * num_w64 + 3 * den_w64
                span_start_w = (tl.maximum(start_num_w, 0) // (2 * den_w64)).to(
                    tl.int32
                )
                span_end_w = tl.minimum(end_num_w // (2 * den_w64), IW).to(tl.int32)
            else:
                start_num_w = (2 * ow + 1) * num_w - den_w
                end_num_w = (2 * ow + 1) * num_w + 3 * den_w
                span_start_w = tl.maximum(start_num_w, 0) // (2 * den_w)
                span_end_w = tl.minimum(end_num_w // (2 * den_w), IW)
            span_size_w = span_end_w - span_start_w
        else:
            span_start_w = tl.maximum(center_w - 0.5, 0).to(tl.int32)
            span_size_w = (tl.minimum(center_w + 1.5, IW) - span_start_w).to(tl.int32)
        if EXACT_H:
            if WIDE_H:
                oh64 = oh.to(tl.int64)
                num_h64 = num_h.to(tl.int64)
                den_h64 = den_h.to(tl.int64)
                start_num_h = (2 * oh64 + 1) * num_h64 - den_h64
                end_num_h = (2 * oh64 + 1) * num_h64 + 3 * den_h64
                span_start_h = (tl.maximum(start_num_h, 0) // (2 * den_h64)).to(
                    tl.int32
                )
                span_end_h = tl.minimum(end_num_h // (2 * den_h64), IH).to(tl.int32)
            else:
                start_num_h = (2 * oh + 1) * num_h - den_h
                end_num_h = (2 * oh + 1) * num_h + 3 * den_h
                span_start_h = tl.maximum(start_num_h, 0) // (2 * den_h)
                span_end_h = tl.minimum(end_num_h // (2 * den_h), IH)
            span_size_h = span_end_h - span_start_h
        else:
            span_start_h = tl.maximum(center_h - 0.5, 0).to(tl.int32)
            span_size_h = (tl.minimum(center_h + 1.5, IH) - span_start_h).to(tl.int32)
        start_minus_center_w = span_start_w - center_w
        start_minus_center_h = span_start_h - center_h

        wy0 = 1.0 - tl.abs(start_minus_center_h + 0.5)
        wy1 = 1.0 - tl.abs(start_minus_center_h + 1.5)
        weight_y0 = tl.where(0 < span_size_h, tl.maximum(wy0, 0), 0)
        weight_y1 = tl.where(1 < span_size_h, tl.maximum(wy1, 0), 0)
        weight_y_total = weight_y0 + weight_y1
        weight_y_total = tl.where(weight_y_total != 0, weight_y_total, 1)
        weight_y0 = weight_y0 / weight_y_total
        weight_y1 = weight_y1 / weight_y_total

        wx0 = 1.0 - tl.abs(start_minus_center_w + 0.5)
        wx1 = 1.0 - tl.abs(start_minus_center_w + 1.5)
        weight_x0 = tl.where(0 < span_size_w, tl.maximum(wx0, 0), 0)
        weight_x1 = tl.where(1 < span_size_w, tl.maximum(wx1, 0), 0)
        weight_x_total = weight_x0 + weight_x1
        weight_x_total = tl.where(weight_x_total != 0, weight_x_total, 1)
        weight_x0 = weight_x0 / weight_x_total
        weight_x1 = weight_x1 / weight_x_total

        # Gate the load by the support window as well as the image bounds:
        # 0 * NaN/Inf is still NaN/Inf, so out-of-support non-finite values
        # must never enter the accumulator.
        mask_y0 = (span_start_h[:, None] + 0 < IH) & (0 < span_size_h[:, None])
        mask_y1 = (span_start_h[:, None] + 1 < IH) & (1 < span_size_h[:, None])
        mask_x0 = (span_start_w[None, :] + 0 < IW) & (0 < span_size_w[None, :])
        mask_x1 = (span_start_w[None, :] + 1 < IW) & (1 < span_size_w[None, :])

        # 2D traversal of (n, c) and output tiles equals 1D plane traversal; merging loops reduces nesting and
        # multiplication.
        for plane in range(0, N * C, 1):
            offset_base = (plane * IH + span_start_h[:, None]) * IW + span_start_w[
                None, :
            ]

            data00 = tl.load(
                ptr_i + (offset_base + 0 * IW + 0),
                mask=(mask_y0 & mask_x0),
                other=0,
            ).to(tl.float32)
            data01 = tl.load(
                ptr_i + (offset_base + 0 * IW + 1),
                mask=(mask_y0 & mask_x1),
                other=0,
            ).to(tl.float32)
            data10 = tl.load(
                ptr_i + (offset_base + 1 * IW + 0),
                mask=(mask_y1 & mask_x0),
                other=0,
            ).to(tl.float32)
            data11 = tl.load(
                ptr_i + (offset_base + 1 * IW + 1),
                mask=(mask_y1 & mask_x1),
                other=0,
            ).to(tl.float32)

            row0 = data00 * weight_x0[None, :] + data01 * weight_x1[None, :]
            row1 = data10 * weight_x0[None, :] + data11 * weight_x1[None, :]
            result = row0 * weight_y0[:, None] + row1 * weight_y1[:, None]

            offset_o = (plane * OH + oh[:, None]) * OW + ow[None, :]
            tl.store(ptr_o + offset_o, result.to(ptr_o.dtype.element_ty), mask=out_mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "C",
        "OH",
        "OW",
        "IH",
        "IW",
        "reciprocal_scale_h",
        "reciprocal_scale_w",
        "num_h",
        "den_h",
        "num_w",
        "den_w",
        "support_h",
        "support_w",
        "invscale_h",
        "invscale_w",
        "interpolate_h",
        "interpolate_w",
        "num_tiles_x",
        "num_tiles",
    ]
)
def _upsample_bilinear2d_aa_general_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OH,
    OW,
    IH,
    IW,
    reciprocal_scale_h,
    reciprocal_scale_w,
    num_h,
    den_h,
    num_w,
    den_w,
    support_h,
    support_w,
    invscale_h,
    invscale_w,
    interpolate_h,
    interpolate_w,
    num_tiles_x,
    num_tiles,
    EXACT_H: tl.constexpr,
    EXACT_W: tl.constexpr,
    WIDE_H: tl.constexpr,
    WIDE_W: tl.constexpr,
    DOWN_H: tl.constexpr,
    DOWN_W: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_SIZE_X: tl.constexpr,
    BLOCK_SIZE_Y: tl.constexpr,
):
    pid = tl.program_id(0)
    range_x = tl.arange(0, BLOCK_SIZE_X)
    range_y = tl.arange(0, BLOCK_SIZE_Y)

    # Each program strides over several output tiles; tile count does not grow with output size.
    for tile_id in tl.range(pid, num_tiles, NUM_PROGRAMS):
        tile_y = tile_id // num_tiles_x
        tile_x = tile_id % num_tiles_x
        oh = tile_y * BLOCK_SIZE_Y + range_y
        ow = tile_x * BLOCK_SIZE_X + range_x
        out_mask = (oh[:, None] < OH) & (ow[None, :] < OW)

        # Antialiased bilinear, general support window (at least one axis is downsampled).
        center_w = (ow + 0.5) * reciprocal_scale_w
        center_h = (oh + 0.5) * reciprocal_scale_h
        if EXACT_W:
            if WIDE_W:
                ow64 = ow.to(tl.int64)
                num_w64 = num_w.to(tl.int64)
                den_w64 = den_w.to(tl.int64)
                if DOWN_W:
                    start_num_w = (2 * ow64 - 1) * num_w64 + den_w64
                    end_num_w = (2 * ow64 + 3) * num_w64 + den_w64
                else:
                    start_num_w = (2 * ow64 + 1) * num_w64 - den_w64
                    end_num_w = (2 * ow64 + 1) * num_w64 + 3 * den_w64
                span_start_w = (tl.maximum(start_num_w, 0) // (2 * den_w64)).to(
                    tl.int32
                )
                span_end_w = tl.minimum(end_num_w // (2 * den_w64), IW).to(tl.int32)
            else:
                if DOWN_W:
                    start_num_w = (2 * ow - 1) * num_w + den_w
                    end_num_w = (2 * ow + 3) * num_w + den_w
                else:
                    start_num_w = (2 * ow + 1) * num_w - den_w
                    end_num_w = (2 * ow + 1) * num_w + 3 * den_w
                span_start_w = tl.maximum(start_num_w, 0) // (2 * den_w)
                span_end_w = tl.minimum(end_num_w // (2 * den_w), IW)
            span_size_w = span_end_w - span_start_w
        else:
            span_start_w = tl.maximum(center_w - support_w + 0.5, 0).to(tl.int32)
            span_size_w = (
                tl.minimum(center_w + support_w + 0.5, IW) - span_start_w
            ).to(tl.int32)
        if EXACT_H:
            if WIDE_H:
                oh64 = oh.to(tl.int64)
                num_h64 = num_h.to(tl.int64)
                den_h64 = den_h.to(tl.int64)
                if DOWN_H:
                    start_num_h = (2 * oh64 - 1) * num_h64 + den_h64
                    end_num_h = (2 * oh64 + 3) * num_h64 + den_h64
                else:
                    start_num_h = (2 * oh64 + 1) * num_h64 - den_h64
                    end_num_h = (2 * oh64 + 1) * num_h64 + 3 * den_h64
                span_start_h = (tl.maximum(start_num_h, 0) // (2 * den_h64)).to(
                    tl.int32
                )
                span_end_h = tl.minimum(end_num_h // (2 * den_h64), IH).to(tl.int32)
            else:
                if DOWN_H:
                    start_num_h = (2 * oh - 1) * num_h + den_h
                    end_num_h = (2 * oh + 3) * num_h + den_h
                else:
                    start_num_h = (2 * oh + 1) * num_h - den_h
                    end_num_h = (2 * oh + 1) * num_h + 3 * den_h
                span_start_h = tl.maximum(start_num_h, 0) // (2 * den_h)
                span_end_h = tl.minimum(end_num_h // (2 * den_h), IH)
            span_size_h = span_end_h - span_start_h
        else:
            span_start_h = tl.maximum(center_h - support_h + 0.5, 0).to(tl.int32)
            span_size_h = (
                tl.minimum(center_h + support_h + 0.5, IH) - span_start_h
            ).to(tl.int32)
        start_minus_center_w = span_start_w - center_w
        start_minus_center_h = span_start_h - center_h

        for plane in range(0, N * C, 1):
            offset_base = (plane * IH + span_start_h[:, None]) * IW + span_start_w[
                None, :
            ]
            weight_y_total = tl.zeros((BLOCK_SIZE_Y,), dtype=tl.float32)
            result = tl.zeros((BLOCK_SIZE_Y, BLOCK_SIZE_X), dtype=tl.float32)

            for y in range(0, interpolate_h, 1):
                wy = tl.maximum(
                    1.0 - tl.abs((y + start_minus_center_h + 0.5) * invscale_h), 0.0
                )
                weight_y = tl.where(y < span_size_h, wy, 0.0)
                weight_y_total += weight_y
                weight_x_total = tl.zeros((BLOCK_SIZE_X,), dtype=tl.float32)
                buffer = tl.zeros((BLOCK_SIZE_Y, BLOCK_SIZE_X), dtype=tl.float32)
                mask_y = span_start_h[:, None] + y < IH

                for x in range(0, interpolate_w, 1):
                    wx = tl.maximum(
                        1.0 - tl.abs((x + start_minus_center_w + 0.5) * invscale_w),
                        0.0,
                    )
                    weight_x = tl.where(x < span_size_w, wx, 0.0)
                    weight_x_total += weight_x
                    data = tl.load(
                        ptr_i + (offset_base + y * IW + x),
                        mask=(
                            mask_y
                            & (y < span_size_h[:, None])
                            & (span_start_w[None, :] + x < IW)
                            & (x < span_size_w[None, :])
                            & out_mask
                        ),
                        other=0,
                    ).to(tl.float32)
                    buffer += data * weight_x[None, :]

                weight_x_total = tl.where(weight_x_total != 0, weight_x_total, 1.0)
                result += (buffer / weight_x_total[None, :]) * weight_y[:, None]

            weight_y_total = tl.where(weight_y_total != 0, weight_y_total, 1.0)
            result /= weight_y_total[:, None]
            offset_o = (plane * OH + oh[:, None]) * OW + ow[None, :]
            tl.store(ptr_o + offset_o, result.to(ptr_o.dtype.element_ty), mask=out_mask)


def _bilinear_aa_scale_params(src_size, dst_size, align_corners, scale):
    if align_corners:
        if dst_size > 1:
            return (src_size - 1) / (dst_size - 1), src_size - 1, dst_size - 1, True
        return 0.0, 0, 1, True
    if scale is not None and scale > 0:
        return 1.0 / scale, 0, 1, False
    return src_size / dst_size, src_size, dst_size, True


def _needs_wide_index(dst_size, num, den):
    """int32 is enough unless the exact src/dst numerator can exceed INT32_MAX."""
    return (2 * dst_size + 3) * num + 3 * den > 2147483647


def upsample_bilinear2d_aa(
    input: torch.Tensor,
    output_size: Tuple[int],
    align_corners: bool = False,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
):
    logger.debug("GEMS_ENFLAME_GCU400 UPSAMPLE_BILINEAR2D_AA")
    assert input.device.type == device.name
    assert input.ndim == 4, "The ndim of input must be 4"
    assert len(output_size) == 2, "The len of output_size must be 2"

    OH, OW = output_size
    N, C, IH, IW = input.shape

    output = torch.empty((N, C, OH, OW), device=input.device, dtype=input.dtype)
    if output.numel() == 0:
        return output

    input = input.contiguous()
    reciprocal_scale_h, num_h, den_h, exact_h = _bilinear_aa_scale_params(
        IH, OH, align_corners, scales_h
    )
    reciprocal_scale_w, num_w, den_w, exact_w = _bilinear_aa_scale_params(
        IW, OW, align_corners, scales_w
    )
    reciprocal_scale_h = float(reciprocal_scale_h)
    reciprocal_scale_w = float(reciprocal_scale_w)
    wide_h = exact_h and _needs_wide_index(OH, num_h, den_h)
    wide_w = exact_w and _needs_wide_index(OW, num_w, den_w)

    num_tiles_x = triton.cdiv(OW, BLOCK_X)
    num_tiles_y = triton.cdiv(OH, BLOCK_Y)
    num_tiles = num_tiles_x * num_tiles_y
    num_programs = min(GCU_NUM_PROGRAMS, num_tiles)

    with torch_device_fn.device(input.device):
        if reciprocal_scale_h >= 1.0 or reciprocal_scale_w >= 1.0:
            support_h = reciprocal_scale_h if reciprocal_scale_h >= 1.0 else 1.0
            support_w = reciprocal_scale_w if reciprocal_scale_w >= 1.0 else 1.0
            invscale_h = 1.0 / reciprocal_scale_h if reciprocal_scale_h >= 1.0 else 1.0
            invscale_w = 1.0 / reciprocal_scale_w if reciprocal_scale_w >= 1.0 else 1.0
            interpolate_h = int(math.ceil(2.0 * support_h)) + 1
            interpolate_w = int(math.ceil(2.0 * support_w)) + 1
            _upsample_bilinear2d_aa_general_kernel[(num_programs,)](
                output,
                input,
                N,
                C,
                OH,
                OW,
                IH,
                IW,
                reciprocal_scale_h,
                reciprocal_scale_w,
                num_h,
                den_h,
                num_w,
                den_w,
                support_h,
                support_w,
                invscale_h,
                invscale_w,
                interpolate_h,
                interpolate_w,
                num_tiles_x,
                num_tiles,
                EXACT_H=exact_h,
                EXACT_W=exact_w,
                WIDE_H=wide_h,
                WIDE_W=wide_w,
                DOWN_H=reciprocal_scale_h >= 1.0,
                DOWN_W=reciprocal_scale_w >= 1.0,
                NUM_PROGRAMS=num_programs,
                BLOCK_SIZE_X=BLOCK_X,
                BLOCK_SIZE_Y=BLOCK_Y,
                num_warps=4,
            )
        else:
            _upsample_bilinear2d_aa_kernel[(num_programs,)](
                output,
                input,
                N,
                C,
                OH,
                OW,
                IH,
                IW,
                reciprocal_scale_h,
                reciprocal_scale_w,
                num_h,
                den_h,
                num_w,
                den_w,
                num_tiles_x,
                num_tiles,
                EXACT_H=exact_h,
                EXACT_W=exact_w,
                WIDE_H=wide_h,
                WIDE_W=wide_w,
                NUM_PROGRAMS=num_programs,
                BLOCK_SIZE_X=BLOCK_X,
                BLOCK_SIZE_Y=BLOCK_Y,
                num_warps=4,
            )
    return output


def _upsample_bilinear2d_aa(
    input: torch.Tensor,
    output_size: Tuple[int],
    align_corners: bool = False,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
):
    warnings.warn(
        "_upsample_bilinear2d_aa is deprecated "
        "and will be removed in a future release; "
        "use upsample_bilinear2d_aa instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return upsample_bilinear2d_aa(input, output_size, align_corners, scales_h, scales_w)
