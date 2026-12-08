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
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.convolution_overrideable import _convolution_overrideable_impl, _pair
from flag_gems.utils import libentry

from ._convolution_stride2_phase import _conv2d_stride2_phase
from .cudnn_convolution import _flat_conv2d, _prep_weight, cudnn_convolution

logger = logging.getLogger(__name__)

# Ascend flattens the launch grid into the uint16 coreDim of rtKernelLaunch.
_MAX_CORE_DIM = 65535


@libentry()
@triton.jit(
    do_not_specialize=[
        "first_column",
        "first_row",
        "IH",
        "IW",
        "OH",
        "OW",
        "CI",
        "CO",
        "G",
        "KH",
        "KW",
        "SH",
        "SW",
        "PH",
        "PW",
        "DH",
        "DW",
        "input_n",
        "input_c",
        "input_h",
        "input_w",
        "weight_n",
        "weight_c",
        "weight_h",
        "weight_w",
        "BS",
    ]
)
def _conv_row_kernel(
    X,
    W,
    B,
    Y,
    first_column,
    first_row,
    IH,
    IW,
    OH,
    OW,
    CI,
    CO,
    G,
    KH,
    KW,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    input_n,
    input_c,
    input_h,
    input_w,
    weight_n,
    weight_c,
    weight_h,
    weight_w,
    BS,
    TRANSPOSED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BW: tl.constexpr,
    BC: tl.constexpr,
):
    XS = (input_n, input_c, input_h, input_w)
    WS = (weight_n, weight_c, weight_h, weight_w)
    # One program owns adjacent output columns for a single (n, oc, oh).
    ox = (first_column + tl.program_id(0)) * BW + tl.arange(0, BW)
    row = (first_row + tl.program_id(1)).to(tl.int64)
    oy = row % OH
    oc = (row // OH) % CO
    batch = row // (OH * CO)
    group = oc // (CO // G)
    result = tl.full((BW,), 0, tl.float32)
    for tile in range(tl.cdiv(CI, BC)):
        c = tile.to(tl.int64) * BC + tl.arange(0, BC)
        acc = tl.full((BC, BW), 0, tl.float32)
        for tap in range(KH * KW):
            ky, kx = tap // KW, tap % KW
            if TRANSPOSED:
                hy = oy + PH - ky * DH
                hx = ox + PW - kx * DW
                valid = (hy >= 0) & (hx >= 0) & (hy % SH == 0) & (hx % SW == 0)
                iy, ix = hy // SH, hx // SW
                woff = (group * CI + c) * WS[0] + (oc % (CO // G)) * WS[1]
            else:
                iy = oy * SH - PH + ky * DH
                ix = ox * SW - PW + kx * DW
                valid = (iy >= 0) & (ix >= 0)
                woff = oc * WS[0] + c * WS[1]
            valid = valid & (iy < IH) & (ix < IW)
            xoff = (batch * XS[0] + (group * CI + c) * XS[1])[:, None]
            xoff += (iy * XS[2] + ix * XS[3])[None, :]
            x = tl.load(X + xoff, (c < CI)[:, None] & valid[None, :], other=0)
            w = tl.load(W + woff + ky * WS[2] + kx * WS[3], c < CI, other=0)
            acc += x.to(tl.float32) * w.to(tl.float32)[:, None]
        result += tl.sum(acc, axis=0)
    if HAS_BIAS:
        result += tl.load(B + oc * BS).to(tl.float32)
    tl.store(Y + row * OW + ox, result, ox < OW)


# Four spatial rows share each filter tile. Keep the width at the Cube
# minimum even when the output row has fewer than 16 columns.
_CUBE_ROWS = 4
_CUBE_COLS = 16


@libentry()
@triton.jit(do_not_specialize=["IH", "IW", "OH", "OW", "CO", "PH", "PW", "BIAS_STRIDE"])
def _conv2d_stride2_cube(
    X,
    W,
    B,
    Y,
    IH,
    IW,
    OH,
    OW,
    CI: tl.constexpr,
    CO,
    PH,
    PW,
    BR: tl.constexpr,
    BW: tl.constexpr,
    BO: tl.constexpr,
    BIAS_STRIDE,
    HAS_BIAS: tl.constexpr,
):
    # Keep the column address program-relative for the unrolled tile.
    ox = tl.program_id(0) * BW + tl.arange(0, BW)
    oy = tl.program_id(1) * BR + tl.arange(0, BR)
    batch = tl.program_id(2)
    oc, c = tl.arange(0, BO), tl.arange(0, CI)
    src = X + batch * CI * IH * IW + c[:, None, None] * IH * IW
    acc = tl.full((BO, BR * BW), 0, tl.float32)
    for tap in tl.range(9, loop_unroll_factor=9):
        iy = (oy * 2 - PH + tap // 3)[None, :, None]
        ix = (ox * 2 - PW + tap % 3)[None, None, :]
        patch = tl.load(
            src + iy * IW + ix,
            (iy >= 0) & (iy < IH) & (ix >= 0) & (ix < IW),
            other=0,
        )
        # The packed filter is [tap, input channel, output channel].
        woff = (tap * CI + c[None, :]) * CO + oc[:, None]
        filt = tl.load(W + woff, oc[:, None] < CO, other=0)
        acc = tl.dot(filt, patch.reshape((CI, BR * BW)), acc, input_precision="ieee")
    if HAS_BIAS:
        bias = tl.load(B + oc * BIAS_STRIDE, oc < CO, other=0).to(tl.float32)
        acc = acc + bias[:, None]
    dest = Y + ((batch * CO + oc[:, None, None]) * OH + oy[None, :, None]) * OW
    mask = (
        (oc[:, None, None] < CO) & (oy[None, :, None] < OH) & (ox[None, None, :] < OW)
    )
    tl.store(dest + ox[None, None, :], acc.reshape((BO, BR, BW)), mask)


def convolution_overrideable(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    logger.debug("GEMS_ASCEND CONVOLUTION_OVERRIDEABLE")
    if (
        input.ndim != 4
        or weight.ndim != 4
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _convolution_overrideable_impl(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    oph, opw = _pair(output_padding)
    n, channels, ih, iw = input.shape
    kh, kw = weight.shape[-2:]
    if (
        min(sh, sw, dh, dw, kh, kw, groups, channels, ih, iw, *weight.shape[:2]) < 1
        or min(ph, pw) < 0
    ):
        raise ValueError("invalid convolution dimensions or spatial parameters")
    ci = channels // groups
    if transposed:
        co = weight.shape[1] * groups
        if (
            channels != weight.shape[0]
            or channels % groups
            or min(oph, opw) < 0
            or oph >= max(sh, dh)
            or opw >= max(sw, dw)
        ):
            raise ValueError(
                "invalid transposed convolution channels or output padding"
            )
        oh = (ih - 1) * sh - 2 * ph + (kh - 1) * dh + oph + 1
        ow = (iw - 1) * sw - 2 * pw + (kw - 1) * dw + opw + 1
    else:
        co = weight.shape[0]
        if channels != groups * weight.shape[1] or co % groups:
            raise ValueError("incompatible convolution channels or groups")
        oh = (ih + 2 * ph - (kh - 1) * dh - 1) // sh + 1
        ow = (iw + 2 * pw - (kw - 1) * dw - 1) // sw + 1
    if min(oh, ow) < 1:
        raise ValueError("convolution output has nonpositive spatial size")
    if weight.device != input.device or weight.dtype != input.dtype:
        raise ValueError("input and weight must share device and dtype")
    if bias is not None and (
        bias.shape != (co,) or bias.dtype != input.dtype or bias.device != input.device
    ):
        raise ValueError("invalid convolution bias")
    if (
        not transposed
        and bias is None
        and groups == 1
        and sh == sw
        and (dh, dw) == (1, 1)
        and (ph, pw) == (kh // 2, kw // 2)
        and input.is_contiguous()
        and weight.is_contiguous()
    ):
        bitcode = os.getenv("FLAGGEMS_ASCEND_LOAD3D_BITCODE")
        if bitcode:
            from ._convolution_load3d import convolution_load3d

            output = convolution_load3d(input, weight, sh, bitcode)
            if output is not None:
                return output
    if (
        n
        and not transposed
        and groups == 1
        and (kh, kw, sh, sw, dh, dw) == (3, 3, 2, 2, 1, 1)
        and ci in (16, 32)
        and 16 <= co <= 32
        and _CUBE_COLS // 2 < ow <= _CUBE_COLS
        and input.is_contiguous()
        and weight.is_contiguous()
        and n * triton.cdiv(oh, _CUBE_ROWS) <= _MAX_CORE_DIM
    ):
        # The phase layout pays for extra setup only in the measured dense region.
        if (
            bias is None
            and input.dtype in (torch.float16, torch.bfloat16)
            and (ph, pw) == (1, 1)
            and (ci, co) == (32, 24)
            and 1 <= n <= 32
            and 16 <= ih <= 32
            and ih % 2 == 0
            and iw % 2 == 0
        ):
            return _conv2d_stride2_phase(input, weight)
        packed = _prep_weight(weight, weight.dtype)
        output = torch.empty((n, co, oh, ow), device=input.device, dtype=input.dtype)
        _conv2d_stride2_cube[(1, triton.cdiv(oh, _CUBE_ROWS), n)](
            input,
            packed,
            bias if bias is not None else input,
            output,
            ih,
            iw,
            oh,
            ow,
            ci,
            co,
            ph,
            pw,
            _CUBE_ROWS,
            _CUBE_COLS,
            triton.next_power_of_2(co),
            bias.stride(0) if bias is not None else 0,
            bias is not None,
            num_warps=4,
        )
        return output
    # A short symmetric halo can keep the physical row pitch at 32 elements
    # as long as the interior and both halo columns fit. The extra columns
    # are bounded to the range where _flat_conv2d chooses aligned packing.
    aligned_small_halo = 16 <= ih <= 32 and 0 < 32 - (iw + 2) <= 8 and iw % 2 == 0
    compact_small_halo = ih in (16, 24, 32) and iw in (16, 32)
    if (
        1 <= n <= 32
        and not transposed
        and bias is None
        and groups == 1
        and (kh, kw, sh, sw, ph, pw, dh, dw) == (3, 3, 1, 1, 1, 1, 1, 1)
        and ci in (16, 32)
        and 16 <= co <= 32
        and (aligned_small_halo or compact_small_halo)
        and input.is_contiguous()
        and weight.is_contiguous()
    ):
        return _flat_conv2d(
            input,
            weight,
            (ph, pw),
            (sh, sw),
            (dh, dw),
            groups,
            input.dtype,
            small_halo=True,
        )
    if n and not transposed and bias is None and co // groups >= 16 and ow >= 16:
        return cudnn_convolution(
            input,
            weight.contiguous(),
            (ph, pw),
            (sh, sw),
            (dh, dw),
            groups,
            False,
            False,
            False,
        )
    output = torch.empty((n, co, oh, ow), device=input.device, dtype=input.dtype)
    if n:
        bw = min(128, triton.next_power_of_2(ow))
        bc = min(32, triton.next_power_of_2(ci))
        width_tiles = triton.cdiv(ow, bw)
        rows = n * co * oh
        columns_per_launch = min(width_tiles, _MAX_CORE_DIM)
        for first_column in range(0, width_tiles, columns_per_launch):
            columns = min(columns_per_launch, width_tiles - first_column)
            rows_per_launch = _MAX_CORE_DIM // columns
            for first_row in range(0, rows, rows_per_launch):
                grid = (columns, min(rows_per_launch, rows - first_row))
                _conv_row_kernel[grid](
                    input,
                    weight,
                    bias if bias is not None else input,
                    output,
                    first_column,
                    first_row,
                    ih,
                    iw,
                    oh,
                    ow,
                    ci,
                    co,
                    groups,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    *input.stride(),
                    *weight.stride(),
                    bias.stride(0) if bias is not None else 0,
                    transposed,
                    bias is not None,
                    bw,
                    bc,
                )
    return output


def convolution_overrideable_out(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    *,
    out,
):
    logger.debug("GEMS_ASCEND CONVOLUTION_OVERRIDEABLE_OUT")
    result = convolution_overrideable(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )
    out.copy_(result)
    return out
