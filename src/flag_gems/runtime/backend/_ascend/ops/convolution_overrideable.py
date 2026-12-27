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
from triton.language.extra.cann import extension as al

from flag_gems.ops.convolution_overrideable import _convolution_overrideable_impl, _pair
from flag_gems.utils import get_device_properties, libentry

logger = logging.getLogger(__name__)

# Ascend flattens the launch grid into the uint16 coreDim of rtKernelLaunch.
_MAX_CORE_DIM = 65535


@libentry()
@triton.jit(
    do_not_specialize="tiles IH IW OH OW CI CO G KH KW SH SW PH PW DH DW XN XC XH XW WN WC WH WW BS".split()
)
def _conv_row_kernel(
    X,
    W,
    B,
    Y,
    tiles,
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
    XN,
    XC,
    XH,
    XW,
    WN,
    WC,
    WH,
    WW,
    BS,
    TRANSPOSED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FLAT: tl.constexpr,
    BW: tl.constexpr,
    BC: tl.constexpr,
):
    total = tiles.to(tl.int64)
    if FLAT:
        # Pair output channels within a group to share one spatial load per tap.
        plane = OH * OW
        chunks = tl.cdiv(plane, BW)
        pairs = tl.cdiv(CO // G, 2)
        for tile in range(tl.program_id(0).to(tl.int64), total, tl.num_programs(0)):
            pair = tile // chunks
            image = pair // pairs
            oc = (image % G) * (CO // G) + (pair % pairs) * 2
            has_next = (pair % pairs) * 2 + 1 < CO // G
            pos = (tile % chunks).to(tl.int32) * BW + tl.arange(0, BW)
            y = pos // OW
            x = pos - y * OW
            a = tl.full((BW,), 0, tl.float32)
            b = tl.full((BW,), 0, tl.float32)
            taps = KH * KW
            lane = tl.arange(0, 128)
            coeffs = tl.load(
                W + oc * CI * taps + lane,
                lane < tl.where(has_next, 2, 1) * CI * taps,
                0,
            )
            for c in range(CI):
                for tap in range(taps):
                    dy = tap // KW - PH
                    dx = tap % KW - PW
                    valid = (
                        (y + dy >= 0) & (y + dy < OH) & (x + dx >= 0) & (x + dx < OW)
                    )
                    offset = (image * CI + c) * plane + dy * OW + dx
                    src = tl.load(X + offset + pos, valid, other=0).to(tl.float32)
                    wa = al.get_element(coeffs, (c * taps + tap,))
                    wb = al.get_element(coeffs, ((CI + c) * taps + tap,))
                    a += src * wa.to(tl.float32)
                    b += src * wb.to(tl.float32)
            if HAS_BIAS:
                a += tl.load(B + oc * BS).to(tl.float32)
                b += tl.load(B + (oc + 1) * BS, has_next, 0).to(tl.float32)
            dest = Y + (image // G * CO + oc) * plane
            tl.store(dest + pos, a, pos < plane)
            if has_next:
                tl.store(dest + plane + pos, b, pos < plane)
    else:
        width_tiles = tl.cdiv(OW, BW)
        for tile in range(tl.program_id(0).to(tl.int64), total, tl.num_programs(0)):
            ox = (tile % width_tiles).to(tl.int32) * BW + tl.arange(0, BW)
            row = tile // width_tiles
            oy = (row % OH).to(tl.int32)
            oc = (row // OH % CO).to(tl.int32)
            batch = row // OH // CO
            group = oc // (CO // G)
            result = tl.full((BW,), 0, tl.float32)
            for channel_tile in range(tl.cdiv(CI, BC)):
                c = channel_tile * BC + tl.arange(0, BC)
                acc = tl.full((BC, BW), 0, tl.float32)
                for tap in range(KH * KW):
                    ky, kx = tap // KW, tap % KW
                    if TRANSPOSED:
                        hy = oy + PH - ky * DH
                        hx = ox + PW - kx * DW
                        valid = (hy >= 0) & (hx >= 0) & (hy % SH == 0) & (hx % SW == 0)
                        iy, ix = hy // SH, hx // SW
                        woff = (group * CI + c.to(tl.int64)) * WN + (oc % (CO // G)).to(
                            tl.int64
                        ) * WC
                    else:
                        iy = oy * SH - PH + ky * DH
                        ix = ox * SW - PW + kx * DW
                        valid = (iy >= 0) & (ix >= 0)
                        woff = oc.to(tl.int64) * WN + c.to(tl.int64) * WC
                    valid = valid & (iy < IH) & (ix < IW)
                    xoff = (batch * XN + (group * CI + c.to(tl.int64)) * XC)[:, None]
                    xoff += (iy.to(tl.int64) * XH + ix.to(tl.int64) * XW)[None, :]
                    x = tl.load(X + xoff, (c < CI)[:, None] & valid[None, :], other=0)
                    w = tl.load(
                        W + woff + ky.to(tl.int64) * WH + kx.to(tl.int64) * WW,
                        c < CI,
                        other=0,
                    )
                    acc += x.to(tl.float32) * w.to(tl.float32)[:, None]
                result += tl.sum(acc, axis=0)
            if HAS_BIAS:
                result += tl.load(B + oc.to(tl.int64) * BS).to(tl.float32)
            tl.store(Y + row * OW + ox, result, ox < OW)


def convolution_overrideable(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    """Compute convolution or transposed convolution with runtime geometry."""
    logger.debug("GEMS_ASCEND CONVOLUTION_OVERRIDEABLE")
    params = stride, padding, dilation, transposed, output_padding, groups
    return _convolution(input, weight, bias, params, out=None)


def _convolution(input, weight, bias, params, *, out):
    if (
        input.ndim != 4
        or weight.ndim != 4
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _convolution_overrideable_impl(input, weight, bias, *params)
    stride, padding, dilation, transposed, output_padding, groups = params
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
        bad = (
            channels != weight.shape[0]
            or channels % groups
            or min(oph, opw) < 0
            or oph >= max(sh, dh)
            or opw >= max(sw, dw)
        )
        if bad:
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
    shape = (n, co, oh, ow)
    if not n:
        return input.new_empty(shape)
    with torch.npu.device(input.device):
        properties = get_device_properties(input.device.index)
        # When one channel slice fits in a 32-byte transfer, avoid padding
        # both axes to a Cube tile. Cache up to 64 coefficients per filter.
        step = input.stride(-1)
        dense = not transposed and sh == sw and dh == dw == 1 and weight.is_contiguous()
        flat = (
            dense
            and sh == 1
            and kh == 2 * ph + 1
            and kw == 2 * pw + 1
            and input.is_contiguous()
            and ci * (co // groups) * input.element_size() <= 32
            and ci * kh * kw <= 64
            and ih * iw <= 0x3FFFFFFF
        )
        if (
            dense
            and not flat
            # Both targets use the dav-c220-cube ISA and the same L0/L1 limits.
            and properties.name in ("Ascend910B3", "Ascend910B4-1")
            and groups == 1
            and kh == kw
            and (ph, pw) == (kh // 2, kw // 2)
            and step > 0
            and input.stride()
            == (channels * ih * iw * step, ih * iw * step, iw * step, step)
        ):
            from ._convolution_load3d import convolution_load3d

            output = convolution_load3d(input, weight, sh, shape, properties, bias, out)
            if output is not None:
                return output
        output = input.new_empty(shape)
        if flat:
            bw, bc = 4096, 1
            tiles = n * groups * triton.cdiv(co // groups, 2) * triton.cdiv(oh * ow, bw)
        else:
            bw = min(128, triton.next_power_of_2(ow))
            # Bound the live FP32 accumulators, int64 offsets and masks in UB.
            bc = min(32, 1024 // bw, triton.next_power_of_2(ci))
            tiles = n * co * oh * triton.cdiv(ow, bw)
        programs = min(tiles, properties.vector_core_num, _MAX_CORE_DIM)
        _conv_row_kernel[(programs,)](
            input,
            weight,
            bias if bias is not None else input,
            output,
            tiles,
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
            flat,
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
    """Write the convolution result into the existing output tensor."""
    logger.debug("GEMS_ASCEND CONVOLUTION_OVERRIDEABLE_OUT")
    params = stride, padding, dilation, transposed, output_padding, groups
    result = _convolution(input, weight, bias, params, out=out)
    if result is not out:
        out.copy_(result)
    return out
