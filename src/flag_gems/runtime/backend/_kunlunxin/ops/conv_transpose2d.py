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

# kunlunxin (XPU) conv_transpose2d.
#
# The vendor launch-table binding shell previously used here does not write its
# output on this runtime (the result tensor kept uninitialized memory), and the
# generic Triton implementation miscomputes on XPU.  The override therefore
# computes the transposed convolution with a self-contained gather kernel that
# follows the vendor conv2d pattern: one program per (pixel block, n * cout)
# plane, a single flat BLOCK-wide fp32 accumulator, clamped in-bounds addresses
# with an arithmetic validity mask (masked XPU loads can return live memory for
# masked lanes), and a plain linear store mask.  BLOCK is capped at 64 because
# larger vector tiles trip TritonXPUUnrollControl in this kernel.
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK = 64


@libentry()
@triton.jit
def _conv_transpose2d_kernel(
    x,
    w,
    b,
    y,
    hin,
    win,
    cout,
    hout,
    wout,
    ph,
    pw,
    xsn,
    xsc,
    xsh,
    xsw,
    wsi,
    wso,
    wsh,
    wsw,
    ysn,
    ysc,
    ysh,
    ysw,
    cpg,
    opg,
    HAS_BIAS: tl.constexpr,
    CPG: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    DILH: tl.constexpr,
    DILW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_nc = tl.program_id(1)
    ni = pid_nc // cout
    oc = pid_nc % cout
    group = oc // opg
    oc_local = oc - group * opg
    plane = hout * wout
    m = pid_p * BLOCK + tl.arange(0, BLOCK)
    m_ok = m < plane
    m_safe = tl.where(m_ok, m, 0)
    oh = m_safe // wout
    ow = m_safe % wout
    acc = tl.zeros((BLOCK,), tl.float32)
    x_base = x + ni * xsn + group * cpg * xsc
    w_base = w + (group * cpg) * wsi + oc_local * wso
    for r in range(KH):
        ih_num = oh + ph - r * DILH
        if SH == 1:
            ih = ih_num
            vh = (ih >= 0) & (ih < hin)
        else:
            ih = ih_num // SH
            vh = (ih_num >= 0) & (ih_num % SH == 0) & (ih < hin)
        for s in range(KW):
            iw_num = ow + pw - s * DILW
            if SW == 1:
                iw = iw_num
                vw = (iw >= 0) & (iw < win)
            else:
                iw = iw_num // SW
                vw = (iw_num >= 0) & (iw_num % SW == 0) & (iw < win)
            valid = m_ok & vh & vw
            s_ih = tl.where(valid, ih, 0)
            s_iw = tl.where(valid, iw, 0)
            vm = valid.to(tl.float32)
            xp = x_base + s_ih * xsh + s_iw * xsw
            wp = w_base + r * wsh + s * wsw
            for ci in range(CPG):
                xv = tl.load(xp + ci * xsc).to(tl.float32)
                wv = tl.load(wp + ci * wsi).to(tl.float32)
                acc += xv * wv * vm
    if HAS_BIAS:
        acc += tl.load(b + oc).to(tl.float32)
    yp = y + ni * ysn + oc * ysc + oh * ysh + ow * ysw
    tl.store(yp, acc.to(y.dtype.element_ty), mask=m_ok)


def conv_transpose2d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    logger.debug("GEMS_KUNLUNXIN CONV_TRANSPOSE2D")

    from flag_gems.ops.conv_transpose2d import (
        _unsupported_conv_transpose2d,
        _validate_conv_transpose2d_args,
    )

    def _pair2(v):
        # the aten schema may pass int[N] args as lists; accept ints, length-1
        # and length-2 sequences, reject longer ones like the generic _pair
        if isinstance(v, (list, tuple)):
            if len(v) == 1:
                return int(v[0]), int(v[0])
            if len(v) != 2:
                raise RuntimeError("expected a single int or a pair of ints")
            return int(v[0]), int(v[1])
        return v, v

    stride_h, stride_w = _pair2(stride)
    padding_h, padding_w = _pair2(padding)
    output_padding_h, output_padding_w = _pair2(output_padding)
    dilation_h, dilation_w = _pair2(dilation)

    input_was_unbatched = input.dim() == 3
    if input_was_unbatched:
        input = input.unsqueeze(0)

    if not input.is_contiguous():
        input = input.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    if not _validate_conv_transpose2d_args(
        input,
        weight,
        bias,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        groups,
        dilation_h,
        dilation_w,
    ):
        _unsupported_conv_transpose2d(
            input,
            weight,
            bias,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w,
            groups,
            dilation_h,
            dilation_w,
        )

    n, cin, h, w = input.shape
    _, out_c_per_group, kh, kw = weight.shape
    cout = out_c_per_group * groups
    cpg = cin // groups
    out_h = (
        (h - 1) * stride_h
        - 2 * padding_h
        + dilation_h * (kh - 1)
        + output_padding_h
        + 1
    )
    out_w = (
        (w - 1) * stride_w
        - 2 * padding_w
        + dilation_w * (kw - 1)
        + output_padding_w
        + 1
    )
    out = torch.empty((n, cout, out_h, out_w), dtype=input.dtype, device=input.device)
    if out.numel() > 0:
        grid = (triton.cdiv(out_h * out_w, _BLOCK), n * cout)
        with torch_device_fn.device(input.device):
            _conv_transpose2d_kernel[grid](
                input,
                weight,
                bias if bias is not None else input,
                out,
                h,
                w,
                cout,
                out_h,
                out_w,
                padding_h,
                padding_w,
                input.stride(0),
                input.stride(1),
                input.stride(2),
                input.stride(3),
                weight.stride(0),
                weight.stride(1),
                weight.stride(2),
                weight.stride(3),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                cpg,
                out_c_per_group,
                HAS_BIAS=bias is not None,
                CPG=cpg,
                KH=kh,
                KW=kw,
                SH=stride_h,
                SW=stride_w,
                DILH=dilation_h,
                DILW=dilation_w,
                BLOCK=_BLOCK,
            )
    if input_was_unbatched:
        out = out.squeeze(0)
    return out
