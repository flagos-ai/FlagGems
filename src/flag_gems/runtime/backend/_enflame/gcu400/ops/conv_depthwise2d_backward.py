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

"""Triton implementation of the backward of the depthwise 2D convolution.

Semantics (validated against ATen's conv_depthwise2d_backward CUDA stub):
  inputs: grad_output [N, C, OH, OW], self [N, C, H, W], weight [C, 1, KH, KW]
          stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw)
  grad_input[n, c, i, j] = sum_{kh, kw valid} weight[c, kh, kw]
      * grad_output[n, c, (i + ph - kh*dh)/sh, (j + pw - kw*dw)/sw]
    over kernel taps (kh, kw) whose aligned output cell is in range.
  grad_weight[c, kh, kw] = sum_{n, oh, ow valid} grad_output[n, c, oh, ow]
      * self[n, c, oh*sh - ph + kh*dh, ow*sw - pw + kw*dw]
  grad_bias is NOT part of the ATen conv_depthwise2d_backward stub (2 outputs).

The grad_input kernel is a per-(n, c) gather over the output spatial window
that each input pixel feeds into. The grad_weight kernel is a per-(c, kh, kw)
reduction over the whole (n, oh, ow) window of the upstream gradient.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

__all__ = ["conv_depthwise2d_backward"]

# GCU400 caps grid.y and grid.z at 255. Both kernels keep a legal launch: the
# grad_input grid is fixed to at most NUM_SPC programs and grid-strides over all
# tiles, and the grad_weight grid keeps its second axis at KH*KW.
_NUM_SPC = 48


@triton.jit
def _cdw_gi_kernel(
    GO,
    W,
    GI,
    NUM_HW_TILES,
    TOTAL,
    OH: tl.constexpr,
    OW: tl.constexpr,
    H: tl.constexpr,
    W_IN: tl.constexpr,
    C: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # One flat program handles one (n, c) tile of input pixels; the flat id is
    # strided so the launch never needs a grid.y axis.
    # grad_input[n, c, i, j] = sum_{kh,kw} W[c,kh,kw] * GO[n,c,ih,ow]
    #   with ih = (i + ph - kh*dh)/sh (integer), ow = (j + pw - kw*dw)/sw.
    start = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for pid in tl.range(start, TOTAL, num_progs):
        nc = pid // NUM_HW_TILES
        tile = pid % NUM_HW_TILES
        n = nc // C
        c = nc % C

        hw = tile * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mhw = hw < H * W_IN
        i = hw // W_IN
        j = hw % W_IN

        acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        go_base = (n * C + c) * (OH * OW)
        w_base = c * KH * KW
        if (
            (SH == 1)
            and (SW == 1)
            and (DH == 1)
            and (DW == 1)
            and (OH == H)
            and (OW == W_IN)
        ):
            # Contiguous shifted load; clamp index and fold boundary into mask to skip slow masked gather.
            plane = OH * OW
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    ih = i + PH - kh
                    jw = j + PW - kw
                    okv = (ih >= 0) & (ih < OH) & (jw >= 0) & (jw < OW)
                    idx = hw + (PH - kh) * OW + (PW - kw)
                    cidx = tl.minimum(tl.maximum(idx, 0), plane - 1)
                    go = tl.load(GO + go_base + cidx, mask=mhw, other=0.0)
                    wv = tl.load(W + w_base + kh * KW + kw)
                    acc += tl.where(mhw & okv, wv * go, 0.0)
        else:
            for kh in tl.static_range(KH):
                for kw in tl.static_range(KW):
                    ih = i + PH - kh * DH
                    jw = j + PW - kw * DW
                    okh = (ih >= 0) & (ih % SH == 0) & (ih // SH < OH)
                    okw = (jw >= 0) & (jw % SW == 0) & (jw // SW < OW)
                    ok = mhw & okh & okw
                    go = tl.load(
                        GO + go_base + (ih // SH) * OW + (jw // SW),
                        mask=ok,
                        other=0.0,
                    )
                    wv = tl.load(W + w_base + kh * KW + kw)
                    acc += tl.where(ok, wv * go, 0.0)

        tl.store(
            GI + (n * C + c) * (H * W_IN) + i * W_IN + j,
            acc.to(GI.dtype.element_ty),
            mask=mhw,
        )


@triton.jit
def _cdw_gw_kernel(
    X,
    GO,
    GW,
    N,
    OH: tl.constexpr,
    OW: tl.constexpr,
    H: tl.constexpr,
    W_IN: tl.constexpr,
    C: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # One program handles one (c, kh, kw) tap and reduces over ALL (n, oh, ow).
    c = tl.program_id(0)
    ckk = tl.program_id(1)

    HW = OH * OW
    kh = ckk // KW
    kw = ckk % KW

    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for n in range(0, N):
        for h0 in range(0, HW, BLOCK_HW):
            hw = h0 + tl.arange(0, BLOCK_HW)
            mhw = hw < HW
            oh = hw // OW
            ow = hw % OW
            go = tl.load(
                GO + (n * C + c) * HW + oh * OW + ow,
                mask=mhw,
                other=0.0,
            )
            ih = oh * SH - PH + kh * DH
            iw = ow * SW - PW + kw * DW
            ok = mhw & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W_IN)
            xv = tl.load(
                X + (n * C + c) * (H * W_IN) + ih * W_IN + iw,
                mask=ok,
                other=0.0,
            )
            acc += tl.where(ok, go * xv, 0.0)
    total = tl.sum(acc, axis=0)
    tl.store(GW + c * KH * KW + kh * KW + kw, total.to(GW.dtype.element_ty))


def conv_depthwise2d_backward(grad_output, self, weight, stride, padding, dilation):
    """Backward of the depthwise 2D convolution.

    Args:
        grad_output: Upstream gradient of shape [N, C, OH, OW].
        self: Original input of shape [N, C, H, W].
        weight: Depthwise weight of shape [C, 1, KH, KW].
        stride: 2-element stride.
        padding: 2-element padding.
        dilation: 2-element dilation.

    Returns:
        (grad_input, grad_weight) with shapes [N, C, H, W] and [C, 1, KH, KW].
    """
    logger.debug("GEMS_ENFLAME_GCU400 CONV_DEPTHWISE2D_BACKWARD")
    go = grad_output.contiguous()
    x = self.contiguous()
    w = weight.contiguous()
    n, c, h, wid = x.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    kh, kw = w.shape[2], w.shape[3]
    oh = go.shape[2]
    ow = go.shape[3]

    grad_input = torch.empty_like(x)
    grad_weight = torch.empty_like(w)

    block_gi = 2048
    num_hw_tiles = triton.cdiv(h * wid, block_gi)
    total = n * c * num_hw_tiles
    grid = (min(total, _NUM_SPC),)
    _cdw_gi_kernel[grid](
        go,
        w,
        grad_input,
        num_hw_tiles,
        total,
        OH=oh,
        OW=ow,
        H=h,
        W_IN=wid,
        C=c,
        KH=kh,
        KW=kw,
        SH=sh,
        SW=sw,
        PH=ph,
        PW=pw,
        DH=dh,
        DW=dw,
        BLOCK_HW=block_gi,
        num_warps=4,
    )

    block_gw = 4096
    _cdw_gw_kernel[(c, kh * kw)](
        x,
        go,
        grad_weight,
        n,
        OH=oh,
        OW=ow,
        H=h,
        W_IN=wid,
        C=c,
        KH=kh,
        KW=kw,
        SH=sh,
        SW=sw,
        PH=ph,
        PW=pw,
        DH=dh,
        DW=dw,
        BLOCK_HW=block_gw,
        num_warps=2,
    )
    return grad_input, grad_weight
