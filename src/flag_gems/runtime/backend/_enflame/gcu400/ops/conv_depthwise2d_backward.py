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
import math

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


@triton.jit
def _cdw_fused_tap(
    GO,
    q,
    g_base,
    wv,
    x,
    gi,
    acc,
    a,
    b,
    ckh,
    ckw,
    mq,
    OH: tl.constexpr,
    OW: tl.constexpr,
    FULL: tl.constexpr,
):
    oh_ = a + ckh
    ow_ = b + ckw
    ok = (oh_ >= 0) & (oh_ < OH) & (ow_ >= 0) & (ow_ < OW)
    if not FULL:
        ok = ok & mq
    g = tl.where(ok, tl.load(GO + g_base + q + ckh * OW + ckw), 0.0).to(tl.float32)
    gi = gi + wv * g
    acc = acc + g * x
    return gi, acc


@triton.jit
def _cdw_fused_kernel(
    X,
    GO,
    W,
    GI,
    PART,
    N,
    NUM_TILES,
    SPLIT,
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
    CL_H: tl.constexpr,
    CL_W: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    AFFINE_X: tl.constexpr,
    NCLS: tl.constexpr,
    TOTAL_SLOTS: tl.constexpr,
    TAPS: tl.constexpr,
):
    c = tl.program_id(0)
    sid = tl.program_id(1)
    plane_in = H * W_IN
    plane_out = OH * OW
    cl_size = CL_H * CL_W
    total_q = N * NUM_TILES
    chunk = (total_q + SPLIT - 1) // SPLIT
    last_sid = (total_q - 1) // chunk
    w_start = sid * chunk
    w_end = tl.minimum(w_start + chunk, total_q)
    if c == 0:
        if sid == 0:
            w_start = w_start + 1
    if c == C - 1:
        if sid == last_sid:
            w_end = tl.maximum(w_end - 1, w_start)
    offs = tl.arange(0, BLOCK)
    w_base = c * TAPS

    for cls in tl.static_range(NCLS):
        pr = cls // SW
        pj = cls - pr * SW
        kh0 = (pr + PH) % SH
        kw0 = (pj + PW) % SW

        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        a4 = tl.zeros((BLOCK,), dtype=tl.float32)
        a5 = tl.zeros((BLOCK,), dtype=tl.float32)
        a6 = tl.zeros((BLOCK,), dtype=tl.float32)
        a7 = tl.zeros((BLOCK,), dtype=tl.float32)
        a8 = tl.zeros((BLOCK,), dtype=tl.float32)

        kh_0 = kh0 + 0 * SH
        kw_0 = kw0 + 0 * SW
        kh_1 = kh0 + 0 * SH
        kw_1 = kw0 + 1 * SW
        kh_2 = kh0 + 0 * SH
        kw_2 = kw0 + 2 * SW
        kh_3 = kh0 + 1 * SH
        kw_3 = kw0 + 0 * SW
        kh_4 = kh0 + 1 * SH
        kw_4 = kw0 + 1 * SW
        kh_5 = kh0 + 1 * SH
        kw_5 = kw0 + 2 * SW
        kh_6 = kh0 + 2 * SH
        kw_6 = kw0 + 0 * SW
        kh_7 = kh0 + 2 * SH
        kw_7 = kw0 + 1 * SW
        kh_8 = kh0 + 2 * SH
        kw_8 = kw0 + 2 * SW

        w0 = tl.load(W + w_base).to(tl.float32)
        w1 = tl.load(W + w_base).to(tl.float32)
        w2 = tl.load(W + w_base).to(tl.float32)
        w3 = tl.load(W + w_base).to(tl.float32)
        w4 = tl.load(W + w_base).to(tl.float32)
        w5 = tl.load(W + w_base).to(tl.float32)
        w6 = tl.load(W + w_base).to(tl.float32)
        w7 = tl.load(W + w_base).to(tl.float32)
        w8 = tl.load(W + w_base).to(tl.float32)
        if kh_0 < KH:
            if kw_0 < KW:
                w0 = tl.load(W + w_base + kh_0 * KW + kw_0).to(tl.float32)
        if kh_1 < KH:
            if kw_1 < KW:
                w1 = tl.load(W + w_base + kh_1 * KW + kw_1).to(tl.float32)
        if kh_2 < KH:
            if kw_2 < KW:
                w2 = tl.load(W + w_base + kh_2 * KW + kw_2).to(tl.float32)
        if kh_3 < KH:
            if kw_3 < KW:
                w3 = tl.load(W + w_base + kh_3 * KW + kw_3).to(tl.float32)
        if kh_4 < KH:
            if kw_4 < KW:
                w4 = tl.load(W + w_base + kh_4 * KW + kw_4).to(tl.float32)
        if kh_5 < KH:
            if kw_5 < KW:
                w5 = tl.load(W + w_base + kh_5 * KW + kw_5).to(tl.float32)
        if kh_6 < KH:
            if kw_6 < KW:
                w6 = tl.load(W + w_base + kh_6 * KW + kw_6).to(tl.float32)
        if kh_7 < KH:
            if kw_7 < KW:
                w7 = tl.load(W + w_base + kh_7 * KW + kw_7).to(tl.float32)
        if kh_8 < KH:
            if kw_8 < KW:
                w8 = tl.load(W + w_base + kh_8 * KW + kw_8).to(tl.float32)

        for qw in tl.range(w_start, w_end, 1):
            n = qw // NUM_TILES
            tt = qw - n * NUM_TILES
            q = tt * BLOCK + offs
            mq = q < cl_size
            a = q // CL_W
            b = q - a * CL_W
            x_base = (n * C + c) * plane_in
            g_base = (n * C + c) * plane_out
            if AFFINE_X:
                if FULL:
                    x = tl.load(X + x_base + q + pr * W_IN + pj).to(tl.float32)
                else:
                    x = tl.load(X + x_base + q + pr * W_IN + pj, mask=mq, other=0.0).to(
                        tl.float32
                    )
            else:
                x_raw = (a * SH + pr) * W_IN + (b * SW + pj)
                sx = tl.where(mq, x_raw, 0)
                x = tl.load(X + x_base + sx).to(tl.float32)

            gi = tl.zeros((BLOCK,), dtype=tl.float32)

            if kh_0 < KH:
                if kw_0 < KW:
                    ckh_0 = (pr + PH - kh_0 * DH) // SH
                    ckw_0 = (pj + PW - kw_0 * DW) // SW
                    gi, a0 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w0,
                        x,
                        gi,
                        a0,
                        a,
                        b,
                        ckh_0,
                        ckw_0,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_1 < KH:
                if kw_1 < KW:
                    ckh_1 = (pr + PH - kh_1 * DH) // SH
                    ckw_1 = (pj + PW - kw_1 * DW) // SW
                    gi, a1 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w1,
                        x,
                        gi,
                        a1,
                        a,
                        b,
                        ckh_1,
                        ckw_1,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_2 < KH:
                if kw_2 < KW:
                    ckh_2 = (pr + PH - kh_2 * DH) // SH
                    ckw_2 = (pj + PW - kw_2 * DW) // SW
                    gi, a2 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w2,
                        x,
                        gi,
                        a2,
                        a,
                        b,
                        ckh_2,
                        ckw_2,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_3 < KH:
                if kw_3 < KW:
                    ckh_3 = (pr + PH - kh_3 * DH) // SH
                    ckw_3 = (pj + PW - kw_3 * DW) // SW
                    gi, a3 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w3,
                        x,
                        gi,
                        a3,
                        a,
                        b,
                        ckh_3,
                        ckw_3,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_4 < KH:
                if kw_4 < KW:
                    ckh_4 = (pr + PH - kh_4 * DH) // SH
                    ckw_4 = (pj + PW - kw_4 * DW) // SW
                    gi, a4 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w4,
                        x,
                        gi,
                        a4,
                        a,
                        b,
                        ckh_4,
                        ckw_4,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_5 < KH:
                if kw_5 < KW:
                    ckh_5 = (pr + PH - kh_5 * DH) // SH
                    ckw_5 = (pj + PW - kw_5 * DW) // SW
                    gi, a5 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w5,
                        x,
                        gi,
                        a5,
                        a,
                        b,
                        ckh_5,
                        ckw_5,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_6 < KH:
                if kw_6 < KW:
                    ckh_6 = (pr + PH - kh_6 * DH) // SH
                    ckw_6 = (pj + PW - kw_6 * DW) // SW
                    gi, a6 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w6,
                        x,
                        gi,
                        a6,
                        a,
                        b,
                        ckh_6,
                        ckw_6,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_7 < KH:
                if kw_7 < KW:
                    ckh_7 = (pr + PH - kh_7 * DH) // SH
                    ckw_7 = (pj + PW - kw_7 * DW) // SW
                    gi, a7 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w7,
                        x,
                        gi,
                        a7,
                        a,
                        b,
                        ckh_7,
                        ckw_7,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )
            if kh_8 < KH:
                if kw_8 < KW:
                    ckh_8 = (pr + PH - kh_8 * DH) // SH
                    ckw_8 = (pj + PW - kw_8 * DW) // SW
                    gi, a8 = _cdw_fused_tap(
                        GO,
                        q,
                        g_base,
                        w8,
                        x,
                        gi,
                        a8,
                        a,
                        b,
                        ckh_8,
                        ckw_8,
                        mq,
                        OH,
                        OW,
                        FULL,
                    )

            if AFFINE_X:
                if FULL:
                    tl.store(GI + x_base + q, gi.to(GI.dtype.element_ty))
                else:
                    tl.store(GI + x_base + q, gi.to(GI.dtype.element_ty), mask=mq)
            else:
                gi_raw = x_raw
                sgi = tl.where(mq, gi_raw, 0)
                tl.store(GI + x_base + sgi, gi.to(GI.dtype.element_ty), mask=mq)

        pbase = PART + (c * TOTAL_SLOTS + cls * SPLIT + sid) * TAPS
        if kh_0 < KH:
            if kw_0 < KW:
                tl.store(pbase + kh_0 * KW + kw_0, tl.sum(a0, axis=0))
        if kh_1 < KH:
            if kw_1 < KW:
                tl.store(pbase + kh_1 * KW + kw_1, tl.sum(a1, axis=0))
        if kh_2 < KH:
            if kw_2 < KW:
                tl.store(pbase + kh_2 * KW + kw_2, tl.sum(a2, axis=0))
        if kh_3 < KH:
            if kw_3 < KW:
                tl.store(pbase + kh_3 * KW + kw_3, tl.sum(a3, axis=0))
        if kh_4 < KH:
            if kw_4 < KW:
                tl.store(pbase + kh_4 * KW + kw_4, tl.sum(a4, axis=0))
        if kh_5 < KH:
            if kw_5 < KW:
                tl.store(pbase + kh_5 * KW + kw_5, tl.sum(a5, axis=0))
        if kh_6 < KH:
            if kw_6 < KW:
                tl.store(pbase + kh_6 * KW + kw_6, tl.sum(a6, axis=0))
        if kh_7 < KH:
            if kw_7 < KW:
                tl.store(pbase + kh_7 * KW + kw_7, tl.sum(a7, axis=0))
        if kh_8 < KH:
            if kw_8 < KW:
                tl.store(pbase + kh_8 * KW + kw_8, tl.sum(a8, axis=0))


@triton.jit
def _cdw_edge_kernel(
    X,
    GO,
    W,
    GI,
    PART,
    N,
    NUM_TILES,
    SLOT_BASE,
    TOTAL_SLOTS: tl.constexpr,
    NUM_EDGES: tl.constexpr,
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
    CL_H: tl.constexpr,
    CL_W: tl.constexpr,
    BLOCK: tl.constexpr,
    TAPS: tl.constexpr,
):
    pid = tl.program_id(0)
    cls = pid // NUM_EDGES
    e = pid - cls * NUM_EDGES
    pr = cls // SW
    pj = cls - pr * SW
    if e == 0:
        c = 0
        n = 0
        tt = 0
    else:
        c = C - 1
        n = N - 1
        tt = NUM_TILES - 1
    offs = tl.arange(0, BLOCK)
    q = tt * BLOCK + offs
    mq = q < CL_H * CL_W
    a = q // CL_W
    b = q - a * CL_W
    i = a * SH + pr
    j = b * SW + pj
    plane_in = H * W_IN
    plane_out = OH * OW
    x_idx = (n * C + c) * plane_in + i * W_IN + j
    sx = tl.where(mq, x_idx, 0)
    xv = tl.load(X + sx).to(tl.float32)
    gi = tl.zeros((BLOCK,), dtype=tl.float32)
    w_base = c * TAPS
    row = SLOT_BASE + cls * NUM_EDGES + e
    pbase = PART + (c * TOTAL_SLOTS + row) * TAPS
    for kh in tl.static_range(KH):
        ih_num = i + PH - kh * DH
        ihq = ih_num // SH
        okh = mq & (ih_num >= 0) & (ih_num % SH == 0) & (ihq < OH)
        for kw in tl.static_range(KW):
            iw_num = j + PW - kw * DW
            iwq = iw_num // SW
            okw = (iw_num >= 0) & (iw_num % SW == 0) & (iwq < OW)
            ok = okh & okw
            g_raw = (n * C + c) * plane_out + ihq * OW + iwq
            sgo = tl.where(ok, g_raw, 0)
            g = tl.load(GO + sgo, mask=ok, other=0.0).to(tl.float32)
            wv = tl.load(W + w_base + kh * KW + kw).to(tl.float32)
            gi += wv * g
            s = tl.sum(g * xv, axis=0)
            tl.store(pbase + kh * KW + kw, s)
    sgi = tl.where(mq, x_idx, 0)
    tl.store(GI + sgi, gi.to(GI.dtype.element_ty), mask=mq)


@triton.jit
def _cdw_gw_reduce_kernel(
    PART,
    GW,
    C: tl.constexpr,
    NCLS: tl.constexpr,
    SPLIT: tl.constexpr,
    NUM_EDGES: tl.constexpr,
    TOTAL_SLOTS: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
):
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_T)
    m = offs < TAPS
    kh = offs // KW
    kw = offs - kh * KW
    pr = (kh * DH - PH + SH * (KH + PH + 1)) % SH
    pj = (kw * DW - PW + SW * (KW + PW + 1)) % SW
    cls = pr * SW + pj
    acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(
            PART + (c * TOTAL_SLOTS + cls * SPLIT + s) * TAPS + offs,
            mask=m,
            other=0.0,
        )
    if C == 1:
        for e in tl.static_range(NUM_EDGES):
            acc += tl.load(
                PART
                + (c * TOTAL_SLOTS + NCLS * SPLIT + cls * NUM_EDGES + e) * TAPS
                + offs,
                mask=m,
                other=0.0,
            )
    else:
        if c == 0:
            acc += tl.load(
                PART + (c * TOTAL_SLOTS + NCLS * SPLIT + cls * NUM_EDGES) * TAPS + offs,
                mask=m,
                other=0.0,
            )
        if c == C - 1:
            acc += tl.load(
                PART
                + (c * TOTAL_SLOTS + NCLS * SPLIT + cls * NUM_EDGES + 1) * TAPS
                + offs,
                mask=m,
                other=0.0,
            )
    tl.store(GW + c * TAPS + offs, acc.to(GW.dtype.element_ty), mask=m)


def _plan_fused_backward(
    n, c, h, wid, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw, dtype=None
):
    affine_x = False
    if sh == 1 and sw == 1 and oh == h and ow == wid and kh <= 3 and kw <= 3:
        affine_x = True
        cl_h, cl_w = h, wid
    elif (
        sh == 2
        and sw == 2
        and dh == 1
        and dw == 1
        and h == 2 * oh
        and wid == 2 * ow
        and kh <= 6
        and kw <= 6
    ):
        cl_h, cl_w = oh, ow
    else:
        return None
    ncls = sh * sw
    if ncls > 4 or cl_w != ow:
        return None
    plane_out = oh * ow
    min_off = 0
    max_off = 0
    max_abs_off = 0
    for pr in range(sh):
        for pj in range(sw):
            for kk in range(kh):
                num_h = pr + ph - kk * dh
                if num_h % sh != 0:
                    continue
                ckh = num_h // sh
                for kk2 in range(kw):
                    num_w = pj + pw - kk2 * dw
                    if num_w % sw != 0:
                        continue
                    off = ckh * ow + num_w // sw
                    min_off = min(min_off, off)
                    max_off = max(max_off, off)
                    max_abs_off = max(max_abs_off, abs(off))
    block = 512 if (dtype == torch.float32 and sh == 2) else 1024
    while block > 1 and not (max_abs_off < block and block + max_abs_off <= plane_out):
        block //= 2
    if block < 16:
        return None
    if not (
        max_abs_off < block
        and block + max_abs_off <= plane_out
        and -min_off <= plane_out
    ):
        return None
    num_tiles = triton.cdiv(cl_h * cl_w, block)
    total_work = n * num_tiles
    if total_work < 1:
        return None
    split = min(48 // math.gcd(c, 48), total_work)
    same_edge = c == 1 and n == 1 and num_tiles == 1
    num_edges = 1 if same_edge else 2
    return {
        "affine_x": affine_x,
        "cl_h": cl_h,
        "cl_w": cl_w,
        "block": block,
        "full": (cl_h * cl_w) % block == 0,
        "num_tiles": num_tiles,
        "split": split,
        "num_edges": num_edges,
        "ncls": ncls,
        "total_slots": ncls * (split + num_edges),
        "taps": kh * kw,
        "block_t": triton.next_power_of_2(kh * kw),
    }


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

    plan = _plan_fused_backward(
        n, c, h, wid, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw, x.dtype
    )
    if plan is not None:
        sub = plan["num_edges"]
        ncls = plan["ncls"]
        total_slots = plan["total_slots"]
        taps = plan["taps"]
        part = torch.empty(
            (c, total_slots, taps),
            dtype=torch.float32,
            device=x.device,
        )
        _cdw_fused_kernel[(c, plan["split"])](
            x,
            go,
            w,
            grad_input,
            part,
            n,
            plan["num_tiles"],
            plan["split"],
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
            CL_H=plan["cl_h"],
            CL_W=plan["cl_w"],
            BLOCK=plan["block"],
            FULL=plan["full"],
            AFFINE_X=plan["affine_x"],
            NCLS=ncls,
            TOTAL_SLOTS=total_slots,
            TAPS=taps,
            num_warps=4,
        )
        _cdw_edge_kernel[(ncls * sub,)](
            x,
            go,
            w,
            grad_input,
            part,
            n,
            plan["num_tiles"],
            ncls * plan["split"],
            TOTAL_SLOTS=total_slots,
            NUM_EDGES=sub,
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
            CL_H=plan["cl_h"],
            CL_W=plan["cl_w"],
            BLOCK=plan["block"],
            TAPS=taps,
            num_warps=1,
        )
        _cdw_gw_reduce_kernel[(c,)](
            part,
            grad_weight,
            C=c,
            NCLS=ncls,
            SPLIT=plan["split"],
            NUM_EDGES=sub,
            TOTAL_SLOTS=total_slots,
            TAPS=taps,
            BLOCK_T=plan["block_t"],
            KH=kh,
            KW=kw,
            SH=sh,
            SW=sw,
            PH=ph,
            PW=pw,
            DH=dh,
            DW=dw,
            num_warps=1,
        )
        return grad_input, grad_weight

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
