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

"""Kunlunxin(XPU) upsample_trilinear3d_backward.

Two execution shapes, both pure Triton (no atomics, no fallback):

1. ``_separable`` (fp32, even inner sizes, non-degenerate scales): the 3-D
   trilinear backward is separable, so the gradient is accumulated as
   ``W -> H -> D`` passes.  Every pass is a *contiguous row* reduction instead
   of the per-lane gapped gather that is slow on this backend, and every pass writes
   each destination element exactly once (single writer, no atomics).
   The two innermost fp32 columns are packed into one ``int64`` word so a lane
   produces two adjacent destination elements from the same word loads.

2. ``_gather`` (everything else: fp16/bf16, odd inner sizes, degenerate
   ``scale`` where an axis collapses): input-anchored gather, one writer per
   input voxel.  This replaced the generic scatter-with-``tl.atomic_add``
   implementation, which both mis-accumulates and serialises on this backend.

Both paths mirror ATen's ``area_pixel_compute_source_index`` /
``linear_interp`` weights (lower clamp at 0, upper corner collapsed at
``IN-1``).
"""

import logging
import math
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# gather path (fp16/bf16, odd inner sizes, degenerate scales)
# ---------------------------------------------------------------------------


@triton.jit
def _trilinear_backward_weight(
    o,
    i,
    IN: tl.constexpr,
    S: tl.constexpr,
    ALIGN: tl.constexpr,
    ACC: tl.constexpr,
):
    """Weight of output coordinate ``o`` contributing to input coordinate ``i``.

    ``S`` is the source-index step per output index (``in / out`` for
    ``align_corners=False``).  Matches ATen's ``area_pixel_compute_source_index``
    (lower clamp at 0, implicit collapse of the upper corner at ``IN-1``).
    """
    if S == 0.0:
        real = tl.zeros(o.shape, ACC)
        lower = tl.zeros(o.shape, i.dtype)
        upper = tl.zeros(o.shape, i.dtype)
        fraction = tl.zeros(o.shape, ACC)
    else:
        s = tl.full((), S, ACC)
        if ALIGN:
            real = o.to(ACC) * s
        else:
            real = tl.maximum((o.to(ACC) + 0.5) * s - 0.5, 0.0)
        lower = tl.minimum(real, IN - 1).to(i.dtype)
        lower = tl.minimum(lower, IN - 1)
        upper = tl.minimum(lower + 1, IN - 1)
        fraction = tl.minimum(real - lower.to(ACC), 1.0)
    weight = tl.where(i == lower, 1.0 - fraction, 0.0)
    weight += tl.where(i == upper, fraction, 0.0)
    match = (i == lower) | (i == upper)
    return weight, match


@triton.jit
def _upsample_trilinear3d_backward_gather_kernel(
    GradOutput,
    GradInput,
    NC,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    ALIGN: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    ACC_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = NC * ID * IH * IW
    valid = offs < total

    iw = offs % IW
    ih = (offs // IW) % IH
    id_ = (offs // (IW * IH)) % ID
    nc = offs // (IW * IH * ID)

    if ACC_F64:
        acc_dtype: tl.constexpr = tl.float64
    else:
        acc_dtype: tl.constexpr = tl.float32
    shift: tl.constexpr = 0.0 if ALIGN else 0.5

    if SD == 0.0 or ID == 1:
        start_d = tl.zeros([BLOCK], tl.int32)
    else:
        inv_d = tl.full((), 1.0 / SD, acc_dtype)
        start_d = tl.maximum(
            tl.floor((id_.to(acc_dtype) - 1.0 + shift) * inv_d - shift).to(tl.int32),
            0,
        )
    if SH == 0.0 or IH == 1:
        start_h = tl.zeros([BLOCK], tl.int32)
    else:
        inv_h = tl.full((), 1.0 / SH, acc_dtype)
        start_h = tl.maximum(
            tl.floor((ih.to(acc_dtype) - 1.0 + shift) * inv_h - shift).to(tl.int32),
            0,
        )
    if SW == 0.0 or IW == 1:
        start_w = tl.zeros([BLOCK], tl.int32)
    else:
        inv_w = tl.full((), 1.0 / SW, acc_dtype)
        start_w = tl.maximum(
            tl.floor((iw.to(acc_dtype) - 1.0 + shift) * inv_w - shift).to(tl.int32),
            0,
        )

    out_d_stride = OH * OW
    out_plane = OD * OH * OW
    g_nc_base = nc * out_plane

    result = tl.zeros([BLOCK], acc_dtype)
    # Each lane owns one input voxel -> single writer, no atomics.
    for dz in range(KD):
        od_ = start_d + dz
        wd, md = _trilinear_backward_weight(od_, id_, ID, SD, ALIGN, acc_dtype)
        in_d = md & (od_ < OD)
        for dy in range(KH):
            oh_ = start_h + dy
            wh, mh = _trilinear_backward_weight(oh_, ih, IH, SH, ALIGN, acc_dtype)
            in_dh = in_d & mh & (oh_ < OH)
            whd = wd * wh
            for dx in range(KW):
                ow_ = start_w + dx
                ww, mw = _trilinear_backward_weight(ow_, iw, IW, SW, ALIGN, acc_dtype)
                active = valid & in_dh & mw & (ow_ < OW)
                g_off = g_nc_base + od_ * out_d_stride + oh_ * OW + ow_
                value = tl.load(GradOutput + g_off, active, other=0.0).to(acc_dtype)
                result += tl.where(active, whd * ww * value, 0.0)

    tl.store(GradInput + offs, result.to(GradInput.dtype.element_ty), valid)


# ---------------------------------------------------------------------------
# separable packed path (fp32)
# ---------------------------------------------------------------------------


@triton.jit
def _www_k(qc, half, i, S, IN, ALIGN: tl.constexpr):
    """Weight of source column ``2*qc + half`` for destination column ``i``."""
    s = tl.full((), S, tl.float32)
    o = 2 * qc + half
    of = o.to(tl.float32)
    if ALIGN:
        real = of * s
    else:
        real = tl.maximum((of + 0.5) * s - 0.5, 0.0)
    lo = tl.minimum(real.to(tl.int32), IN - 1)
    fr = tl.minimum(real - lo.to(tl.float32), 1.0)
    up = tl.minimum(lo + 1, IN - 1)
    return tl.where(i == lo, 1.0 - fr, 0.0) + tl.where(i == up, fr, 0.0)


@triton.jit
def _wpass_kernel(
    Src,
    Dst,
    R,
    IW,
    SOW,
    S,
    ALIGN: tl.constexpr,
    NW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """W axis, general window (fallback for wide tap windows / odd row width)."""
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    total = R * IW
    lanec = tl.minimum(lane, total - 1)
    i = lanec % IW
    row = lanec // IW

    s = tl.full((), S, tl.float32)
    inv = 1.0 / s
    if ALIGN:
        st = tl.ceil((i.to(tl.float32) - 1.0) * inv)
    else:
        st = tl.ceil((i.to(tl.float32) - 0.5) * inv - 0.5)
    st = tl.maximum(st, 0.0)
    qbase = tl.floor(st * 0.5).to(tl.int32)

    rowbase = row * SOW
    acc = tl.zeros([BLOCK], tl.float32)
    for iq in tl.static_range(NW):
        q = qbase + iq
        qv = (q < SOW).to(tl.float32)
        qc = tl.minimum(q, SOW - 1)
        v = tl.load(Src + rowbase + qc)
        acc += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * (
            _www_k(qc, 0, i, S, IW, ALIGN) * qv
        )
        acc += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * (
            _www_k(qc, 1, i, S, IW, ALIGN) * qv
        )

    tl.store(Dst + lane, acc)


@triton.jit
def _axw_k(iax, st, k, OAX, S, IN_AX, ALIGN: tl.constexpr):
    """Weight of source row ``st + k`` for destination row ``iax``."""
    oax = st + k
    kv = (oax < IN_AX).to(tl.float32)
    oaxc = tl.minimum(oax, IN_AX - 1)
    s = tl.full((), S, tl.float32)
    if ALIGN:
        real = oaxc.to(tl.float32) * s
    else:
        real = tl.maximum((oaxc.to(tl.float32) + 0.5) * s - 0.5, 0.0)
    lo = tl.minimum(real.to(tl.int32), OAX - 1)
    fr = tl.minimum(real - lo.to(tl.float32), 1.0)
    up = tl.minimum(lo + 1, OAX - 1)
    return (tl.where(iax == lo, 1.0 - fr, 0.0) + tl.where(iax == up, fr, 0.0)) * kv


@triton.jit
def _axpass_kernel(
    Src,
    Dst,
    OUTER,
    OAX,
    MID,
    IN_AX,
    INNER2,
    S,
    ALIGN: tl.constexpr,
    KT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row axis: ``dst[..., i, ...] = sum_o w(o) * src[..., o, ...]``.

    ``OAX`` is this axis' length in the *destination* (= ATen's input size, the
    clamp bound), ``IN_AX`` its length in the source.  The inner axis is read as
    packed ``int64`` words, so both halves of a word share one tap and one
    weight.  Out-of-range taps are zeroed by value, never by a load mask, and
    the destination is padded so nothing needs a store mask.
    """
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    total = OUTER * OAX * MID * INNER2
    lanec = tl.minimum(lane, total - 1)
    p = lanec % INNER2
    t = lanec // INNER2
    mid = t % MID
    t2 = t // MID
    iax = t2 % OAX
    outer = t2 // OAX

    s = tl.full((), S, tl.float32)
    inv = 1.0 / s
    if ALIGN:
        st = tl.ceil((iax.to(tl.float32) - 1.0) * inv)
    else:
        st = tl.ceil((iax.to(tl.float32) - 0.5) * inv - 0.5)
    st = tl.maximum(st, 0.0).to(tl.int32)

    src_base = (outer * IN_AX * MID + mid) * INNER2 + p
    acc_lo = tl.zeros([BLOCK], tl.float32)
    acc_hi = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(KT):
        oax = st + k
        kv = (oax < IN_AX).to(tl.float32)
        oaxc = tl.minimum(oax, IN_AX - 1)
        v = tl.load(Src + src_base + oaxc * (MID * INNER2))
        lov = ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True)
        hiv = ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True)
        w = _axw_k(iax, st, k, OAX, S, IN_AX, ALIGN) * kv
        acc_lo += lov * w
        acc_hi += hiv * w

    a0 = acc_lo.to(tl.uint32, bitcast=True).to(tl.int64)
    a1 = acc_hi.to(tl.uint32, bitcast=True).to(tl.int64)
    tl.store(Dst + lane, a0 | (a1 << 32))


@triton.jit
def _ax_exact2x_kernel(
    Src,
    Dst,
    OUTER,
    OAX,
    MID,
    IN_AX,
    INNER2,
    S,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact 2x axis reduction with closed-form 4-tap weights.

    ``IN_AX == 2 * OAX``.  The weight arithmetic mirrors ATen's float32
    source-index math (``real = o * s``) but every weight is a linear
    expression in ``i`` and ``real``, so no per-tap floor/compare chain is
    needed.  Verified bitwise identical to the generic ``_axw_k`` weights for
    all exact-2x sizes.
    """
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    total = OUTER * OAX * MID * INNER2
    lanec = tl.minimum(lane, total - 1)
    p = lanec % INNER2
    t = lanec // INNER2
    mid = t % MID
    t2 = t // MID
    iax = t2 % OAX
    outer = t2 // OAX

    i = iax.to(tl.float32)
    st = tl.maximum(2 * iax - 1, 0)
    if ALIGN:
        s = tl.full((), S, tl.float32)
        ost = st.to(tl.float32)
        r0 = ost * s
        r1 = (ost + 1.0) * s
        r2 = (ost + 2.0) * s
        r3 = (ost + 3.0) * s
        w0 = 1.0 - i + r0
        w1 = tl.where(iax == 0, 1.0 - r1, 1.0 - i + r1)
        w2 = 1.0 + i - r2
        w3 = tl.where((iax > 0) & (iax < OAX - 1), 1.0 + i - r3, 0.0)
    else:
        zero_row = iax == 0
        last_row = iax == OAX - 1
        w0 = tl.where(zero_row, 1.0, 0.25)
        w1 = tl.full([BLOCK], 0.75, tl.float32)
        w2 = tl.where(zero_row, 0.25, tl.where(last_row, 1.0, 0.75))
        w3 = tl.where(zero_row, 0.0, 0.25)

    src_base = (outer * IN_AX * MID + mid) * INNER2 + p
    stride = MID * INNER2
    a0 = tl.zeros([BLOCK], tl.float32)
    a1 = tl.zeros([BLOCK], tl.float32)
    o = st
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * stride)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w0
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w0
    o = st + 1
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * stride)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w1
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w1
    o = st + 2
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * stride)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w2
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w2
    o = st + 3
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * stride)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w3
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w3
    tl.store(
        Dst + lane,
        a0.to(tl.uint32, bitcast=True).to(tl.int64)
        | (a1.to(tl.uint32, bitcast=True).to(tl.int64) << 32),
    )


@triton.jit
def _d_exact2x_kernel(
    Src,
    Dst,
    NC,
    OAX,
    MID,
    IN_AX,
    INNER2,
    S,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    """Exact 2x D-axis reduction on contiguous row slices (scalar weights)."""
    pid = tl.program_id(0)
    tmp = pid // CHUNKS
    c = pid % CHUNKS
    iax = tmp % OAX
    outer = tmp // OAX
    lane = c * BLOCK + tl.arange(0, BLOCK)

    i = iax.to(tl.float32)
    st = tl.maximum(2 * iax - 1, 0)
    if ALIGN:
        s = tl.full((), S, tl.float32)
        ost = st.to(tl.float32)
        r0 = ost * s
        r1 = (ost + 1.0) * s
        r2 = (ost + 2.0) * s
        r3 = (ost + 3.0) * s
        w0 = 1.0 - i + r0
        w1 = tl.where(iax == 0, 1.0 - r1, 1.0 - i + r1)
        w2 = 1.0 + i - r2
        w3 = tl.where((iax > 0) & (iax < OAX - 1), 1.0 + i - r3, 0.0)
    else:
        zero_row = iax == 0
        last_row = iax == OAX - 1
        w0 = tl.where(zero_row, 1.0, 0.25)
        w1 = tl.full([], 0.75, tl.float32)
        w2 = tl.where(zero_row, 0.25, tl.where(last_row, 1.0, 0.75))
        w3 = tl.where(zero_row, 0.0, 0.25)

    length = MID * INNER2
    src_base = (outer * IN_AX * MID) * INNER2 + lane
    dst_base = (outer * OAX * MID + iax * MID) * INNER2 + lane
    a0 = tl.zeros([BLOCK], tl.float32)
    a1 = tl.zeros([BLOCK], tl.float32)
    o = st
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * length)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w0
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w0
    o = st + 1
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * length)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w1
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w1
    o = st + 2
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * length)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w2
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w2
    o = st + 3
    v = tl.load(Src + src_base + tl.minimum(o, IN_AX - 1) * length)
    v = tl.where(o < IN_AX, v, 0)
    a0 += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * w3
    a1 += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * w3
    tl.store(
        Dst + dst_base,
        a0.to(tl.uint32, bitcast=True).to(tl.int64)
        | (a1.to(tl.uint32, bitcast=True).to(tl.int64) << 32),
    )


@triton.jit
def _w_exact2x_kernel(
    Src,
    Dst,
    R,
    IW,
    SOW,
    S,
    ALIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact 2x W-axis reduction: 3 packed int64 words, closed-form weights."""
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    total = R * IW
    lanec = tl.minimum(lane, total - 1)
    i = lanec % IW
    row = lanec // IW
    fi = i.to(tl.float32)
    zero_col = i == 0
    last_col = i == IW - 1
    qbase = tl.maximum(i - 1, 0)
    q1 = qbase + 1
    q2 = qbase + 2
    if ALIGN:
        st = tl.maximum(2 * i - 1, 0)
        ost = st.to(tl.float32)
        s = tl.full((), S, tl.float32)
        r0 = ost * s
        r1 = (ost + 1.0) * s
        r2 = (ost + 2.0) * s
        r3 = (ost + 3.0) * s
        t0 = 1.0 - fi + r0
        t1 = tl.where(zero_col, 1.0 - r1, 1.0 - fi + r1)
        t2 = 1.0 + fi - r2
        t3 = tl.where((i > 0) & (i < IW - 1), 1.0 + fi - r3, 0.0)
        w0_lo = tl.where(zero_col, t0, 0.0)
        w0_hi = tl.where(zero_col, t1, t0)
        w1_lo = tl.where(zero_col, t2, t1)
        w1_hi = tl.where(zero_col, t3, t2)
        w2_lo = tl.where(zero_col, 0.0, t3)
        w2_hi = tl.zeros([BLOCK], tl.float32)
    else:
        w0_lo = tl.where(zero_col, 1.0, 0.0)
        w0_hi = tl.where(zero_col, 0.75, 0.25)
        w1_lo = tl.where(zero_col, 0.25, 0.75)
        w1_hi = tl.where(zero_col, 0.0, tl.where(last_col, 1.0, 0.75))
        w2_lo = tl.where(zero_col, 0.0, 0.25)
        w2_hi = tl.zeros([BLOCK], tl.float32)

    rb = row * SOW
    q = qbase
    v = tl.load(Src + rb + tl.minimum(q, SOW - 1))
    acc = ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * (
        w0_lo * (q < SOW)
    )
    acc += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * (w0_hi * (q < SOW))
    q = q1
    v = tl.load(Src + rb + tl.minimum(q, SOW - 1))
    acc += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * (
        w1_lo * (q < SOW)
    )
    acc += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * (w1_hi * (q < SOW))
    q = q2
    v = tl.load(Src + rb + tl.minimum(q, SOW - 1))
    acc += ((v & 0xFFFFFFFF).to(tl.uint32)).to(tl.float32, bitcast=True) * (
        w2_lo * (q < SOW)
    )
    acc += ((v >> 32).to(tl.uint32)).to(tl.float32, bitcast=True) * (w2_hi * (q < SOW))
    tl.store(Dst + lane, acc)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------


def _axis_scale(in_sz, out_sz, align_corners, scale):
    """Return the source-index step per output index along one axis."""
    if align_corners:
        return (in_sz - 1.0) / (out_sz - 1.0) if out_sz > 1 else 0.0
    s = 1.0 / scale if (scale is not None and scale > 0) else in_sz / out_sz
    # Far inside the left clamp every source coordinate is exactly zero; this
    # mirrors the generic bilinear backward to avoid unbounded inverse windows.
    if (out_sz - 0.5) * s <= 0.25:
        s = 0.0
    return s


def _axis_taps(in_sz, out_sz, s, align_corners):
    """Number of candidate output taps per input voxel along one axis."""
    if s == 0.0 or in_sz == 1:
        return out_sz
    shift = 0.0 if align_corners else 0.5
    # width <= ceil(2/s)+1 for the floor-anchored window; the tail term keeps
    # the clamped last input voxel, which owns every remaining output.
    taps = math.ceil(2.0 / s) + 1
    if in_sz > 1:
        tail = out_sz - max(0, math.floor((in_sz - 2 + shift) / s - shift))
        taps = max(taps, tail)
    return min(out_sz, max(1, taps))


def _exact_start(i, s, align_corners):
    """First source index whose stencil can touch destination index ``i``.

    ``real(o) = (o + 0.5) * s - 0.5`` (``o * s`` for ``align_corners``) is
    monotone, so ``real(o) >= i - 1`` gives the exact window start; everything
    before it has zero weight.  Mirrors the kernels' float32 arithmetic.
    """
    s32 = np.float32(s)
    inv = np.float32(1.0) / s32
    i32 = np.float32(i)
    if align_corners:
        x = np.ceil((i32 - np.float32(1.0)) * inv)
    else:
        x = np.ceil((i32 - np.float32(0.5)) * inv - np.float32(0.5))
    return max(int(x), 0)


def _host_weight(o, i, in_n, s, align_corners):
    """Host mirror of the kernels' ``_linear_interp`` weight."""
    s32 = np.float32(s)
    o32 = np.float32(o)
    if align_corners:
        real = o32 * s32
    else:
        real = max(
            np.float32(np.float32(o32 + np.float32(0.5)) * s32 - np.float32(0.5)),
            np.float32(0.0),
        )
    lo = min(int(real), in_n - 1)
    fr = min(float(real) - lo, 1.0)
    up = min(lo + 1, in_n - 1)
    return (1.0 - fr if i == lo else 0.0) + (fr if i == up else 0.0)


@lru_cache(maxsize=None)
def _axis_span(in_n, out_n, s, align_corners, loose_taps):
    """Exact number of source taps one destination index needs.

    The loose ``_axis_taps`` window is only a superset (``ceil(2/s)+1``); this
    walks every destination index from its exact start and keeps the largest
    offset that still carries a non-zero weight.  Cached, host-only.
    """
    best = 1
    for i in range(in_n):
        st = _exact_start(i, s, align_corners)
        last = 0
        for k in range(loose_taps + 1):
            o = st + k
            if o >= out_n:
                break
            if _host_weight(o, i, in_n, s, align_corners) != 0.0:
                last = k
        best = max(best, last + 1)
    return best


@lru_cache(maxsize=None)
def _w_window_words(iw_n, s, align_corners, taps):
    """Words one destination column must load to cover its exact tap window."""
    best = 1
    for i in range(iw_n):
        st = _exact_start(i, s, align_corners)
        best = max(best, (st + taps - 1) // 2 - st // 2 + 1)
    return best


def _packed_view(t):
    return t.reshape(-1).view(torch.int64)


def _packed_viewable(t):
    """Whether ``t`` can be viewed as packed ``int64`` words.

    ``.contiguous()`` keeps the storage offset of an already-contiguous input,
    so an odd-offset fp32 slice (e.g. ``torch.ones(65)[1:].view(...)``) cannot
    be ``view(torch.int64)``-ed.  The packed kernels also load 8-byte words, so
    require 8-byte alignment of both the storage offset and the base pointer.
    """
    return (
        t.dtype == torch.float32
        and t.is_contiguous()
        and t.numel() % 2 == 0
        and (t.storage_offset() * t.element_size()) % 8 == 0
        and t.data_ptr() % 8 == 0
    )


def _row_pass(src, align_corners, outer, oax, mid, in_ax, inner2, s, kt, out_words):
    """One non-innermost axis reduction: (outer, in_ax, mid, inner) -> (outer, oax, mid, inner).

    ``src`` is a packed ``int64`` view of a contiguous tensor.
    """
    dst = torch.empty(out_words * inner2 + 1024, device=src.device, dtype=torch.int64)
    _axpass_kernel[(triton.cdiv(outer * oax * mid * inner2, 1024),)](
        src,
        dst,
        outer,
        oax,
        mid,
        in_ax,
        inner2,
        s,
        ALIGN=align_corners,
        KT=kt,
        BLOCK=1024,
    )
    return dst


def _pick_dblock(length):
    """Largest <=4096 power-of-two chunk that divides a D-pass row slice."""
    for block in (4096, 2048, 1024, 512, 256, 128, 64):
        if length % block == 0:
            return block
    return 0


def _separable_exact2x(
    grad_out, out_shape, NC, ID, IH, IW, OD, OH, OW, sh, sd, sw, align_corners
):
    """Exact 2x fp32 H -> D -> W separable accumulation with closed forms.

    All three axes have ``out == 2 * in``, so every destination element reads a
    fixed 4-tap stencil and its weights are linear functions of the index.
    This removes the per-lane weight ALU that dominated the general path.
    """
    dev = grad_out.device
    ow2 = OW // 2

    # H pass: (NC, OD, OH, OW) -> (NC, OD, IH, OW)
    r1 = NC * OD * IH
    total_h = r1 * ow2
    tmp1 = torch.empty(total_h + 1024, device=dev, dtype=torch.int64)
    _ax_exact2x_kernel[(triton.cdiv(total_h, 1024),)](
        _packed_view(grad_out),
        tmp1,
        NC * OD,
        IH,
        1,
        OH,
        ow2,
        sh,
        ALIGN=align_corners,
        BLOCK=1024,
    )

    # D pass: (NC, OD, IH, OW) -> (NC, ID, IH, OW)
    r2 = NC * ID * IH
    total_d = r2 * ow2
    tmp2 = torch.empty(total_d + 1024, device=dev, dtype=torch.int64)
    length = IH * ow2
    dblock = _pick_dblock(length)
    if dblock:
        chunks = length // dblock
        _d_exact2x_kernel[(NC * ID * chunks,)](
            tmp1,
            tmp2,
            NC,
            ID,
            IH,
            OD,
            ow2,
            sd,
            ALIGN=align_corners,
            BLOCK=dblock,
            CHUNKS=chunks,
        )
    else:
        _ax_exact2x_kernel[(triton.cdiv(total_d, 1024),)](
            tmp1,
            tmp2,
            NC,
            ID,
            IH,
            OD,
            ow2,
            sd,
            ALIGN=align_corners,
            BLOCK=1024,
        )

    # W pass: (NC, ID, IH, OW) -> (NC, ID, IH, IW)
    n3 = r2 * IW
    out = torch.empty(n3 + 1024, device=dev, dtype=torch.float32)
    _w_exact2x_kernel[(triton.cdiv(n3, 1024),)](
        tmp2,
        out,
        r2,
        IW,
        ow2,
        sw,
        ALIGN=align_corners,
        BLOCK=1024,
    )
    return out[:n3].view(out_shape)


def _separable(
    grad_out,
    out_shape,
    NC,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    sd,
    sh,
    sw,
    kd,
    kh,
    kw,
    align_corners,
):
    """H -> D -> W separable accumulation.

    The W axis (three packed words per column) runs *last*, on the smallest
    tensor, so its read amplification multiplies the smallest buffer.  The H/D
    axes reduce packed ``int64`` word pairs, so both halves of a word share one
    tap and one weight.  Intermediates are flat arrays padded by one tile so the
    kernels stay mask-free,
    and both row passes walk several outers in a runtime loop so the weight
    arithmetic is paid once per lane (it is the dominant cost here).
    """
    dev = grad_out.device
    ow2 = OW // 2

    # H pass: (NC, OD, OH, OW) -> (NC, OD, IH, OW)
    r1 = NC * OD * IH
    tmp1 = _row_pass(
        _packed_view(grad_out), align_corners, NC * OD, IH, 1, OH, ow2, sh, kh, r1
    )

    # D pass: (NC, OD, IH, OW) -> (NC, ID, IH, OW)
    r2 = NC * ID * IH
    tmp2 = _row_pass(tmp1, align_corners, NC, ID, IH, OD, ow2, sd, kd, r2)

    # W pass: (NC, ID, IH, OW) -> (NC, ID, IH, IW), one column per lane.
    n3 = r2 * IW
    BLOCK_W = 1024
    nw = _w_window_words(IW, sw, align_corners, kw)
    out = torch.empty(n3 + BLOCK_W, device=dev, dtype=torch.float32)
    _wpass_kernel[(triton.cdiv(n3, BLOCK_W),)](
        tmp2,
        out,
        r2,
        IW,
        ow2,
        sw,
        ALIGN=align_corners,
        NW=nw,
        BLOCK=BLOCK_W,
    )
    return out[:n3].view(out_shape)


def upsample_trilinear3d_backward(
    grad_output: torch.Tensor,
    output_size: Sequence[int],
    input_size: Sequence[int],
    align_corners: bool,
    scales_d: Optional[float] = None,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_TRILINEAR3D_BACKWARD")

    N, C, ID, IH, IW = input_size
    OD, OH, OW = output_size
    NC = N * C

    grad_out = grad_output.contiguous().view(NC, OD, OH, OW)
    if grad_out.numel() == 0 or ID * IH * IW == 0:
        return torch.empty(
            (N, C, ID, IH, IW), device=grad_output.device, dtype=grad_output.dtype
        )

    # Both packed passes view ``grad_out`` as int64 words; an unaligned
    # storage offset must stay on the gather path instead.
    packed_ok = _packed_viewable(grad_out)

    sd = _axis_scale(ID, OD, align_corners, scales_d)
    sh = _axis_scale(IH, OH, align_corners, scales_h)
    sw = _axis_scale(IW, OW, align_corners, scales_w)

    # Exact 2x fp32 fast path: fixed 4-tap closed-form weights on every axis.
    if (
        packed_ok
        and OD == 2 * ID
        and OH == 2 * IH
        and OW == 2 * IW
        and ID > 1
        and IH > 1
        and IW > 1
        and IW % 2 == 0
        and sd > 0.0
        and sh > 0.0
        and sw > 0.0
        and (align_corners or (sd == 0.5 and sh == 0.5 and sw == 0.5))
    ):
        return _separable_exact2x(
            grad_out,
            (N, C, ID, IH, IW),
            NC,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            sh,
            sd,
            sw,
            align_corners,
        )

    # Loose candidate windows for the gather path (floor-anchored supersets);
    # the separable passes use the exact tap spans derived from them.
    kd = _axis_taps(ID, OD, sd, align_corners)
    kh = _axis_taps(IH, OH, sh, align_corners)
    kw = _axis_taps(IW, OW, sw, align_corners)

    # The packed separable path needs fp32, an even inner axis (two columns per
    # int64 word) and non-degenerate scale on every axis.
    if packed_ok and IW % 2 == 0 and OW % 2 == 0 and sd > 0.0 and sh > 0.0 and sw > 0.0:
        return _separable(
            grad_out,
            (N, C, ID, IH, IW),
            NC,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            sd,
            sh,
            sw,
            _axis_span(ID, OD, sd, align_corners, kd),
            _axis_span(IH, OH, sh, align_corners, kh),
            _axis_span(IW, OW, sw, align_corners, kw),
            align_corners,
        )

    grad_in = torch.empty(
        (N, C, ID, IH, IW),
        device=grad_output.device,
        dtype=grad_output.dtype,
    )
    BLOCK = 128
    total = NC * ID * IH * IW
    grid = (triton.cdiv(total, BLOCK),)

    _upsample_trilinear3d_backward_gather_kernel[grid](
        grad_out,
        grad_in,
        NC,
        ID,
        IH,
        IW,
        OD,
        OH,
        OW,
        SD=sd,
        SH=sh,
        SW=sw,
        ALIGN=align_corners,
        KD=kd,
        KH=kh,
        KW=kw,
        ACC_F64=(grad_output.dtype == torch.float64),
        BLOCK=BLOCK,
        enable_fp_fusion=False,
    )

    return grad_in
