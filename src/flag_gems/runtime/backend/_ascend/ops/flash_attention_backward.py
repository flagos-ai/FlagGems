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


"""CANN FlashAttention backward with FP32 probabilities and gradient products."""

import logging

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version

from flag_gems.ops.flash_attention_backward import (
    _aten_flash_backward,
    _aten_flash_bwd_dkv,
    _aten_flash_bwd_dq,
    _aten_flash_dropout,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.cann_version import get_cann_version

logger = logging.getLogger(__name__)

# CANN 9.1 and 9.2.1 both report Triton 3.5.1. On 9.1 the fused kernel
# produces nonfinite gradients and the two-pass 128-row kernel overflows UB.
try:
    _USE_128_ROW_TILES = Version(str(get_cann_version())) >= Version("9.2.1")
except InvalidVersion:
    _USE_128_ROW_TILES = False


@triton.jit(do_not_specialize=["seq", "heads"])
def _ascend_flash_bwd_init(
    K,
    K32,
    DK,
    DV,
    seq,
    heads,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bh = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, D)
    dst = (bh * seq + rows[:, None]) * D + cols[None, :]
    if K32 is not None:
        # Reuse the converted keys across all query blocks of this head.
        base = ((bh // heads) * seq * heads + bh % heads) * D
        src = base + rows[:, None] * heads * D + cols[None, :]
        tl.store(K32 + dst, tl.load(K + src).to(tl.float32))
    tl.store(DK + dst, 0.0)
    tl.store(DV + dst, 0.0)


@triton.jit(do_not_specialize=["seq", "heads", "scale"])
def _ascend_flash_bwd_fused(
    Q,
    K,
    V,
    OUT,
    DO,
    K32,
    LSE,
    DQ,
    DK,
    DV,
    seq,
    heads,
    scale,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A query tile owns dQ. Reuse each probability and score derivative for
    # dV and dK before moving to the next tile. Only the diagonal needs a mask.
    block = tl.program_id(0)
    bh = tl.program_id(1)
    base = ((bh // heads) * seq * heads + bh % heads) * D
    rows = block * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    qi = base + rows[:, None] * heads * D + d[None, :]
    q = tl.load(Q + qi)
    grad = tl.load(DO + qi)
    q32 = q.to(tl.float32)
    grad32 = grad.to(tl.float32)
    lse = tl.load(LSE + bh * seq + rows)
    out = tl.load(OUT + qi)
    delta = tl.sum(out.to(tl.float32) * grad32, 1)
    dq = tl.full((BLOCK, D), 0, tl.float32)
    end = block + 1 if CAUSAL else seq // BLOCK
    for tile in range(end):
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        ki = base + cols[:, None] * heads * D + d[None, :]
        dst = (bh * seq + cols[:, None]) * D + d[None, :]
        k = tl.load(K + ki)
        v = tl.load(V + ki)
        scores = tl.dot(q, tl.trans(k))
        p = tl.where(
            tl.abs(lse[:, None]) == float("inf"),
            0.0,
            tl.exp(scores * scale - lse[:, None]),
        )
        if CAUSAL:
            if tile == block:
                p = tl.where(rows[:, None] >= cols[None, :], p, 0.0)
        dv = tl.dot(tl.trans(p), grad32, input_precision="ieee")
        tl.atomic_add(DV + dst, dv, sem="relaxed")
        dp = tl.dot(grad, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds), q32, input_precision="ieee")
        tl.atomic_add(DK + dst, dk, sem="relaxed")
        k32 = k.to(tl.float32) if K32 is None else tl.load(K32 + dst)
        dq = tl.dot(ds, k32, dq, input_precision="ieee")
    tl.store(DQ + qi, dq * scale)


@triton.jit(do_not_specialize=["seq", "heads", "scale"])
def _ascend_flash_bwd_finish(
    DK32,
    DV32,
    DK,
    DV,
    seq,
    heads,
    scale,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Reduce in contiguous head-major FP32 storage, then round once to BSHD.
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bh = tl.program_id(1)
    base = ((bh // heads) * seq * heads + bh % heads) * D
    d = tl.arange(0, D)
    dst = base + rows[:, None] * heads * D + d[None, :]
    src = (bh * seq + rows[:, None]) * D + d[None, :]
    tl.store(DK + dst, tl.load(DK32 + src) * scale)
    tl.store(DV + dst, tl.load(DV32 + src))


@triton.jit(do_not_specialize=["s", "heads", "scale", "causal"])
def _ascend_flash_bwd_aligned(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DX,
    DV,
    s,
    heads,
    scale,
    causal,
    D: tl.constexpr,
    KV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program owns a complete output tile. For dK/dV, reverse the
    # products so the output rows stay on the left throughout the loop.
    block = tl.program_id(0)
    bh = tl.program_id(1)
    base = ((bh // heads) * s * heads + bh % heads) * D
    rows = block * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, D)
    dst = base + rows[:, None] * heads * D + cols[None, :]
    if KV:
        x = tl.load(K + dst)
        y = tl.load(V + dst)
        dv = tl.full((BLOCK, D), 0, tl.float32)
        lo = tl.where(causal != 0, block, 0)
        hi = s // BLOCK
    else:
        x = tl.load(Q + dst)
        y = tl.load(DO + dst)
        out = tl.load(O + dst)
        delta = tl.sum(out.to(tl.float32) * y.to(tl.float32), 1)
        tl.store(DELTA + bh * s + rows, delta)
        lse = tl.load(LSE + bh * s + rows)
        lo = 0
        hi = tl.where(causal != 0, block + 1, s // BLOCK)
    dx = tl.full((BLOCK, D), 0, tl.float32)
    for tile in range(lo, hi):
        steps = tile * BLOCK + tl.arange(0, BLOCK)
        src = base + steps[:, None] * heads * D + cols[None, :]
        if KV:
            u = tl.load(Q + src)
            v = tl.load(DO + src)
            norm = tl.load(LSE + bh * s + steps)[None, :]
            correction = tl.load(DELTA + bh * s + steps)[None, :]
        else:
            u = tl.load(K + src)
            v = tl.load(V + src)
            norm = lse[:, None]
            correction = delta[:, None]
        scores = tl.dot(x, tl.trans(u))
        p = tl.where(tl.abs(norm) == float("inf"), 0.0, tl.exp(scores * scale - norm))
        if (causal != 0) & (block == tile):
            if KV:
                p = tl.where(rows[:, None] <= steps[None, :], p, 0.0)
            else:
                p = tl.where(rows[:, None] >= steps[None, :], p, 0.0)
        if KV:
            dv += tl.dot(p, v.to(tl.float32), input_precision="ieee")
        dp = tl.dot(y, tl.trans(v))
        ds = p * (dp - correction)
        if KV and D == 128:
            # Two 128x128 FP32 accumulators would occupy all of L0C.
            # Accumulate the transposed product outside the Cube accumulator.
            dx += tl.trans(
                tl.dot(tl.trans(u).to(tl.float32), tl.trans(ds), input_precision="ieee")
            )
        else:
            dx += tl.dot(ds, u.to(tl.float32), input_precision="ieee")
    tl.store(DX + dst, dx * scale)
    if KV:
        tl.store(DV + dst, dv)


@triton.jit
def _ascend_flash_bwd_dense_probability(q, k, lse, m, n, s, scale, wl, wr):
    scores = tl.dot(q, tl.trans(k))
    distance = m[:, None] - n[None, :]
    valid = (m[:, None] < s) & (n[None, :] < s)
    valid &= ((wl < 0) | (distance <= wl)) & ((wr < 0) | (distance >= -wr))
    valid &= (lse[:, None] != float("inf")) & (lse[:, None] != -float("inf"))
    return tl.where(valid, tl.exp(scores * scale - lse[:, None]), 0.0)


@triton.jit(do_not_specialize=["s", "heads", "wl", "wr", "scale"])
def _ascend_flash_bwd_dense_dq(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DQ,
    s,
    heads,
    wl,
    wr,
    scale,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    block = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = ((bh // heads) * s * heads + bh % heads) * D
    m = block * BM + tl.arange(0, BM)
    n = tl.arange(0, BN)
    d = tl.arange(0, D)
    qi = base + m[:, None] * heads * D + d[None, :]
    q = tl.load(Q + qi, m[:, None] < s, 0)
    do = tl.load(DO + qi, m[:, None] < s, 0)
    o = tl.load(O + qi, m[:, None] < s, 0).to(tl.float32)
    delta = tl.sum(o * do.to(tl.float32), 1)
    tl.store(DELTA + bh * s + m, delta, m < s)
    lse = tl.load(LSE + bh * s + m, m < s, float("inf"))
    dq = tl.full((BM, D), 0, tl.float32)
    lo = tl.where(wl < 0, 0, tl.maximum(0, block * BM - wl))
    hi = tl.where(wr < 0, s, tl.minimum(s, (block + 1) * BM + wr))
    for tile in range(lo // BN, tl.cdiv(hi, BN)):
        kn = tile * BN + n
        ki = base + kn[:, None] * heads * D + d[None, :]
        k = tl.load(K + ki, kn[:, None] < s, 0)
        v = tl.load(V + ki, kn[:, None] < s, 0)
        p = _ascend_flash_bwd_dense_probability(q, k, lse, m, kn, s, scale, wl, wr)
        dp = tl.dot(do, tl.trans(v))
        valid = (m[:, None] < s) & (kn[None, :] < s)
        ds = tl.where(valid, p * (tl.where(valid, dp, 0.0) - delta[:, None]), 0.0)
        dq += tl.dot(ds, k.to(tl.float32), input_precision="ieee")
    tl.store(DQ + qi, dq * scale, m[:, None] < s)


@triton.jit(do_not_specialize=["s", "heads", "wl", "wr", "scale"])
def _ascend_flash_bwd_dense_dkv(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    s,
    heads,
    wl,
    wr,
    scale,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    block = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = ((bh // heads) * s * heads + bh % heads) * D
    m = tl.arange(0, BM)
    n = block * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    ki = base + n[:, None] * heads * D + d[None, :]
    k = tl.load(K + ki, n[:, None] < s, 0)
    v = tl.load(V + ki, n[:, None] < s, 0)
    dk = tl.full((BN, D), 0, tl.float32)
    dv = tl.full((BN, D), 0, tl.float32)
    lo = tl.where(wr < 0, 0, tl.maximum(0, block * BN - wr))
    hi = tl.where(wl < 0, s, tl.minimum(s, (block + 1) * BN + wl))
    for tile in range(lo // BM, tl.cdiv(hi, BM)):
        qm = tile * BM + m
        qi = base + qm[:, None] * heads * D + d[None, :]
        q = tl.load(Q + qi, qm[:, None] < s, 0)
        do = tl.load(DO + qi, qm[:, None] < s, 0)
        delta = tl.load(DELTA + bh * s + qm, qm < s, 0.0)
        lse = tl.load(LSE + bh * s + qm, qm < s, float("inf"))
        p = _ascend_flash_bwd_dense_probability(q, k, lse, qm, n, s, scale, wl, wr)
        dp = tl.dot(do, tl.trans(v))
        valid = (qm[:, None] < s) & (n[None, :] < s)
        ds = tl.where(valid, p * (tl.where(valid, dp, 0.0) - delta[:, None]), 0.0)
        dk += tl.dot(tl.trans(ds), q.to(tl.float32), input_precision="ieee")
        dv += tl.dot(tl.trans(p), do.to(tl.float32), input_precision="ieee")
    tl.store(DK + ki, dk * scale, n[:, None] < s)
    tl.store(DV + ki, dv, n[:, None] < s)


@triton.jit
def _ascend_flash_bwd_dq_wide_k(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DQ,
    CQ,
    CK,
    RNG,
    threshold,
    drop_scale,
    keep_prob,
    sq_max,
    sk_max,
    total_q,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    scale,
    scale_log2,
    LSE_SCALE: tl.constexpr,
    LB: tl.constexpr,
    LH: tl.constexpr,
    LT: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    TOP_LEFT_CAUSAL: tl.constexpr,
    VARLEN: tl.constexpr,
    PADDED_LSE: tl.constexpr,
    DROPOUT: tl.constexpr,
    WIDE_SEQUENCE_INDICES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WRITE_DELTA: tl.constexpr = True,
    ASCEND_LEGACY_COMPILER: tl.constexpr = False,
    FULL_PRECISION: tl.constexpr = False,
):
    _aten_flash_bwd_dq(
        Q=Q,
        K=K,
        V=V,
        O=O,
        DO=DO,
        LSE=LSE,
        DELTA=DELTA,
        DQ=DQ,
        CQ=CQ,
        CK=CK,
        RNG=RNG,
        threshold=threshold,
        drop_scale=drop_scale,
        keep_prob=keep_prob,
        sq_max=sq_max,
        sk_max=sk_max,
        total_q=total_q,
        HQ=HQ,
        HK=HK,
        DIM=DIM,
        BD=BD,
        scale=scale,
        scale_log2=scale_log2,
        LSE_SCALE=LSE_SCALE,
        LB=LB,
        LH=LH,
        LT=LT,
        WL=WL,
        WR=WR,
        TOP_LEFT_CAUSAL=TOP_LEFT_CAUSAL,
        VARLEN=VARLEN,
        PADDED_LSE=PADDED_LSE,
        DROPOUT=DROPOUT,
        WIDE_SEQUENCE_INDICES=WIDE_SEQUENCE_INDICES,
        BM=BM,
        BN=64,
        WRITE_DELTA=WRITE_DELTA,
        ASCEND_LEGACY_COMPILER=ASCEND_LEGACY_COMPILER,
        FULL_PRECISION=FULL_PRECISION,
    )


@triton.jit
def _ascend_compensated_delta(
    o, do, OUT_PTR, DO_PTR, base, rows, DIM: tl.constexpr, BM: tl.constexpr
):
    return tl.sum(o * do.to(tl.float32), 1)


@triton.jit
def _ascend_compensated_probability(
    q,
    k,
    lse,
    m,
    n,
    sq,
    sk,
    scale,
    scale_log2,
    LSE_SCALE: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    TOP_LEFT_CAUSAL: tl.constexpr,
):
    scores = tl.dot(q, tl.trans(k))
    offset = 0 if TOP_LEFT_CAUSAL else sk - sq
    distance = m[:, None] + offset - n[None, :]
    valid = (m[:, None] < sq) & (n[None, :] < sk)
    if WL >= 0:
        valid &= distance <= WL
    if WR >= 0:
        valid &= distance >= -WR
    # Native forward uses +inf for empty rows; mathematical oracles may use -inf.
    valid &= (lse[:, None] != float("inf")) & (lse[:, None] != -float("inf"))
    if scale_log2 is None:
        x = scores * scale
        y = -lse[:, None]
        argument = x + y
        part = argument - x
        error = (x - (argument - part)) + (y - part)
        value = tl.exp(argument)
        probability = tl.fma(value, error, value)
    else:
        # PyTorch FlashAttention builds with UNFUSE_FMA and rounds the
        # host-computed scale*log2(e) once before reconstructing probabilities.
        probability = tl.exp2(scores * scale_log2 - lse[:, None] * LSE_SCALE)
    return tl.where(valid, probability, 0.0)


@triton.jit
def _ascend_compensated_dot(a, b):
    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")


@triton.jit
def _ascend_compensated_flash_bwd_dq(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DQ,
    CQ,
    CK,
    RNG,
    threshold,
    drop_scale,
    keep_prob,
    sq_max,
    sk_max,
    total_q,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    scale,
    scale_log2,
    LSE_SCALE: tl.constexpr,
    LB: tl.constexpr,
    LH: tl.constexpr,
    LT: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    TOP_LEFT_CAUSAL: tl.constexpr,
    VARLEN: tl.constexpr,
    PADDED_LSE: tl.constexpr,
    DROPOUT: tl.constexpr,
    WIDE_SEQUENCE_INDICES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WRITE_DELTA: tl.constexpr = True,
    ASCEND_LEGACY_COMPILER: tl.constexpr = False,
    FULL_PRECISION: tl.constexpr = False,
):
    block = tl.program_id(0)
    if WIDE_SEQUENCE_INDICES:
        block = block.to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    if VARLEN:
        q0 = tl.load(CQ + batch).to(tl.int64)
        k0 = tl.load(CK + batch).to(tl.int64)
        sq = tl.load(CQ + batch + 1).to(tl.int64) - q0
        sk = tl.load(CK + batch + 1).to(tl.int64) - k0
        lbase = head * LH + q0 * LT
        if PADDED_LSE:
            lbase = batch * LB + head * LH
    else:
        sq, sk = sq_max, sk_max
        if WIDE_SEQUENCE_INDICES:
            sq, sk = tl.cast(sq, tl.int64), tl.cast(sk, tl.int64)
        q0, k0 = batch * sq, batch * sk
        lbase = batch * LB + head * LH
    m = (block * BM + tl.arange(0, BM)).to(tl.int64)
    n = tl.arange(0, BN).to(tl.int64)
    d = tl.arange(0, BD)
    qi = ((q0 + m[:, None]) * HQ + head) * DIM + d[None, :]
    qm = (m[:, None] < sq) & (d[None, :] < DIM)
    q = tl.load(Q + qi, qm, 0)
    do = tl.load(DO + qi, qm, 0)
    o = tl.load(O + qi, qm, 0).to(tl.float32)
    delta = (
        _ascend_compensated_delta(
            o, do, O, DO, ((q0 + m) * HQ + head) * DIM, m < sq, DIM, BM
        )
        * keep_prob
    )
    if WRITE_DELTA:
        tl.store(DELTA + head * total_q + q0 + m, delta, m < sq)
    lse = tl.load(LSE + lbase + m * LT, m < sq, float("inf"))
    dq = tl.full((BM, BD), 0, tl.float32)
    lo = 0
    hi = sk
    offset = 0 if TOP_LEFT_CAUSAL else sk - sq
    if not ASCEND_LEGACY_COMPILER:
        if WL >= 0:
            lo = tl.maximum(0, block * BM + offset - WL)
        if WR >= 0:
            hi = tl.minimum(sk, (block + 1) * BM + offset + WR)
    for tile in range(lo // BN, tl.cdiv(tl.maximum(hi, 0), BN)):
        kn = tile * BN + n
        ki = ((k0 + kn[:, None]) * HK + head // (HQ // HK)) * DIM + d[None, :]
        km = (kn[:, None] < sk) & (d[None, :] < DIM)
        k = tl.load(K + ki, km, 0)
        v = tl.load(V + ki, km, 0)
        p = _ascend_compensated_probability(
            q,
            k,
            lse,
            m,
            kn,
            sq,
            sk,
            scale,
            scale_log2,
            LSE_SCALE,
            WL,
            WR,
            TOP_LEFT_CAUSAL,
        )
        dp = tl.dot(do, tl.trans(v))
        # Clear invalid lanes before subsequent products.
        dp_valid = (m[:, None] < sq) & (kn[None, :] < sk)
        if ASCEND_LEGACY_COMPILER:
            dp_valid |= dp == 0.0
        dp = tl.where(dp_valid, dp, 0.0)
        if DROPOUT:
            dp *= _aten_flash_dropout(RNG, batch, head, m, kn, HQ, threshold, 1.0)
        ds = p * (dp - delta[:, None])
        ds_valid = (m[:, None] < sq) & (kn[None, :] < sk)
        if ASCEND_LEGACY_COMPILER:
            ds_valid |= ds == 0.0
        ds = tl.where(ds_valid, ds, 0.0)
        dq += _ascend_compensated_dot(ds, k)
    tl.store(DQ + qi, tl.where(sk > 0, dq * (scale * drop_scale), 0.0), qm)


@triton.jit
def _ascend_compensated_flash_bwd_dkv(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    CQ,
    CK,
    RNG,
    threshold,
    drop_scale,
    keep_prob,
    sq_max,
    sk_max,
    total_q,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    scale,
    scale_log2,
    LSE_SCALE: tl.constexpr,
    LB: tl.constexpr,
    LH: tl.constexpr,
    LT: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    TOP_LEFT_CAUSAL: tl.constexpr,
    VARLEN: tl.constexpr,
    PADDED_LSE: tl.constexpr,
    DROPOUT: tl.constexpr,
    WIDE_SEQUENCE_INDICES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_OFFSET: tl.constexpr = 0,
    COMPUTE_DELTA: tl.constexpr = False,
    ASCEND_LEGACY_COMPILER: tl.constexpr = False,
    FULL_PRECISION: tl.constexpr = False,
):
    block = tl.program_id(0)
    if WIDE_SEQUENCE_INDICES:
        block = block.to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    head_k = tl.program_id(2).to(tl.int64) - HEAD_OFFSET
    if VARLEN:
        q0 = tl.load(CQ + batch).to(tl.int64)
        k0 = tl.load(CK + batch).to(tl.int64)
        sq = tl.load(CQ + batch + 1).to(tl.int64) - q0
        sk = tl.load(CK + batch + 1).to(tl.int64) - k0
        lbase = q0 * LT
        if PADDED_LSE:
            lbase = batch * LB
    else:
        sq, sk = sq_max, sk_max
        if WIDE_SEQUENCE_INDICES:
            sq, sk = tl.cast(sq, tl.int64), tl.cast(sk, tl.int64)
        q0, k0 = batch * sq, batch * sk
        lbase = batch * LB
    m = tl.arange(0, BM).to(tl.int64)
    n = (block * BN + tl.arange(0, BN)).to(tl.int64)
    d = tl.arange(0, BD)
    ki = ((k0 + n[:, None]) * HK + head_k) * DIM + d[None, :]
    km = (n[:, None] < sk) & (d[None, :] < DIM)
    k = tl.load(K + ki, km, 0)
    v = tl.load(V + ki, km, 0)
    dk = tl.full((BN, BD), 0, tl.float32)
    dv = tl.full((BN, BD), 0, tl.float32)
    lo = 0
    hi = sq
    offset = 0 if TOP_LEFT_CAUSAL else sk - sq
    if not ASCEND_LEGACY_COMPILER:
        if WR >= 0:
            lo = tl.maximum(0, block * BN - offset - WR)
        if WL >= 0:
            hi = tl.minimum(sq, (block + 1) * BN - offset + WL)
    # Keep all query-head contributions in FP32 through the GQA reduction,
    # in fixed order without expanded KV workspace or atomics.
    for group in range(HQ // HK):
        head = head_k * (HQ // HK) + group
        dk_head = tl.full((BN, BD), 0, tl.float32)
        dv_head = tl.full((BN, BD), 0, tl.float32)
        for tile in range(lo // BM, tl.cdiv(tl.maximum(hi, 0), BM)):
            qm = tile * BM + m
            qi = ((q0 + qm[:, None]) * HQ + head) * DIM + d[None, :]
            mask = (qm[:, None] < sq) & (d[None, :] < DIM)
            q = tl.load(Q + qi, mask, 0)
            do = tl.load(DO + qi, mask, 0)
            if COMPUTE_DELTA:
                o = tl.load(O + qi, mask, 0).to(tl.float32)
                delta = (
                    _ascend_compensated_delta(
                        o, do, O, DO, ((q0 + qm) * HQ + head) * DIM, qm < sq, DIM, BM
                    )
                    * keep_prob
                )
            else:
                delta = tl.load(DELTA + head * total_q + q0 + qm, qm < sq, 0)
            lse = tl.load(LSE + lbase + head * LH + qm * LT, qm < sq, float("inf"))
            p = _ascend_compensated_probability(
                q,
                k,
                lse,
                qm,
                n,
                sq,
                sk,
                scale,
                scale_log2,
                LSE_SCALE,
                WL,
                WR,
                TOP_LEFT_CAUSAL,
            )
            dp = tl.dot(do, tl.trans(v))
            dp_valid = (qm[:, None] < sq) & (n[None, :] < sk)
            if ASCEND_LEGACY_COMPILER:
                dp_valid |= dp == 0.0
            dp = tl.where(dp_valid, dp, 0.0)
            p_drop = p
            if DROPOUT:
                keep = _aten_flash_dropout(RNG, batch, head, qm, n, HQ, threshold, 1.0)
                dp *= keep
                p_drop = p * keep
            ds = p * (dp - delta[:, None])
            ds_valid = (qm[:, None] < sq) & (n[None, :] < sk)
            if ASCEND_LEGACY_COMPILER:
                ds_valid |= ds == 0.0
            ds = tl.where(ds_valid, ds, 0.0)
            dk_head += _ascend_compensated_dot(tl.trans(ds), q)
            dv_head += _ascend_compensated_dot(tl.trans(p_drop), do)
        dk += dk_head * (scale * drop_scale)
        dv += dv_head * drop_scale
    tl.store(DK + ki, tl.where(sq > 0, dk, 0.0), km)
    tl.store(DV + ki, tl.where(sq > 0, dv, 0.0), km)


@triton.jit
def _ascend_flash_bwd_short(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DQ,
    DK,
    DV,
    sq,
    sk,
    hq,
    hk,
    dim,
    wl,
    wr,
    scale,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Small dense sequences fit in vector memory. Share this kernel across
    # head dimensions and windows instead of compiling a pair of Cube kernels.
    job = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BD)
    rows = tl.arange(0, ROWS)
    if job < sq * hq:
        m = job // hq
        head = job % hq
        kv_head = head // (hq // hk)
        qi = ((batch * sq + m) * hq + head) * dim + cols
        q = tl.load(Q + qi, cols < dim, 0).to(tl.float32)
        o = tl.load(O + qi, cols < dim, 0).to(tl.float32)
        do = tl.load(DO + qi, cols < dim, 0).to(tl.float32)
        lse = tl.load(LSE + (batch * hq + head) * sq + m)
        delta = tl.sum(o * do, 0)
        dq = tl.full((BD,), 0, tl.float32)
        for start in range(0, sk, ROWS):
            n = start + rows
            ki = ((batch * sk + n[:, None]) * hk + kv_head) * dim + cols[None, :]
            valid = (n[:, None] < sk) & (cols[None, :] < dim)
            k = tl.load(K + ki, valid, 0).to(tl.float32)
            v = tl.load(V + ki, valid, 0).to(tl.float32)
            offset = m + sk - sq - n
            keep = (n < sk) & ((wl < 0) | (offset <= wl)) & ((wr < 0) | (offset >= -wr))
            p = tl.where(
                keep & (tl.abs(lse) != float("inf")),
                tl.exp(tl.sum(k * q[None, :], 1) * scale - lse),
                0.0,
            )
            ds = p * (tl.sum(v * do[None, :], 1) - delta)
            dq += tl.sum(ds[:, None] * k, 0)
        tl.store(DQ + qi, dq * scale, cols < dim)
    else:
        kv_job = job - sq * hq
        n = kv_job // hk
        kv_head = kv_job % hk
        ki = ((batch * sk + n) * hk + kv_head) * dim + cols
        k = tl.load(K + ki, cols < dim, 0).to(tl.float32)
        v = tl.load(V + ki, cols < dim, 0).to(tl.float32)
        dk = tl.full((BD,), 0, tl.float32)
        dv = tl.full((BD,), 0, tl.float32)
        for group in range(hq // hk):
            head = kv_head * (hq // hk) + group
            for start in range(0, sq, ROWS):
                m = start + rows
                qi = ((batch * sq + m[:, None]) * hq + head) * dim + cols[None, :]
                valid = (m[:, None] < sq) & (cols[None, :] < dim)
                q = tl.load(Q + qi, valid, 0).to(tl.float32)
                o = tl.load(O + qi, valid, 0).to(tl.float32)
                do = tl.load(DO + qi, valid, 0).to(tl.float32)
                lse = tl.load(LSE + (batch * hq + head) * sq + m, m < sq, float("inf"))
                delta = tl.sum(o * do, 1)
                offset = m + sk - sq - n
                keep = (
                    (m < sq)
                    & ((wl < 0) | (offset <= wl))
                    & ((wr < 0) | (offset >= -wr))
                )
                p = tl.where(
                    keep & (tl.abs(lse) != float("inf")),
                    tl.exp(tl.sum(q * k[None, :], 1) * scale - lse),
                    0.0,
                )
                ds = p * (tl.sum(do * v[None, :], 1) - delta)
                dk += tl.sum(ds[:, None] * q, 0)
                dv += tl.sum(p[:, None] * do, 0)
        tl.store(DK + ki, dk * scale, cols < dim)
        tl.store(DV + ki, dv, cols < dim)


def flash_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    rng_state,
    unused,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
):
    logger.debug("GEMS_ASCEND FLASH_ATTENTION_BACKWARD")
    dense_inputs = (
        triton.__version__ == "3.5.1"
        and query.ndim == key.ndim == 4
        and dropout_p == 0.0
        and cum_seq_q is None
        and cum_seq_k is None
        and max_q >= 0
        and max_k >= 0
        and query.shape == out.shape == grad_out.shape
        and key.shape == value.shape
        and query.shape[0] == key.shape[0] > 0
        and query.shape[-1] == key.shape[-1]
        and query.shape[2] >= key.shape[2] > 0
        and query.shape[2] % key.shape[2] == 0
        and query.dtype in (torch.float16, torch.bfloat16)
        and all(t.dtype == query.dtype for t in (key, value, out, grad_out))
        and logsumexp.dtype == torch.float32
        and logsumexp.shape == (query.shape[0], query.shape[2], query.shape[1])
        and all(
            t.device == query.device and t.is_contiguous()
            for t in (query, key, value, out, grad_out, logsumexp)
        )
    )
    if (
        dense_inputs
        and 0 < query.shape[1] <= 64
        and 0 < key.shape[1] <= 64
        and 0 < query.shape[-1] <= 256
        and query.shape[-1] % 8 == 0
        and query.shape[1] * query.shape[2] + key.shape[1] * key.shape[2] < 2**31
        and query.shape[0] <= 65535
        # Keep the compensated D256 FP16 probability reconstruction below.
        and (query.dtype != torch.float16 or query.shape[-1] != 256)
    ):
        batch, sq, hq, dim = query.shape
        _, sk, hk, _ = key.shape
        wl = (
            -1
            if window_size_left is None or window_size_left >= sk
            else window_size_left
        )
        wr = 0 if is_causal else window_size_right
        wr = -1 if wr is None or wr >= sk else wr
        dq, dk, dv = (torch.empty_like(t) for t in (query, key, value))
        with torch_device_fn.device(query.device):
            _ascend_flash_bwd_short[(sq * hq + sk * hk, batch)](
                query,
                key,
                value,
                out,
                grad_out,
                logsumexp,
                dq,
                dk,
                dv,
                sq,
                sk,
                hq,
                hk,
                dim,
                wl,
                wr,
                dim**-0.5 if scale is None else scale,
                BD=256,
                ROWS=8,
            )
        return dq, dk, dv
    # Use complete tiles for unwindowed MHA. Retain the masked causal
    # kernels for tails and bound the int32 offsets and launch dimensions.
    full_tiles = (
        _USE_128_ROW_TILES
        and dense_inputs
        and query.shape[1] % 128 == 0
        and window_size_right is None
    )
    if (
        dense_inputs
        and query.shape == key.shape
        and 512 <= query.shape[1] <= 8192
        and (query.shape[-1] == 128 or (_USE_128_ROW_TILES and query.shape[-1] == 64))
        and max_q == max_k == query.shape[1]
        and query.numel() < 2**31
        and query.shape[0] * query.shape[2] <= 65535
        and (is_causal or full_tiles)
        and window_size_left is None
    ):
        batch, seq, heads, dim = query.shape
        dq, dk, dv = (torch.empty_like(t) for t in (query, key, value))
        sm_scale = dim**-0.5 if scale is None else scale
        # Atomic reductions share contiguous FP32 dK/dV buffers. Only the
        # full traversal amortizes packing K. Cap temporary storage at 1 GiB
        # and keep the two-pass path for deterministic reductions.
        workspace_bytes = query.numel() * (2 if is_causal else 3) * 4
        if (
            full_tiles
            and workspace_bytes <= 1 << 30
            and not torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: reads a runtime flag
        ):
            shape = (batch * heads, seq, dim)
            dk32 = torch.empty(shape, device=query.device, dtype=torch.float32)
            dv32 = torch.empty_like(dk32)
            k32 = None if is_causal else torch.empty_like(dk32)
            block = 128
            grid = (seq // block, batch * heads)
            options = (
                dict(
                    set_workspace_multibuffer=2,
                    limit_auto_multi_buffer_only_for_local_buffer=False,
                )
                if is_causal
                else {}
            )
            with torch_device_fn.device(query.device):
                _ascend_flash_bwd_init[grid](
                    key, k32, dk32, dv32, seq, heads, D=dim, BLOCK=block
                )
                _ascend_flash_bwd_fused[grid](
                    query,
                    key,
                    value,
                    out,
                    grad_out,
                    k32,
                    logsumexp,
                    dq,
                    dk32,
                    dv32,
                    seq,
                    heads,
                    sm_scale,
                    D=dim,
                    CAUSAL=is_causal,
                    BLOCK=block,
                    **options,
                )
                _ascend_flash_bwd_finish[grid](
                    dk32, dv32, dk, dv, seq, heads, sm_scale, D=dim, BLOCK=block
                )
            return dq, dk, dv
        delta = torch.empty(
            (batch, heads, seq), device=query.device, dtype=torch.float32
        )
        if full_tiles:
            grid = (seq // 128, batch * heads)
            with torch_device_fn.device(query.device):
                for kv in (False, True):
                    _ascend_flash_bwd_aligned[grid](
                        query,
                        key,
                        value,
                        out,
                        grad_out,
                        logsumexp,
                        delta,
                        dk if kv else dq,
                        dv,
                        seq,
                        heads,
                        sm_scale,
                        int(is_causal),
                        D=dim,
                        KV=kv,
                        BLOCK=128,
                        set_workspace_multibuffer=2,
                        limit_auto_multi_buffer_only_for_local_buffer=False,
                    )
            return dq, dk, dv
        block = 64
        grid = (triton.cdiv(seq, block), batch * heads)
        with torch_device_fn.device(query.device):
            _ascend_flash_bwd_dense_dq[grid](
                query,
                key,
                value,
                out,
                grad_out,
                logsumexp,
                delta,
                dq,
                seq,
                heads,
                -1,
                0,
                sm_scale,
                D=dim,
                BM=block,
                BN=block,
            )
            _ascend_flash_bwd_dense_dkv[grid](
                query,
                key,
                value,
                grad_out,
                logsumexp,
                delta,
                dk,
                dv,
                seq,
                heads,
                -1,
                0,
                sm_scale,
                D=dim,
                BM=block,
                BN=block,
            )
        return dq, dk, dv
    kernels = None
    tile = None
    # The larger tile is validated on the modern CANN compiler for dense MHA.
    # D128 causal DQ needs a narrower query tile to fit the unified buffer.
    if (
        triton.__version__ == "3.5.1"
        and query.ndim == 4
        and key.ndim == 4
        and query.shape[2] == key.shape[2]
        and query.shape[-1] in (64, 128)
        and min(query.shape[1], key.shape[1]) >= 256
        and dropout_p == 0.0
        and window_size_left is None
        and window_size_right is None
    ):
        if query.shape[-1] == 128 and is_causal:
            kernels = (_ascend_flash_bwd_dq_wide_k, _aten_flash_bwd_dkv)
        else:
            tile = 64
    # Compensate probability reconstruction for D256 FP16 cancellation.
    if (
        triton.__version__ in ("3.2.0", "3.5.1")
        and query.ndim in (3, 4)
        and query.shape[-1] == 256
        and query.dtype == torch.float16
        and dropout_p == 0.0
    ):
        kernels = (_ascend_compensated_flash_bwd_dq, _ascend_compensated_flash_bwd_dkv)
    # Packed forward saves [heads, tokens]. Some backward callers materialize
    # a token-major copy. Only adapt that unambiguous, contiguous FP32 layout.
    # A square LSE always follows the canonical head-major contract.
    if (
        query.ndim == 3
        and query.shape[0] != query.shape[1]
        and logsumexp.dtype == torch.float32
        and logsumexp.shape == query.shape[:2]
        and logsumexp.is_contiguous()
    ):
        logger.debug("Ascend packed backward: view token-major LSE as [heads, tokens]")
        logsumexp = logsumexp.transpose(0, 1)
    return _aten_flash_backward(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        rng_state,
        unused,
        scale=scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        _full_precision=True,
        _kernel_override=kernels,
        _tile_override=tile,
    )
