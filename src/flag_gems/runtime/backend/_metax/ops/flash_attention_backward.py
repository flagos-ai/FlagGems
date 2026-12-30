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


"""MetaX FlashAttention backward with split P/dS and FP32 GQA accumulation."""

import ctypes
import functools
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops.flash_attention_backward import _aten_flash_backward
from flag_gems.ops.flash_kernel import apply_dropout

logger = logging.getLogger(__name__)


@triton.jit
def _metax_keep(RNG, batch, head, m, n, sk, HQ: tl.constexpr, threshold):
    # Reuse the forward's four-key Philox layout, including the sequence-local
    # key length. Replaying on ones yields the unscaled keep mask.
    return apply_dropout(
        tl.full((m.shape[0], n.shape[0]), 1.0, tl.float32),
        tl.min(m, 0),
        tl.min(n, 0),
        sk,
        batch,
        head,
        tl.load(RNG).to(tl.uint64),
        tl.load(RNG + 1).to(tl.uint64),
        threshold,
        True,
        False,
        HQ,
        m.shape[0],
        n.shape[0],
    )


@triton.jit
def _metax_two_sum(ah, al, bh, bl):
    total = ah + bh
    part = total - ah
    error = (ah - (total - part)) + (bh - part)
    error = error + (al + bl)
    high = total + error
    part2 = high - total
    low = (total - (high - part2)) + (error - part2)
    return high, low


@triton.jit
def _metax_delta(
    o, do, OUT_PTR, DO_PTR, base, rows, DIM: tl.constexpr, BM: tl.constexpr
):
    product = o * do.to(tl.float32)
    high, low = tl.reduce(
        (product, tl.full(product.shape, 0, tl.float32)), 1, _metax_two_sum
    )
    return high + low


@triton.jit
def _metax_accurate_dp(DO, V, qbase, vbase, qmask, vmask, DIM: tl.constexpr):
    high = tl.full((qbase.shape[0], vbase.shape[0]), 0, tl.float32)
    low = tl.full((qbase.shape[0], vbase.shape[0]), 0, tl.float32)
    for block in range(tl.cdiv(DIM, 16)):
        d = block * 16 + tl.arange(0, 16)
        a = tl.load(
            DO + qbase[:, None] + d[None, :], qmask[:, None] & (d[None, :] < DIM), 0
        ).to(tl.float32)
        b = tl.load(
            V + vbase[:, None] + d[None, :], vmask[:, None] & (d[None, :] < DIM), 0
        ).to(tl.float32)
        product = a[:, None, :] * b[None, :, :]
        ph, pl = tl.reduce(
            (product, tl.full(product.shape, 0, tl.float32)), 2, _metax_two_sum
        )
        high, low = _metax_two_sum(high, low, ph, pl)
    return high + low


@triton.jit
def _metax_probability(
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
        value = libdevice.exp(argument)
        probability = tl.fma(value, error, value)
    else:
        # PyTorch FlashAttention builds with UNFUSE_FMA and rounds the
        # host-computed scale*log2(e) once before reconstructing probabilities.
        probability = tl.exp2(scores * scale_log2 - lse[:, None] * LSE_SCALE)
    return tl.where(valid, probability, 0.0)


@triton.jit
def _metax_log_scale_dot(a, b):
    if b.dtype == tl.float16:
        # Normalize each row by an exact power of two before conversion.
        # Normalize the residual independently to preserve small products even
        # when the original row spans more than the FP16 exponent range.
        peak = tl.maximum(tl.max(tl.abs(a), 1), 1.0e-30)
        exponent = tl.floor(tl.log2(peak)) - 14.0
        factor = tl.exp2(-exponent)
        hi = (a * factor[:, None]).to(tl.float16)
        residual = a - hi.to(tl.float32) * tl.exp2(exponent)[:, None]
        low_peak = tl.maximum(tl.max(tl.abs(residual), 1), 1.0e-30)
        low_exponent = tl.floor(tl.log2(low_peak)) - 14.0
        lo = (residual * tl.exp2(-low_exponent)[:, None]).to(tl.float16)
        result = tl.dot(hi, b) * tl.exp2(exponent)[:, None]
        result += tl.dot(lo, b) * tl.exp2(low_exponent)[:, None]
    else:
        hi = a.to(b.dtype)
        lo = (a - hi.to(tl.float32)).to(b.dtype)
        residual = ((a - hi.to(tl.float32)) - lo.to(tl.float32)).to(b.dtype)
        result = tl.dot(hi, b) + tl.dot(lo, b) + tl.dot(residual, b)
    return result


@triton.jit
def _metax_split_dot(a, b, LOG_SCALE: tl.constexpr):
    if LOG_SCALE:
        return _metax_log_scale_dot(a, b)
    if b.dtype == tl.float16:
        # Normalize each row by an exact power of two before conversion.
        # Normalize the residual independently to preserve small products even
        # when the original row spans more than the FP16 exponent range.
        peak = tl.maximum(tl.max(tl.abs(a), 1), 1.0e-30)
        # peak is a finite positive normal float after the 1e-30 clamp.
        # Read its unbiased binary exponent directly, then build exact normal
        # powers of two. This removes log2/exp2 from the normalization path.
        exponent = ((peak.to(tl.int32, bitcast=True) >> 23) & 255) - 141
        factor = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
        inverse = ((127 + exponent) << 23).to(tl.float32, bitcast=True)
        hi = (a * factor[:, None]).to(tl.float16)
        residual = a - hi.to(tl.float32) * inverse[:, None]
        low_peak = tl.maximum(tl.max(tl.abs(residual), 1), 1.0e-30)
        low_exponent = ((low_peak.to(tl.int32, bitcast=True) >> 23) & 255) - 141
        low_factor = ((127 - low_exponent) << 23).to(tl.float32, bitcast=True)
        low_inverse = ((127 + low_exponent) << 23).to(tl.float32, bitcast=True)
        lo = (residual * low_factor[:, None]).to(tl.float16)
        result = tl.dot(hi, b) * inverse[:, None]
        result += tl.dot(lo, b) * low_inverse[:, None]
    else:
        hi = a.to(b.dtype)
        lo = (a - hi.to(tl.float32)).to(b.dtype)
        residual = ((a - hi.to(tl.float32)) - lo.to(tl.float32)).to(b.dtype)
        result = tl.dot(hi, b) + tl.dot(lo, b) + tl.dot(residual, b)
    return result


@triton.jit
def _metax_flash_bwd_dq(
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
        _metax_delta(o, do, O, DO, ((q0 + m) * HQ + head) * DIM, m < sq, DIM, BM)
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
        p = _metax_probability(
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
        if DIM == 256:
            dp = _metax_accurate_dp(
                DO,
                V,
                ((q0 + m) * HQ + head) * DIM,
                ((k0 + kn) * HK + head // (HQ // HK)) * DIM,
                m < sq,
                kn < sk,
                DIM,
            )
        else:
            dp = tl.dot(do, tl.trans(v))
        # Clear invalid lanes before subsequent products.
        dp_valid = (m[:, None] < sq) & (kn[None, :] < sk)
        if ASCEND_LEGACY_COMPILER:
            dp_valid |= dp == 0.0
        dp = tl.where(dp_valid, dp, 0.0)
        if DROPOUT:
            dp *= _metax_keep(RNG, batch, head, m, kn, sk, HQ, threshold)
        ds = p * (dp - delta[:, None])
        ds_valid = (m[:, None] < sq) & (kn[None, :] < sk)
        if ASCEND_LEGACY_COMPILER:
            ds_valid |= ds == 0.0
        ds = tl.where(ds_valid, ds, 0.0)
        dq += _metax_split_dot(ds, k, DIM == 128 and WR == 0)
    tl.store(DQ + qi, tl.where(sk > 0, dq * (scale * drop_scale), 0.0), qm)


@triton.jit
def _metax_flash_bwd_dkv(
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
                    _metax_delta(
                        o, do, O, DO, ((q0 + qm) * HQ + head) * DIM, qm < sq, DIM, BM
                    )
                    * keep_prob
                )
            else:
                delta = tl.load(DELTA + head * total_q + q0 + qm, qm < sq, 0)
            lse = tl.load(LSE + lbase + head * LH + qm * LT, qm < sq, float("inf"))
            p = _metax_probability(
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
            if DIM == 256:
                dp = _metax_accurate_dp(
                    DO,
                    V,
                    ((q0 + qm) * HQ + head) * DIM,
                    ((k0 + n) * HK + head_k) * DIM,
                    qm < sq,
                    n < sk,
                    DIM,
                )
            else:
                dp = tl.dot(do, tl.trans(v))
            dp_valid = (qm[:, None] < sq) & (n[None, :] < sk)
            if ASCEND_LEGACY_COMPILER:
                dp_valid |= dp == 0.0
            dp = tl.where(dp_valid, dp, 0.0)
            p_drop = p
            if DROPOUT:
                keep = _metax_keep(RNG, batch, head, qm, n, sk, HQ, threshold)
                dp *= keep
                p_drop = p * keep
            ds = p * (dp - delta[:, None])
            ds_valid = (qm[:, None] < sq) & (n[None, :] < sk)
            if ASCEND_LEGACY_COMPILER:
                ds_valid |= ds == 0.0
            ds = tl.where(ds_valid, ds, 0.0)
            dk_head += _metax_split_dot(tl.trans(ds), q, DIM == 128 and WR == 0)
            dv_head += _metax_split_dot(tl.trans(p_drop), do, DIM == 128 and WR == 0)
        dk += dk_head * (scale * drop_scale)
        dv += dv_head * drop_scale
    tl.store(DK + ki, tl.where(sq > 0, dk, 0.0), km)
    tl.store(DV + ki, tl.where(sq > 0, dv, 0.0), km)


# The C550 MMA accumulator has four values per lane. Store the two
# orientations of each moving operand in that order once, outside the
# quadratic loop. V is only used by the score product.
@triton.jit
def _c550_pack(Q, K, V, Out, DO, LSE, M, Stats, S, H, D: tl.constexpr):
    bh = tl.program_id(1)
    heads = tl.num_programs(1)
    r = tl.program_id(0) * 16 + tl.arange(0, 16)
    d = tl.arange(0, D)
    addr = ((bh // H * S + r[:, None]) * H + bh % H) * D + d[None, :]
    q, k = tl.load(Q + addr), tl.load(K + addr)
    v, o = tl.load(V + addr), tl.load(Out + addr)
    g = tl.load(DO + addr)
    lse = tl.load(LSE + bh * S + r)
    delta = tl.sum(o.to(tl.float32) * g.to(tl.float32), 1)
    lse = tl.where(lse == -float("inf"), float("inf"), lse)
    tl.store(Stats + bh * S + r, lse * 1.4426950408889634)
    tl.store(Stats + (heads + bh) * S + r, delta)
    if q.dtype == tl.float16:
        peak = tl.max(tl.maximum(tl.abs(v), tl.abs(o))).to(tl.float32)
        bound = tl.max(tl.sum(tl.abs(g).to(tl.float32), 1))
        limits = Stats + 2 * heads * S
        tl.atomic_max(limits + bh, peak, sem="relaxed")
        tl.atomic_max(limits + heads + bh, bound, sem="relaxed")

    # Pair adjacent 16x16 tiles for one 128-bit load per lane.
    tile = bh * S * D + r[:, None] // 16 * (16 * D) + d[None, :] // 32 * 512
    tile += (d[None, :] % 32 // 16) * 4
    a = tile + (d[None, :] % 16 // 4) * 128 + (r[:, None] % 16) * 8 + d[None, :] % 4
    at = tile + (r[:, None] % 16 // 4) * 128 + (d[None, :] % 16) * 8 + r[:, None] % 4
    size = heads * S * D
    tl.store(M + a, q)
    tl.store(M + size + a, k)
    tl.store(M + size * 2 + a, v)
    tl.store(M + size * 3 + a, g)
    tl.store(M + size * 4 + at, q)
    tl.store(M + size * 5 + at, k)
    tl.store(M + size * 6 + at, g)


_C550_SOURCE = r"""
#include <mc_runtime.h>
using f4 = float __attribute__((ext_vector_type(4)));
using i2 = int __attribute__((ext_vector_type(2)));
using i4 = int __attribute__((ext_vector_type(4)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using b4 = __bf16 __attribute__((ext_vector_type(4)));
using u4 = unsigned int __attribute__((ext_vector_type(4)));
using us4 = unsigned short __attribute__((ext_vector_type(4)));
#define F __device__ __forceinline__
template <bool BF>
F f4 mma(i2 a, i2 b, f4 acc) {
  if constexpr (BF)
    return __builtin_mxc_mma_16x16x16bf16(a, b, acc);
  else
    return __builtin_mxc_mma_16x16x16f16(a, b, acc);
}
template <bool BF, bool OUTPUT = false>
F i2 pack(f4 a) {
  // The intermediate BF16 operands also carry a residual. Round directly
  // in registers rather than scalarizing the four conversions in the loop.
  if constexpr (BF && !OUTPUT) {
    u4 bits = (u4)a;
    return (i2) __builtin_convertvector((bits + 32768u) >> 16, us4);
  } else if constexpr (BF)
    return (i2) __builtin_convertvector(a, b4);
  else
    return (i2) __builtin_convertvector(a, h4);
}
template <bool BF>
F f4 unpack(i2 a) {
  if constexpr (BF)
    return (f4)(__builtin_convertvector((us4)a, u4) << 16);
  else
    return __builtin_convertvector((h4)a, f4);
}
template <int D, int W, int R, bool KV, bool BF, bool CAUSAL>
__global__ __launch_bounds__(W * 64) void fbwd(const i2* __restrict__ A,
                                               const i2* __restrict__ B,
                                               const i2* __restrict__ X,
                                               const i2* __restrict__ U,
                                               const i2* __restrict__ XT,
                                               const i2* __restrict__ UT,
                                               const float* __restrict__ L,
                                               const float* __restrict__ Z,
                                               i2* __restrict__ DX,
                                               i2* __restrict__ DV,
                                               int S,
                                               int H,
                                               float scale) {
  // The 64-lane warps process adjacent 16-row tiles. Each lane owns
  // four consecutive elements of a 16x16 MMA operand.
  const int lane = threadIdx.x % 64, warp = threadIdx.x / 64;
  // Schedule the longest causal blocks first across all heads.
  const int bh = CAUSAL ? blockIdx.x : blockIdx.y;
  const int heads = CAUSAL ? gridDim.x : gridDim.y;
  const int tile = CAUSAL ? (KV ? blockIdx.y : gridDim.y - 1 - blockIdx.y) : blockIdx.x;
  const int idx = (tile * W + warp) * R;
  const int n = S / 16;
  constexpr int K = D / 16;
  constexpr int step = K * 64;
  const int base = bh * n * step;
  const float* limits = Z + heads * S;
  L += bh * S;
  Z += bh * S;
  const int krow = lane % 16, kcol = lane / 16 * 4;
  i2 a[R][K], b[R][K];
  f4 dy[R][K], dv[R][K];
  float l[R], delta[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
#pragma unroll
    for (int d = 0; d < K; d++) {
      const int offset = base + (idx + i) * step + (d / 2 * 64 + lane) * 2 + d % 2;
      a[i][d] = A[offset];
      b[i][d] = B[offset];
      dy[i][d] = 0;
      dv[i][d] = 0;
    }
    if (!KV) {
      l[i] = L[(idx + i) * 16 + krow];
      delta[i] = Z[(idx + i) * 16 + krow];
    }
  }
  constexpr int N = KV ? 4 : 3;
  static_assert(K == 2 * W);
  __shared__ i4 buf[N][W][64];
  const int lo = CAUSAL && KV ? idx - warp * R : 0;
  const int end = CAUSAL && !KV ? idx + (W - warp) * R : n;
  i4 tmp[N];
  float factor = 1;
  if constexpr (!BF) {
    // P <= 1. Bound |dS| by (max|O| + max|V|) * max_row ||dO||_1.
    // Scale both FP16 pieces by the same power of two for all tiles.
    float m = limits[bh] * limits[heads + bh];
    int exponent = __float_as_int(m) >> 23;
    factor = __int_as_float((254 + 12 - (exponent > 50 ? exponent : 50)) << 23);
  }
#pragma unroll 1
  for (int it = lo; it < end; it++) {
    const int j = CAUSAL && KV ? end - 1 - (it - lo) : it;
    const int r = (base + j * step) / 2 + threadIdx.x;
    f4 lx, dl;
    if (KV) {
      lx = *(const f4*)(L + j * 16 + kcol);
      dl = *(const f4*)(Z + j * 16 + kcol);
    }
    tmp[0] = reinterpret_cast<const i4*>(X)[r];
    tmp[1] = reinterpret_cast<const i4*>(U)[r];
    tmp[2] = reinterpret_cast<const i4*>(XT)[r];
    if constexpr (KV) tmp[3] = reinterpret_cast<const i4*>(UT)[r];
    // Stage each moving tile and its transpose once for all warps.
    __syncthreads();
#pragma unroll
    for (int l = 0; l < N; l++) buf[l][warp][lane] = tmp[l];
    __syncthreads();
    // Use the transposed output orientation. The resulting 4 floats
    // per lane can feed the next MMA directly as its second operand.
    f4 p[R] = {}, g[R] = {};
#pragma unroll
    for (int d = 0; d < K; d++) {
      i2 x = d % 2 ? buf[0][d / 2][lane].zw : buf[0][d / 2][lane].xy;
      i2 u = d % 2 ? buf[1][d / 2][lane].zw : buf[1][d / 2][lane].xy;
#pragma unroll
      for (int i = 0; i < R; i++) {
        p[i] = mma<BF>(x, a[i][d], p[i]);
        g[i] = mma<BF>(u, b[i][d], g[i]);
      }
    }
    // Keep the rounding residuals: casting P once loses dV on
    // cancellation, particularly in causal BF16 attention.
    i2 ds[R], pr[R], dr[R], lr[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      f4 pt, ds0;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        float arg = p[i][e] * (scale * 1.44269504089f) - (KV ? lx[e] : l[i]);
        float prob = __builtin_exp2f(arg);
        if (CAUSAL) {
          const int row = (idx + i) * 16 + krow, key = j * 16 + kcol + e;
          if (KV ? key < row : key > row) prob = 0.0f;
        }
        pt[e] = prob * (BF ? 1.f : 8192.f);
        ds0[e] = prob * factor * (g[i][e] - (KV ? dl[e] : delta[i]));
      }
      ds[i] = pack<BF>(ds0);
      pr[i] = pack<BF>(pt);
      lr[i] = pack<BF>(pt - unpack<BF>(pr[i]));
      dr[i] = pack<BF>(ds0 - unpack<BF>(ds[i]));
    }
#pragma unroll
    for (int d = 0; d < K; d++) {
      i2 x = d % 2 ? buf[2][d / 2][lane].zw : buf[2][d / 2][lane].xy;
      i2 u;
      if (KV) u = d % 2 ? buf[3][d / 2][lane].zw : buf[3][d / 2][lane].xy;
#pragma unroll
      for (int i = 0; i < R; i++) {
        dy[i][d] = mma<BF>(x, ds[i], dy[i][d]);
        dy[i][d] = mma<BF>(x, dr[i], dy[i][d]);
        if (KV) {
          dv[i][d] = mma<BF>(u, pr[i], dv[i][d]);
          dv[i][d] = mma<BF>(u, lr[i], dv[i][d]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
#pragma unroll
    for (int d = 0; d < K; d++) {
      int addr = ((bh / H * S + (idx + i) * 16 + krow) * H + bh % H) * (D / 4) + d * 4 + lane / 16;
      DX[addr] = pack<BF, true>(dy[i][d] * (scale / factor));
      if (KV) DV[addr] = pack<BF, true>(dv[i][d] * (BF ? 1.f : 1.f / 8192.f));
    }
  }
}

template <int D, bool BF, bool C>
int launch(const i2* data,
           const float* stats,
           i2* dq,
           i2* dk,
           i2* dv,
           int S,
           int H,
           int BH,
           float scale,
           mcStream_t stream) {
  constexpr int W = D / 32, R = 128 / D;
  const int size = BH * S * (D / 4);
  const i2 *q = data, *k = q + size, *v = k + size, *g = v + size, *qt = g + size, *kt = qt + size,
           *gt = kt + size;
  const float* delta = stats + BH * S;
  constexpr int rows = 16 * W * R;
  dim3 grid = C ? dim3(BH, S / rows) : dim3(S / rows, BH);
  fbwd<D, W, R, false, BF, C>
      <<<grid, W * 64, 0, stream>>>(q, g, k, v, kt, nullptr, stats, delta, dq, nullptr, S, H, scale);
  int err = mcGetLastError();
  if (err) return err;
  fbwd<D, W, R, true, BF, C>
      <<<grid, W * 64, 0, stream>>>(k, v, q, g, qt, gt, stats, delta, dk, dv, S, H, scale);
  return mcGetLastError();
}

extern "C" int backward(const i2* data,
                        const float* stats,
                        i2* dq,
                        i2* dk,
                        i2* dv,
                        int S,
                        int H,
                        int BH,
                        float scale,
                        int D,
                        int bf,
                        int causal,
                        mcStream_t stream) {
  auto run = D == 128 ? (bf ? (causal ? launch<128, true, true> : launch<128, true, false>)
                            : (causal ? launch<128, false, true> : launch<128, false, false>))
                      : (bf ? (causal ? launch<64, true, true> : launch<64, true, false>)
                            : (causal ? launch<64, false, true> : launch<64, false, false>));
  return run(data, stats, dq, dk, dv, S, H, BH, scale, stream);
}
"""


@functools.lru_cache(maxsize=1)
def _c550_launcher(sdk):
    # Build in a private directory once per process. Keep only the loaded
    # library in memory, never load a binary from a shared writable cache.
    compiler = sdk / "mxgpu_llvm" / "bin" / "mxcc"
    if not compiler.is_file() or not (sdk / "Version.txt").is_file():
        return None
    if "Version:3.10.1.11" not in (sdk / "Version.txt").read_text().splitlines():
        return None
    with tempfile.TemporaryDirectory(prefix="gems-c550-bwd-") as tmp:
        source = Path(tmp) / "attention.maca"
        library = source.with_suffix(".so")
        source.write_text(_C550_SOURCE)
        subprocess.run(
            [
                str(compiler),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                f"--maca-path={sdk}",
                "-offload-arch=xcore1000",
                f"-I{sdk}/include/mcr",
                f"-L{sdk}/lib",
                source.name,
                "-o",
                library.name,
                "-lmcruntime",
            ],
            cwd=tmp,
            env={
                "PATH": f"{compiler.parent}:{os.defpath}",
                "MACA_PATH": str(sdk),
                "LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH", ""),
                "TMPDIR": tmp,
            },
            check=True,
            timeout=120,
        )
        kernel = ctypes.CDLL(str(library)).backward
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    kernel.argtypes = (
        [ptr] * 5 + [integer] * 3 + [ctypes.c_float] + [integer] * 3 + [ptr]
    )
    kernel.restype = integer
    return kernel


def _c550_dense(q, k, v, out, grad, lse, causal, scale):
    batch, seq, heads, dim = q.shape
    if (
        dim not in (64, 128)
        or seq < 512
        or seq % 64
        or seq // 64 > 65535
        or not 0 < batch * heads <= 65535
        or q.numel() * 7 >= 2**31
        or q.dtype not in (torch.float16, torch.bfloat16)
        or not q.is_cuda
        # Compare the FP32 launch argument. 1/sqrt(D) and D**-0.5 can
        # differ by one double-precision ULP.
        or (
            scale is not None
            and ctypes.c_float(scale).value != ctypes.c_float(dim**-0.5).value
        )
        or any(
            t.shape != q.shape
            or t.device != q.device
            or t.dtype != q.dtype
            or not t.is_contiguous()
            for t in (q, k, v, out, grad)
        )
        or lse.shape != (batch, heads, seq)
        or lse.device != q.device
        or lse.dtype != torch.float32
        or not lse.is_contiguous()
    ):
        return None
    with torch.cuda.device(q.device):
        if (
            torch.cuda.get_device_name(q.device) != "MetaX C550"
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        launch = _c550_launcher(Path(os.getenv("MACA_PATH", "/opt/maca")))
        if launch is None:
            return None
        packed = torch.empty((7, q.numel()), device=q.device, dtype=q.dtype)
        stats = torch.zeros(
            (2, batch * heads, seq + 1), device=q.device, dtype=torch.float32
        )
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        _c550_pack[(seq // 16, batch * heads)](
            q,
            k,
            v,
            out,
            grad,
            lse,
            packed,
            stats,
            seq,
            heads,
            dim,
            num_warps=2,
            num_stages=1,
        )
        status = launch(
            packed.data_ptr(),
            stats.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            seq,
            heads,
            batch * heads,
            dim**-0.5,
            dim,
            q.dtype == torch.bfloat16,
            bool(causal),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"MetaX FlashAttention backward launch failed ({status})"
            )
        return dq, dk, dv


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
    logger.debug("GEMS_METAX FLASH_ATTENTION_BACKWARD")
    if (
        query.ndim == 4
        and cum_seq_q is None
        and cum_seq_k is None
        and dropout_p == 0
        and window_size_left is None
        and window_size_right is None
    ):
        result = _c550_dense(
            query, key, value, out, grad_out, logsumexp, is_causal, scale
        )
        if result is not None:
            return result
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
        # All D > 128 pad to 256: the split dKV product with tile 32 needs
        # 96 KiB shared memory, exceeding C550's 64 KiB limit.
        _tile_override=16 if query.ndim in (3, 4) and query.shape[-1] > 128 else None,
        _kernel_override=(_metax_flash_bwd_dq, _metax_flash_bwd_dkv),
    )
