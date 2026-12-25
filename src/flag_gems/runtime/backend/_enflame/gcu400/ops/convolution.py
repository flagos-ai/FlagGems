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

"""Triton implementation of the generic ATen ``convolution`` operator.

Covers forward and transposed convolution for 1D/2D/3D spatial ranks with
grouped channels.  Formulated as an implicit GEMM:

    M    = N * OUT0 * OUT1 * OUT2
    Kdim = (C_in / groups) * (K0 * K1 * K2)
    Ndim = C_out / groups

Program grid = (cdiv(M, BLOCK_M), cdiv(C_out_pg, BLOCK_N), groups).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _conv_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    C_in_pg,
    C_out_pg,
    OUT0,
    OUT1,
    OUT2,
    IN0,
    IN1,
    IN2,
    KVOL,
    K12,
    K2,
    S0,
    S1,
    S2,
    P0,
    P1,
    P2,
    DL0,
    DL1,
    DL2,
    KDIM,
    x_ns,
    x_cs,
    x_0s,
    x_1s,
    x_2s,
    w_ic_s,
    w_oc_s,
    w_k0_s,
    w_k1_s,
    w_k2_s,
    out_ns,
    out_cs,
    out_0s,
    out_1s,
    out_2s,
    F32: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_g = tl.program_id(2)

    M = N * OUT0 * OUT1 * OUT2

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # decode flattened output position m -> (n, o0, o1, o2)
    o2 = offs_m % OUT2
    t1 = offs_m // OUT2
    o1 = t1 % OUT1
    t0 = t1 // OUT1
    o0 = t0 % OUT0
    bidx = t0 // OUT0

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < C_out_pg
    co_g = pid_g * C_out_pg + offs_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_off = tl.arange(0, BLOCK_K)

    for kstart in range(0, KDIM, BLOCK_K):
        ks = kstart + k_off
        kmask = ks < KDIM

        # decode the reduction index into (input-channel-in-group, k0, k1, k2)
        ci_loc = ks // KVOL
        rem = ks % KVOL
        ka = rem // K12
        rem2 = rem % K12
        kb = rem2 // K2
        kc = rem2 % K2

        ci_g = pid_g * C_in_pg + ci_loc

        # A masked lane can still point past its channel block: GCU touches the
        # address of a masked load, so an unclamped index reads the
        # neighbouring allocation (which may hold NaN/Inf left in a freed
        # buffer) instead of the masked-off lanes.  Clamp the channel indices
        # the same way the spatial ones (i0/i1/i2) are clamped below.
        ci_loc_v = tl.where(kmask, ci_loc, 0)
        ci_g_v = tl.where(kmask, ci_g, 0)

        if TRANSPOSED:
            n0 = o0[:, None] + P0 - ka[None, :] * DL0
            i0 = n0 // S0
            v0 = (i0 * S0 == n0) & (i0 >= 0) & (i0 < IN0)
            n1 = o1[:, None] + P1 - kb[None, :] * DL1
            i1 = n1 // S1
            v1 = (i1 * S1 == n1) & (i1 >= 0) & (i1 < IN1)
            n2 = o2[:, None] + P2 - kc[None, :] * DL2
            i2 = n2 // S2
            v2 = (i2 * S2 == n2) & (i2 >= 0) & (i2 < IN2)
        else:
            i0 = o0[:, None] * S0 - P0 + ka[None, :] * DL0
            v0 = (i0 >= 0) & (i0 < IN0)
            i1 = o1[:, None] * S1 - P1 + kb[None, :] * DL1
            v1 = (i1 >= 0) & (i1 < IN1)
            i2 = o2[:, None] * S2 - P2 + kc[None, :] * DL2
            v2 = (i2 >= 0) & (i2 < IN2)

        i0 = tl.where(v0, i0, 0)
        i1 = tl.where(v1, i1, 0)
        i2 = tl.where(v2, i2, 0)

        amask = mask_m[:, None] & kmask[None, :] & v0 & v1 & v2
        aoff = (
            (bidx * x_ns)[:, None]
            + (ci_g_v * x_cs)[None, :]
            + i0 * x_0s
            + i1 * x_1s
            + i2 * x_2s
        )
        a = tl.load(x_ptr + aoff, mask=amask, other=0.0)

        if TRANSPOSED:
            icv = ci_g_v[:, None]
            ocv = tl.where(mask_n, offs_n, 0)[None, :]
        else:
            icv = ci_loc_v[:, None]
            ocv = tl.where(mask_n, co_g, 0)[None, :]

        woff = (
            icv * w_ic_s
            + ocv * w_oc_s
            + ka[:, None] * w_k0_s
            + kb[:, None] * w_k1_s
            + kc[:, None] * w_k2_s
        )
        bmask = kmask[:, None] & mask_n[None, :]
        b = tl.load(w_ptr + woff, mask=bmask, other=0.0)

        if F32:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)

    if HAS_BIAS:
        # The reference rounds the convolution result to the output dtype and
        # only then adds the bias (a second rounding).  Reproduce that
        # round-trip instead of a single fused fp32 accumulate + bias + cast,
        # which is what makes bias-bearing reduced-precision workloads drift.
        bv = tl.load(b_ptr + tl.where(mask_n, co_g, 0), mask=mask_n, other=0.0).to(
            tl.float32
        )
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv[None, :]

    ooff = (
        (bidx * out_ns)[:, None]
        + (co_g * out_cs)[None, :]
        + (o0 * out_0s)[:, None]
        + (o1 * out_1s)[:, None]
        + (o2 * out_2s)[:, None]
    )
    smask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptr + ooff, acc.to(out_ptr.dtype.element_ty), mask=smask)


@triton.jit
def _conv_spatial_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    aux_ptr,
    N,
    C_in_pg,
    C_out_pg,
    OUT0,
    OUT1,
    OUT2,
    IN0,
    IN1,
    IN2,
    KVOL,
    K12,
    K2,
    S0,
    S1,
    S2,
    P0,
    P1,
    P2,
    DL0,
    DL1,
    DL2,
    KDIM,
    x_ns,
    x_cs,
    x_0s,
    x_1s,
    x_2s,
    w_ic_s,
    w_oc_s,
    w_k0_s,
    w_k1_s,
    w_k2_s,
    out_ns,
    out_cs,
    out_0s,
    out_1s,
    out_2s,
    groups,
    F32: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MODE: tl.constexpr,
    ND: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT0_C: tl.constexpr,
    OUT1_C: tl.constexpr,
    OUT2_C: tl.constexpr,
    IN0_C: tl.constexpr,
    IN1_C: tl.constexpr,
    IN2_C: tl.constexpr,
    KVOL_C: tl.constexpr,
    K12_C: tl.constexpr,
    K2_C: tl.constexpr,
    CINP_C: tl.constexpr,
    COUTP_C: tl.constexpr,
    S0_C: tl.constexpr,
    S1_C: tl.constexpr,
    S2_C: tl.constexpr,
    P0_C: tl.constexpr,
    P1_C: tl.constexpr,
    P2_C: tl.constexpr,
    DL0_C: tl.constexpr,
    DL1_C: tl.constexpr,
    DL2_C: tl.constexpr,
):
    if MODE == 0:
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_g = tl.program_id(2)

        M = N * OUT0 * OUT1 * OUT2

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < M

        o2 = offs_s % OUT2
        t1 = offs_s // OUT2
        o1 = t1 % OUT1
        t0 = t1 // OUT1
        o0 = t0 % OUT0
        bidx = t0 // OUT0

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C_out_pg
        co_g = pid_g * C_out_pg + offs_c

        acc = tl.zeros((BLOCK_C, BLOCK_S), dtype=tl.float32)

        k_off = tl.arange(0, BLOCK_K)

        for kstart in range(0, KDIM, BLOCK_K):
            ks = kstart + k_off
            kmask = ks < KDIM

            ci_loc = ks // KVOL
            rem = ks % KVOL
            ka = rem // K12
            rem2 = rem % K12
            kb = rem2 // K2
            kc = rem2 % K2

            ci_g = pid_g * C_in_pg + ci_loc

            ci_loc_v = tl.where(kmask, ci_loc, 0)
            ci_g_v = tl.where(kmask, ci_g, 0)

            i0 = o0[None, :] * S0 - P0 + ka[:, None] * DL0
            v0 = (i0 >= 0) & (i0 < IN0)
            i1 = o1[None, :] * S1 - P1 + kb[:, None] * DL1
            v1 = (i1 >= 0) & (i1 < IN1)
            i2 = o2[None, :] * S2 - P2 + kc[:, None] * DL2
            v2 = (i2 >= 0) & (i2 < IN2)

            i0 = tl.where(v0, i0, 0)
            i1 = tl.where(v1, i1, 0)
            i2 = tl.where(v2, i2, 0)

            xmask = kmask[:, None] & mask_s[None, :] & v0 & v1 & v2
            xoff = (
                (ci_g_v * x_cs)[:, None]
                + (bidx * x_ns)[None, :]
                + i0 * x_0s
                + i1 * x_1s
                + i2 * x_2s
            )
            xt = tl.load(x_ptr + xoff, mask=xmask, other=0.0)

            ocv = tl.where(mask_c, co_g, 0)
            woff = (
                ocv[:, None] * w_oc_s
                + ci_loc_v[None, :] * w_ic_s
                + ka[None, :] * w_k0_s
                + kb[None, :] * w_k1_s
                + kc[None, :] * w_k2_s
            )
            wmask = mask_c[:, None] & kmask[None, :]
            wt = tl.load(w_ptr + woff, mask=wmask, other=0.0)

            if F32:
                acc = tl.dot(wt, xt, acc, input_precision="ieee")
            else:
                acc = tl.dot(wt, xt, acc)

        if HAS_BIAS:
            bv = tl.load(b_ptr + tl.where(mask_c, co_g, 0), mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv[:, None]

        ooff = (
            (co_g * out_cs)[:, None]
            + (bidx * out_ns)[None, :]
            + (o0 * out_0s)[None, :]
            + (o1 * out_1s)[None, :]
            + (o2 * out_2s)[None, :]
        )
        smask = mask_c[:, None] & mask_s[None, :]
        tl.store(out_ptr + ooff, acc.to(out_ptr.dtype.element_ty), mask=smask)

    elif MODE == 1:
        pid_s = tl.program_id(0)
        co_loc = tl.program_id(1)
        pid_ng = tl.program_id(2)
        n = pid_ng // groups
        gi = pid_ng % groups
        co_g = gi * C_out_pg + co_loc

        total_sp = OUT0 * OUT1 * OUT2
        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = s < total_sp
        sc = tl.minimum(s, total_sp - 1)
        if ND == 1:
            o0 = sc
            o1 = sc * 0
            o2 = sc * 0
        elif ND == 2:
            o0 = sc // OUT1
            o1 = sc - o0 * OUT1
            o2 = sc * 0
        else:
            t1 = sc // OUT2
            o2 = sc - t1 * OUT2
            o0 = t1 // OUT1
            o1 = t1 - o0 * OUT1

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        x_n_ch = n * x_ns + gi * C_in_pg * x_cs
        w_co = co_g * w_oc_s
        k0_lim = KVOL // K12
        k1_lim = K12 // K2
        for k0 in range(0, k0_lim):
            i0 = o0 * S0 - P0 + k0 * DL0
            v0 = (i0 >= 0) & (i0 < IN0)
            i0c = tl.where(v0, i0, 0)
            for k1 in range(0, k1_lim):
                i1 = o1 * S1 - P1 + k1 * DL1
                v1 = (i1 >= 0) & (i1 < IN1)
                i1c = tl.where(v1, i1, 0)
                for k2 in range(0, K2):
                    i2 = o2 * S2 - P2 + k2 * DL2
                    v2 = (i2 >= 0) & (i2 < IN2)
                    i2c = tl.where(v2, i2, 0)
                    ok = mask & v0 & v1 & v2
                    xa = x_n_ch + i0c * x_0s + i1c * x_1s + i2c * x_2s
                    wa = w_co + k0 * w_k0_s + k1 * w_k1_s + k2 * w_k2_s
                    for ci0 in range(0, C_in_pg, 2):
                        ci_a = ci0
                        ci_b = tl.minimum(ci0 + 1, C_in_pg - 1)
                        ok_b = ok & (ci0 + 1 < C_in_pg)
                        xa_a = xa + ci_a * x_cs
                        xa_b = xa + ci_b * x_cs
                        wa_a = wa + ci_a * w_ic_s
                        wa_b = wa + ci_b * w_ic_s
                        xv_a = tl.load(x_ptr + xa_a, mask=ok, other=0.0).to(tl.float32)
                        wv_a = tl.load(w_ptr + wa_a).to(tl.float32)
                        xv_b = tl.load(x_ptr + xa_b, mask=ok_b, other=0.0).to(
                            tl.float32
                        )
                        wv_b = tl.load(w_ptr + wa_b).to(tl.float32)
                        acc += xv_a * wv_a + xv_b * wv_b

        if HAS_BIAS:
            bv = tl.load(b_ptr + co_g).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv

        oa = n * out_ns + co_g * out_cs + o0 * out_0s + o1 * out_1s + o2 * out_2s
        tl.store(out_ptr + oa, acc.to(out_ptr.dtype.element_ty), mask=mask)

    elif MODE == 2:
        pid_s = tl.program_id(0)
        n = tl.program_id(1)
        pid_ci = tl.program_id(2)

        HW = OUT0 * OUT1 * OUT2
        M_total = N * HW
        C_in = C_in_pg * groups
        K0 = KVOL // K12
        K1 = K12 // K2

        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        smask = s < HW
        sc = tl.minimum(s, HW - 1)
        if ND == 1:
            o0 = sc
            o1 = sc * 0
            o2 = sc * 0
        elif ND == 2:
            o0 = sc // OUT1
            o1 = sc - o0 * OUT1
            o2 = sc * 0
        else:
            t1 = sc // OUT2
            o2 = sc - t1 * OUT2
            o0 = t1 // OUT1
            o1 = t1 - o0 * OUT1

        ci = pid_ci * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = ci < C_in
        ci_c = tl.where(cmask, ci, 0)
        m = n * HW + sc
        x_row = n * x_ns

        for k0 in range(0, K0):
            i0 = o0 * S0 - P0 + k0 * DL0
            ok0 = (i0 >= 0) & (i0 < IN0)
            i0c = tl.where(ok0, i0, 0)
            for k1 in range(0, K1):
                i1 = o1 * S1 - P1 + k1 * DL1
                ok1 = (i1 >= 0) & (i1 < IN1)
                i1c = tl.where(ok1, i1, 0)
                for k2 in range(0, K2):
                    i2 = o2 * S2 - P2 + k2 * DL2
                    ok2 = (i2 >= 0) & (i2 < IN2)
                    i2c = tl.where(ok2, i2, 0)
                    ok = smask & ok0 & ok1 & ok2
                    sp = i0c * x_0s + i1c * x_1s + i2c * x_2s
                    xoff = (ci_c * x_cs)[:, None] + x_row + sp[None, :]
                    xmask = cmask[:, None] & ok[None, :]
                    xv = tl.load(x_ptr + xoff, mask=xmask, other=0.0)
                    tap = (k0 * K1 + k1) * K2 + k2
                    krow = ci_c * KVOL + tap
                    coff = krow[:, None] * M_total + m[None, :]
                    colmask = cmask[:, None] & smask[None, :]
                    tl.store(aux_ptr + coff, xv, mask=colmask)

    elif MODE == 4:
        pid_s = tl.program_id(0)
        n = tl.program_id(1)
        pid_ci = tl.program_id(2)

        HW = OUT0 * OUT1 * OUT2
        M_total = N * HW
        K0 = KVOL // K12
        K1 = K12 // K2

        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        if ND == 1:
            o0 = s
            o1 = s * 0
            o2 = s * 0
        elif ND == 2:
            o0 = s // OUT1
            o1 = s - o0 * OUT1
            o2 = s * 0
        else:
            t1 = s // OUT2
            o2 = s - t1 * OUT2
            o0 = t1 // OUT1
            o1 = t1 - o0 * OUT1

        ci = pid_ci * BLOCK_C + tl.arange(0, BLOCK_C)
        x_row = n * x_ns
        m = n * HW + s

        for k0 in range(0, K0):
            i0 = o0 * S0 - P0 + k0 * DL0
            ok0 = (i0 >= 0) & (i0 < IN0)
            i0c = tl.where(ok0, i0, 0)
            for k1 in range(0, K1):
                i1 = o1 * S1 - P1 + k1 * DL1
                ok1 = (i1 >= 0) & (i1 < IN1)
                i1c = tl.where(ok1, i1, 0)
                for k2 in range(0, K2):
                    i2 = o2 * S2 - P2 + k2 * DL2
                    ok2 = (i2 >= 0) & (i2 < IN2)
                    i2c = tl.where(ok2, i2, 0)
                    ok = ok0 & ok1 & ok2
                    sp = i0c * x_0s + i1c * x_1s + i2c * x_2s
                    xoff = (ci * x_cs)[:, None] + x_row + sp[None, :]
                    xv = tl.load(x_ptr + xoff, mask=ok[None, :], other=0.0)
                    tap = (k0 * K1 + k1) * K2 + k2
                    krow = ci * KVOL + tap
                    coff = krow[:, None] * M_total + m[None, :]
                    tl.store(aux_ptr + coff, xv)

    elif MODE == 5:
        pid_s = tl.program_id(0)
        co_loc = tl.program_id(1)
        pid_ng = tl.program_id(2)
        n = pid_ng // groups
        gi = pid_ng % groups
        co_g = gi * COUTP_C + co_loc

        total_sp = OUT0_C * OUT1_C * OUT2_C
        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = s < total_sp
        sc = tl.minimum(s, total_sp - 1)
        if ND == 1:
            o0 = sc
            o1 = sc * 0
            o2 = sc * 0
        elif ND == 2:
            o0 = sc // OUT1_C
            o1 = sc - o0 * OUT1_C
            o2 = sc * 0
        else:
            t1 = sc // OUT2_C
            o2 = sc - t1 * OUT2_C
            o0 = t1 // OUT1_C
            o1 = t1 - o0 * OUT1_C

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        x_n_ch = n * x_ns + gi * CINP_C * x_cs
        w_co = co_g * w_oc_s
        k0_lim = KVOL_C // K12_C
        k1_lim = K12_C // K2_C
        for k0 in range(0, k0_lim):
            i0 = o0 * S0_C - P0_C + k0 * DL0_C
            v0 = (i0 >= 0) & (i0 < IN0_C)
            i0c = tl.where(v0, i0, 0)
            for k1 in range(0, k1_lim):
                i1 = o1 * S1_C - P1_C + k1 * DL1_C
                v1 = (i1 >= 0) & (i1 < IN1_C)
                i1c = tl.where(v1, i1, 0)
                for k2 in range(0, K2_C):
                    i2 = o2 * S2_C - P2_C + k2 * DL2_C
                    v2 = (i2 >= 0) & (i2 < IN2_C)
                    i2c = tl.where(v2, i2, 0)
                    ok = mask & v0 & v1 & v2
                    xa = x_n_ch + i0c * x_0s + i1c * x_1s + i2c * x_2s
                    wa = w_co + k0 * w_k0_s + k1 * w_k1_s + k2 * w_k2_s
                    for ci0 in range(0, CINP_C, 2):
                        ci_a = ci0
                        ci_b = tl.minimum(ci0 + 1, CINP_C - 1)
                        ok_b = ok & (ci0 + 1 < CINP_C)
                        xa_a = xa + ci_a * x_cs
                        xa_b = xa + ci_b * x_cs
                        wa_a = wa + ci_a * w_ic_s
                        wa_b = wa + ci_b * w_ic_s
                        xv_a = tl.load(x_ptr + xa_a, mask=ok, other=0.0).to(tl.float32)
                        wv_a = tl.load(w_ptr + wa_a).to(tl.float32)
                        xv_b = tl.load(x_ptr + xa_b, mask=ok_b, other=0.0).to(
                            tl.float32
                        )
                        wv_b = tl.load(w_ptr + wa_b).to(tl.float32)
                        acc += xv_a * wv_a + xv_b * wv_b

        if HAS_BIAS:
            bv = tl.load(b_ptr + co_g).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv

        oa = n * out_ns + co_g * out_cs + o0 * out_0s + o1 * out_1s + o2 * out_2s
        tl.store(out_ptr + oa, acc.to(out_ptr.dtype.element_ty), mask=mask)

    elif MODE == 6:
        pid_s = tl.program_id(0)
        co_loc = tl.program_id(1)
        pid_ng = tl.program_id(2)
        n = pid_ng // groups
        gi = pid_ng % groups
        co_g = gi * COUTP_C + co_loc

        total_sp = OUT0_C * OUT1_C * OUT2_C
        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = s < total_sp
        sc = tl.minimum(s, total_sp - 1)
        if ND == 1:
            o0 = sc
            o1 = sc * 0
            o2 = sc * 0
        elif ND == 2:
            o0 = sc // OUT1_C
            o1 = sc - o0 * OUT1_C
            o2 = sc * 0
        else:
            t1 = sc // OUT2_C
            o2 = sc - t1 * OUT2_C
            o0 = t1 // OUT1_C
            o1 = t1 - o0 * OUT1_C

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        k_off = tl.arange(0, BLOCK_K)
        KDIM = CINP_C * KVOL_C
        for kstart in range(0, KDIM, BLOCK_K):
            ks = kstart + k_off
            km = ks < KDIM
            ci = ks // KVOL_C
            rem = ks - ci * KVOL_C
            ka = rem // K12_C
            r2 = rem - ka * K12_C
            kb = r2 // K2_C
            kc = r2 - kb * K2_C
            ci_v = tl.where(km, ci, 0)
            ci_g = gi * CINP_C + ci_v

            i0 = o0[None, :] * S0_C - P0_C + ka[:, None] * DL0_C
            v0 = (i0 >= 0) & (i0 < IN0_C)
            i1 = o1[None, :] * S1_C - P1_C + kb[:, None] * DL1_C
            v1 = (i1 >= 0) & (i1 < IN1_C)
            i2 = o2[None, :] * S2_C - P2_C + kc[:, None] * DL2_C
            v2 = (i2 >= 0) & (i2 < IN2_C)
            i0 = tl.where(v0, i0, 0)
            i1 = tl.where(v1, i1, 0)
            i2 = tl.where(v2, i2, 0)

            xmask = km[:, None] & mask[None, :] & v0 & v1 & v2
            xoff = (
                (ci_g * x_cs)[:, None] + (n * x_ns) + i0 * x_0s + i1 * x_1s + i2 * x_2s
            )
            xt = tl.load(x_ptr + xoff, mask=xmask, other=0.0).to(tl.float32)
            woff = (
                co_g * w_oc_s + ci_v * w_ic_s + ka * w_k0_s + kb * w_k1_s + kc * w_k2_s
            )
            wv = tl.load(w_ptr + woff, mask=km, other=0.0).to(tl.float32)
            acc += tl.sum(xt * wv[:, None], axis=0)

        if HAS_BIAS:
            bv = tl.load(b_ptr + co_g).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv

        oa = n * out_ns + co_g * out_cs + o0 * out_0s + o1 * out_1s + o2 * out_2s
        tl.store(out_ptr + oa, acc.to(out_ptr.dtype.element_ty), mask=mask)

    else:
        pid_s = tl.program_id(0)
        co_loc = tl.program_id(1)
        pid_ng = tl.program_id(2)
        n = pid_ng // groups
        gi = pid_ng % groups
        co_g = gi * C_out_pg + co_loc

        total_sp = OUT0 * OUT1 * OUT2
        s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = s < total_sp
        sc = tl.minimum(s, total_sp - 1)
        if ND == 1:
            o0 = sc
            o1 = sc * 0
            o2 = sc * 0
        elif ND == 2:
            o0 = sc // OUT1
            o1 = sc - o0 * OUT1
            o2 = sc * 0
        else:
            t1 = sc // OUT2
            o2 = sc - t1 * OUT2
            o0 = t1 // OUT1
            o1 = t1 - o0 * OUT1

        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        k_off = tl.arange(0, BLOCK_K)
        for kstart in range(0, KDIM, BLOCK_K):
            ks = kstart + k_off
            km = ks < KDIM
            ci = ks // KVOL
            rem = ks - ci * KVOL
            ka = rem // K12
            r2 = rem - ka * K12
            kb = r2 // K2
            kc = r2 - kb * K2
            ci_v = tl.where(km, ci, 0)
            ci_g = gi * C_in_pg + ci_v

            i0 = o0[None, :] * S0 - P0 + ka[:, None] * DL0
            v0 = (i0 >= 0) & (i0 < IN0)
            i1 = o1[None, :] * S1 - P1 + kb[:, None] * DL1
            v1 = (i1 >= 0) & (i1 < IN1)
            i2 = o2[None, :] * S2 - P2 + kc[:, None] * DL2
            v2 = (i2 >= 0) & (i2 < IN2)
            i0 = tl.where(v0, i0, 0)
            i1 = tl.where(v1, i1, 0)
            i2 = tl.where(v2, i2, 0)

            xmask = km[:, None] & mask[None, :] & v0 & v1 & v2
            xoff = (
                (ci_g * x_cs)[:, None] + (n * x_ns) + i0 * x_0s + i1 * x_1s + i2 * x_2s
            )
            xt = tl.load(x_ptr + xoff, mask=xmask, other=0.0).to(tl.float32)
            woff = (
                co_g * w_oc_s + ci_v * w_ic_s + ka * w_k0_s + kb * w_k1_s + kc * w_k2_s
            )
            wv = tl.load(w_ptr + woff, mask=km, other=0.0).to(tl.float32)
            acc += tl.sum(xt * wv[:, None], axis=0)

        if HAS_BIAS:
            bv = tl.load(b_ptr + co_g).to(tl.float32)
            acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv

        oa = n * out_ns + co_g * out_cs + o0 * out_0s + o1 * out_1s + o2 * out_2s
        tl.store(out_ptr + oa, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _next_pow2(v, lo, hi):
    """Clamp ``v`` up to a power of two inside ``[lo, hi]``."""
    p = lo
    while p < v and p < hi:
        p *= 2
    return p


@triton.jit
def _conv_1x1_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    CW,
    X_K,
    HW,
    groups,
    x_ns,
    x_gs,
    x_row_s,
    w_gs,
    w_oc_s,
    out_ns,
    out_cs,
    F32: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_ng = tl.program_id(2)

    n = pid_ng // groups
    gi = pid_ng % groups

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < CW
    co_g = gi * CW + offs_c

    x_base = x_ptr + n * x_ns + gi * x_gs
    w_base = w_ptr + gi * w_gs

    acc = tl.zeros((BLOCK_C, BLOCK_S), dtype=tl.float32)
    for kstart in range(0, X_K, BLOCK_K):
        x_bp = tl.make_block_ptr(
            base=x_base,
            shape=(X_K, HW),
            strides=(x_row_s, 1),
            offsets=(kstart, pid_s * BLOCK_S),
            block_shape=(BLOCK_K, BLOCK_S),
            order=(1, 0),
        )
        w_bp = tl.make_block_ptr(
            base=w_base,
            shape=(CW, X_K),
            strides=(w_oc_s, 1),
            offsets=(pid_c * BLOCK_C, kstart),
            block_shape=(BLOCK_C, BLOCK_K),
            order=(1, 0),
        )
        xt = tl.load(x_bp, boundary_check=(0, 1), padding_option="zero")
        wt = tl.load(w_bp, boundary_check=(0, 1), padding_option="zero")
        if F32:
            acc = tl.dot(wt, xt, acc, input_precision="ieee")
        else:
            acc = tl.dot(wt, xt, acc)

    if HAS_BIAS:
        bv = tl.load(b_ptr + tl.where(mask_c, co_g, 0), mask=mask_c, other=0.0).to(
            tl.float32
        )
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + bv[:, None]

    o_bp = tl.make_block_ptr(
        base=out_ptr + n * out_ns + gi * CW * out_cs,
        shape=(CW, HW),
        strides=(out_cs, 1),
        offsets=(pid_c * BLOCK_C, pid_s * BLOCK_S),
        block_shape=(BLOCK_C, BLOCK_S),
        order=(1, 0),
    )
    tl.store(o_bp, acc.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))


# Below this many implicit-GEMM MACs the kernel retires inside its own launch
# latency, so the tiling cannot be the bottleneck and is left alone.
_COMPUTE_BOUND_MACS = 1 << 20

_SPATIAL_C_ZEROS = {
    "OUT0_C": 1,
    "OUT1_C": 1,
    "OUT2_C": 1,
    "IN0_C": 1,
    "IN1_C": 1,
    "IN2_C": 1,
    "KVOL_C": 1,
    "K12_C": 1,
    "K2_C": 1,
    "CINP_C": 1,
    "COUTP_C": 1,
    "S0_C": 1,
    "S1_C": 1,
    "S2_C": 1,
    "P0_C": 1,
    "P1_C": 1,
    "P2_C": 1,
    "DL0_C": 1,
    "DL1_C": 1,
    "DL2_C": 1,
}


def _select_tiles(M, C_out_pg, KDIM, is_ieee_fp32, nd):
    """Pick implicit-GEMM tiles for an (M, C_out_pg, KDIM) problem.

    GCU400 rework (measured on Triton GCU 4.1.6, bench core shapes, fp16/fp32,
    per-shape sweep of BM/BN/BK x num_warps 1/2/4/8):

      * num_warps=1 wins everywhere. A single warp keeps the MMA pipeline
        ownership intact; num_warps>=2 splits the (BLOCK_M, BLOCK_K) operand
        tiles across warps, and on this backend that serializes the dot
        issue path instead of helping it (group 612us at w1 vs 7279us at w2;
        conv1d fp32 311us at w1 vs 4321us at w2).  The old table only reached
        w1 for 128x128 tiles, which left every 64-wide-N shape on w4 and an
        8-9x gap on the wide layers.
      * fp32 (ieee FMA, no MMA) splits by shape: plain 2-D/3-D layers prefer
        a shallower BM=64 tile -- more independent programs in flight beat a
        deeper per-program loop when there is no tensor-core pipeline to
        fill (stem fp32 7.3ms at (64,64,32) vs 15.5ms at (128,64,32)).
        Single-block-K (1x1) and 1-D fp32 keep BM=128 (1x1 429us vs 557us;
        conv1d 307us vs 422us).
      * 16-bit keeps BM=128 for 2-D layers but drops to BM=64 for the 3-D
        gather (three-deep tap decode makes the (128,*) address vectors the
        per-program bottleneck: conv3d 1562us at (64,64,32) vs 3251us at
        (128,64,32)).
      * BN is sized from the problem (pow2, floor 64 for MMA width, cap 128)
      and BK stays 32: BK=64 doubles the 2-D index/mask vectors and measured
      slower everywhere (stem 52ms vs 46ms at w4, 15.5ms vs 5.3ms at w1
      fp16); BK=16 won 1.06-1.22x in short probes but regressed up to 41%
      under the official bench protocol, so it is vetoed.
      * Tiny problems (launch-latency bound) sit on (32,16,32) w1: the old
        (64,16,32) w4 grid left the whole conv on one program (~44us); a
        32-row tile doubles the grid and a single warp runs the small
        pipeline for ~11-13us.
    """
    if M * C_out_pg * KDIM < _COMPUTE_BOUND_MACS:
        return 32, 16, 32, 1

    if is_ieee_fp32:
        # fp32 (ieee FMA, no MMA) regimes, all measured at w1:
        #  * tiny K (1x1 projection): the whole reduction is one BK=32 block,
        #    and the wider BM=128 tile keeps the per-program loop busy (1x1
        #    429us at (128,64,32) vs 557us at (64,64,32)).
        #  * 1-D: a wide BN=128 matches the 128-channel head (307us at
        #    (128,128,32) vs 422us at (64,128,32)).
        #  * plain 2-D/3-D: a shallower BM=64 tile -- more independent
        #    programs in flight beat a deeper per-program loop when there is
        #    no tensor-core pipeline to fill (stem fp32 7.3ms at (64,64,32)
        #    vs 15.3ms at (128,64,32)).
        if KDIM <= 64:
            return 128, 64, 32, 1
        if nd == 1:
            return 128, 128, 32, 1
        return 64, 64, 32, 1

    # 16-bit regimes.  BK=32: BK=64 doubles the 2-D index/mask vectors and
    # loses everywhere (stem 52ms vs 46ms at w4, 15.5ms vs 5.3ms at w1), and
    # BK=16 wins 1.06x in a probe yet regressed 41% on the 3-D gather under
    # the official bench protocol, so 32 stays.
    if KDIM <= 32:
        # Single-block reduction: a deeper BM tile halves the per-program gather setup.
        return 256, _next_pow2(C_out_pg, 64, 128), 32, 1
    if nd == 3:
        return 64, 64, 32, 1
    return 128, _next_pow2(C_out_pg, 64, 128), 32, 1


def _select_spatial_tiles(M, C_out_pg, KDIM, is_ieee_fp32, nd, dilated=False):
    """Tiles for the spatial-major forward kernel: (BLOCK_C, BLOCK_S, BLOCK_K)."""
    if M * C_out_pg * KDIM < _COMPUTE_BOUND_MACS:
        if C_out_pg >= 4:
            return 16, 32, 32, 1
        return 16, 64, 32, 1
    if is_ieee_fp32:
        return 64, 128, 32, 1
    if nd == 1:
        return 64, 512, 32, 1
    if nd == 3:
        return _next_pow2(C_out_pg, 32, 64), 128, 32, 1
    if dilated:
        # A dilated 2-D tap widens the per-K pointer vectors; a 64-wide K block
        # amortizes that address math over twice as many MACs.
        return 64, 128, 64, 1
    return 64, 128, 32, 1


def _select_gemm_tiles(CW, X_K, is_ieee_fp32, nd, HW):
    """Tiles for the block_ptr GEMM stage: (BLOCK_C, BLOCK_S, BLOCK_K, warps)."""
    if nd == 1:
        bc = _next_pow2(CW, 32, 128)
        bs = 256
        bk = 64 if is_ieee_fp32 else 128
    else:
        bc = _next_pow2(CW, 32, 64)
        bs = 512
        bk = 64 if is_ieee_fp32 else 128
    if HW < bs:
        bs = _next_pow2(HW, 16, bs)
    return bc, bs, bk, 2


def _select_im2col_tiles(C_in, HW):
    """Tiles for the column-major im2col gather: (BLOCK_S, BLOCK_C)."""
    bci = _next_pow2(C_in, 4, 32)
    if bci <= 8:
        if HW >= 2048:
            bs = 2048
        elif HW >= 1024:
            bs = 1024
        else:
            bs = _next_pow2(HW, 128, 1024)
    else:
        bs = 512 if HW >= 512 else _next_pow2(HW, 128, 512)
    return bs, bci


def _gv(v, i, d):
    """Element-wise accessor for stride/padding/dilation-style arguments."""
    if v is None:
        return d
    if isinstance(v, (int, float, bool)):
        return int(v)
    v = list(v)
    if len(v) == 1:
        return int(v[0]) if i == 0 else d
    return int(v[i])


# Cache launch geometry; tensor pointers are still read per call.
_PLAN_CACHE = {}
_PLAN_CACHE_MAX = 256


def _ck(v):
    if v is None or isinstance(v, (int, float, bool)):
        return v
    return v if isinstance(v, tuple) else tuple(v)


def _conv_key(
    x, w, bias, stride, padding, dilation, transposed, output_padding, groups
):
    return (
        x.shape,
        x.stride(),
        x.dtype,
        w.shape,
        w.stride(),
        None if bias is None else (bias.shape, bias.dtype),
        _ck(stride),
        _ck(padding),
        _ck(dilation),
        bool(transposed),
        _ck(output_padding),
        int(groups),
        x.device,
    )


def _launch_small(plan, x, w, bias):
    kind, out_shape, runtimes, grid, ce, nw = plan
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    b_ptr = bias if ce["HAS_BIAS"] else x
    _conv_spatial_kernel[grid](x, w, b_ptr, out, x, *runtimes, **ce, num_warps=nw)
    return out


def _launch_gemm(plan, x, w, bias):
    kind, out_shape, gargs, grid, ce, nw = plan
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    b_ptr = bias if ce["HAS_BIAS"] else x
    _conv_1x1_kernel[grid](x, w, b_ptr, out, *gargs, **ce, num_warps=nw)
    return out


def _launch_im2col(plan, x, w, bias):
    kind, out_shape, col_shape, runtimes, igrid, ice, inw, gargs, ggrid, gce, gnw = plan
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    col = torch.empty(col_shape, device=x.device, dtype=x.dtype)
    _conv_spatial_kernel[igrid](x, w, x, col, col, *runtimes, **ice, num_warps=inw)
    b_ptr = bias if gce["HAS_BIAS"] else x
    _conv_1x1_kernel[ggrid](col, w, b_ptr, out, *gargs, **gce, num_warps=gnw)
    return out


def _launch_fallback(plan, x, w, bias):
    kind, out_shape, runtimes, grid, ce, nw = plan
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    b_ptr = bias if ce["HAS_BIAS"] else x
    if kind == "transposed":
        _conv_kernel[grid](x, w, b_ptr, out, *runtimes[:-1], **ce, num_warps=nw)
    else:
        _conv_spatial_kernel[grid](x, w, b_ptr, out, x, *runtimes, **ce, num_warps=nw)
    return out


def convolution(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    logger.debug("GEMS_ENFLAME_GCU400 CONVOLUTION")
    key = _conv_key(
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
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        kind = plan[0]
        if kind == "small":
            return _launch_small(plan, input, weight, bias)
        if kind == "im2col":
            return _launch_im2col(plan, input, weight, bias)
        if kind == "gemm":
            return _launch_gemm(plan, input, weight, bias)
        return _launch_fallback(plan, input, weight, bias)

    x = input
    w = weight
    nd = x.dim() - 2
    is_transposed = bool(transposed)
    g = int(groups)

    # The input and the weight must describe the same spatial rank.  Taking the
    # rank from the input alone would silently run a 1-D convolution against a
    # 2-D weight and read the kernel's trailing extent as a stride.
    if x.dim() != w.dim():
        raise RuntimeError(
            "Expected %d-dimensional input for %d-dimensional weight %s, but "
            "got %d-dimensional input of size %s instead"
            % (w.dim(), w.dim(), list(w.shape), x.dim(), list(x.shape))
        )
    if nd < 1 or nd > 3:
        raise RuntimeError(
            "Expected 3D, 4D or 5D input to convolution, but got input of size %s"
            % (list(x.shape),)
        )

    if g <= 0:
        raise RuntimeError("non-positive groups is not supported")

    # A zero-sized weight has no output channel to write, which ATen reports
    # rather than returning an empty result.
    if int(w.shape[0]) < 1:
        raise RuntimeError(
            "Given groups=%d, expected weight to be at least 1 at dimension 0, "
            "but got weight of size %s instead" % (g, list(w.shape))
        )

    n_ = int(x.shape[0])
    C_in = int(x.shape[1])

    # ATen validates the channel bookkeeping before touching any data.  The
    # expected input-channel count is read off the weight, which is laid out as
    # (C_out, C_in/groups, *K) for a forward convolution and
    # (C_in, C_out/groups, *K) for a transposed one.
    if is_transposed:
        expected_in = int(w.shape[0])
    else:
        expected_in = int(w.shape[1]) * g
    if C_in != expected_in:
        raise RuntimeError(
            "Given %sgroups=%d, weight of size %s, expected input%s to have %d "
            "channels, but got %d channels instead"
            % (
                "transposed " if is_transposed else "",
                g,
                list(w.shape),
                list(x.shape),
                expected_in,
                C_in,
            )
        )
    out_channels = int(w.shape[1]) * g if is_transposed else int(w.shape[0])
    if out_channels % g != 0:
        raise RuntimeError(
            "Given groups=%d, expected weight to be divisible by %d, but got "
            "output channels of %d" % (g, g, out_channels)
        )

    if bias is not None and bias.numel() > 0:
        # A short bias would be read past its end by the kernel; a long one
        # means the caller mismatched the weight.
        if bias.dim() != 1 or int(bias.shape[0]) != out_channels:
            raise RuntimeError(
                "Given weight of size %s, expected bias to be 1-dimensional "
                "with %d elements, but got bias of size %s instead"
                % (list(w.shape), out_channels, list(bias.shape))
            )

    # A zero stride divides by zero in the output-extent formula and a
    # non-positive dilation collapses the kernel footprint; both are rejected
    # before any index arithmetic runs.
    for i in range(nd):
        if _gv(stride, i, 1) <= 0:
            raise RuntimeError("non-positive stride is not supported")
        if _gv(dilation, i, 1) <= 0:
            raise ValueError("Expected positive dilation in convolution.")
        if _gv(padding, i, 0) < 0:
            raise RuntimeError("negative padding is not supported")
        if _gv(output_padding, i, 0) < 0:
            raise RuntimeError("negative output_padding is not supported")

    # ATen requires the output padding to stay below the stride or the
    # dilation, otherwise the transposed output extent is ambiguous.
    if is_transposed:
        for i in range(nd):
            op = _gv(output_padding, i, 0)
            if op >= _gv(stride, i, 1) and op >= _gv(dilation, i, 1):
                raise RuntimeError(
                    "output padding must be smaller than either stride or "
                    "dilation, but got output_padding=%d, stride=%d, dilation=%d"
                    % (op, _gv(stride, i, 1), _gv(dilation, i, 1))
                )

    C_in_pg = C_in // g

    if nd == 1:
        S = [_gv(stride, 0, 1), 1, 1]
        P = [_gv(padding, 0, 0), 0, 0]
        DL = [_gv(dilation, 0, 1), 1, 1]
        OP = [_gv(output_padding, 0, 0), 0, 0]
        IN = [int(x.shape[2]), 1, 1]
        K = [int(w.shape[2]), 1, 1]
        x_0s, x_1s, x_2s = int(x.stride(2)), 0, 0
    elif nd == 2:
        S = [_gv(stride, 0, 1), _gv(stride, 1, 1), 1]
        P = [_gv(padding, 0, 0), _gv(padding, 1, 0), 0]
        DL = [_gv(dilation, 0, 1), _gv(dilation, 1, 1), 1]
        OP = [_gv(output_padding, 0, 0), _gv(output_padding, 1, 0), 0]
        IN = [int(x.shape[2]), int(x.shape[3]), 1]
        K = [int(w.shape[2]), int(w.shape[3]), 1]
        x_0s, x_1s, x_2s = int(x.stride(2)), int(x.stride(3)), 0
    else:
        S = [_gv(stride, 0, 1), _gv(stride, 1, 1), _gv(stride, 2, 1)]
        P = [_gv(padding, 0, 0), _gv(padding, 1, 0), _gv(padding, 2, 0)]
        DL = [_gv(dilation, 0, 1), _gv(dilation, 1, 1), _gv(dilation, 2, 1)]
        OP = [
            _gv(output_padding, 0, 0),
            _gv(output_padding, 1, 0),
            _gv(output_padding, 2, 0),
        ]
        IN = [int(x.shape[2]), int(x.shape[3]), int(x.shape[4])]
        K = [int(w.shape[2]), int(w.shape[3]), int(w.shape[4])]
        x_0s, x_1s, x_2s = int(x.stride(2)), int(x.stride(3)), int(x.stride(4))

    OUT = []
    for i in range(3):
        if is_transposed:
            o = (IN[i] - 1) * S[i] - 2 * P[i] + DL[i] * (K[i] - 1) + 1 + OP[i]
        else:
            o = (IN[i] + 2 * P[i] - DL[i] * (K[i] - 1) - 1) // S[i] + 1
        OUT.append(int(o))

    # A dilated kernel wider than the padded input gives a non-positive output
    # extent.  ATen reports it; allocating a negative-sized tensor would raise
    # an unrelated error from the allocator.
    if not is_transposed and min(OUT[:nd]) <= 0:
        padded = [IN[i] + 2 * P[i] for i in range(nd)]
        eff_k = [DL[i] * (K[i] - 1) + 1 for i in range(nd)]
        raise RuntimeError(
            "Calculated padded input size per channel: (%s). Kernel size: (%s). "
            "Kernel size can't be greater than actual input size"
            % (
                " x ".join(str(v) for v in padded),
                " x ".join(str(v) for v in eff_k),
            )
        )

    if is_transposed:
        C_out_pg = int(w.shape[1])
        C_out = C_out_pg * g
    else:
        C_out = int(w.shape[0])
        C_out_pg = C_out // g

    if nd == 1:
        out = torch.empty((n_, C_out, OUT[0]), device=x.device, dtype=x.dtype)
        out_0s, out_1s, out_2s = int(out.stride(2)), 0, 0
    elif nd == 2:
        out = torch.empty((n_, C_out, OUT[0], OUT[1]), device=x.device, dtype=x.dtype)
        out_0s, out_1s, out_2s = int(out.stride(2)), int(out.stride(3)), 0
    else:
        out = torch.empty(
            (n_, C_out, OUT[0], OUT[1], OUT[2]), device=x.device, dtype=x.dtype
        )
        out_0s, out_1s, out_2s = (
            int(out.stride(2)),
            int(out.stride(3)),
            int(out.stride(4)),
        )

    KVOL = K[0] * K[1] * K[2]
    K12 = K[1] * K[2]
    KDIM = C_in_pg * KVOL

    M = n_ * OUT[0] * OUT[1] * OUT[2]
    if M <= 0 or C_out_pg <= 0 or KDIM <= 0 or C_out <= 0:
        return out

    if is_transposed:
        w_ic_s = int(w.stride(0))
        w_oc_s = int(w.stride(1))
    else:
        w_oc_s = int(w.stride(0))
        w_ic_s = int(w.stride(1))
    w_k0_s = int(w.stride(2))
    w_k1_s = int(w.stride(3)) if nd >= 2 else 0
    w_k2_s = int(w.stride(4)) if nd >= 3 else 0

    has_bias = bias is not None and getattr(bias, "numel", lambda: 0)() > 0

    out_ns = int(out.stride(0))
    out_cs = int(out.stride(1))
    runtimes = (
        n_,
        C_in_pg,
        C_out_pg,
        OUT[0],
        OUT[1],
        OUT[2],
        IN[0],
        IN[1],
        IN[2],
        KVOL,
        K12,
        K[2],
        S[0],
        S[1],
        S[2],
        P[0],
        P[1],
        P[2],
        DL[0],
        DL[1],
        DL[2],
        KDIM,
        int(x.stride(0)),
        int(x.stride(1)),
        x_0s,
        x_1s,
        x_2s,
        w_ic_s,
        w_oc_s,
        w_k0_s,
        w_k1_s,
        w_k2_s,
        out_ns,
        out_cs,
        out_0s,
        out_1s,
        out_2s,
        g,
    )
    out_shape = tuple(out.shape)
    HW = OUT[0] * OUT[1] * OUT[2]
    f32 = x.dtype == torch.float32
    fp_ok = x.dtype in (torch.float16, torch.bfloat16, torch.float32)

    plan = None
    if (
        not is_transposed
        and fp_ok
        and M * C_out_pg * KDIM < _COMPUTE_BOUND_MACS
        and int(n_) * g <= 255
    ):
        bs = 128
        grid = (triton.cdiv(HW, bs), C_out_pg, n_ * g)
        mode = 3 if (KDIM >= 24 or (nd == 1 and KDIM >= 14)) else 1
        use_c = True
        if mode == 3:
            if f32:
                if nd == 1:
                    mode = 5
                elif KDIM >= 48:
                    mode = 6
                else:
                    use_c = False
            else:
                if KDIM < 24 and C_in_pg % 2 == 0:
                    mode = 5
                elif KDIM >= 48 and nd != 1:
                    use_c = False
                else:
                    mode = 6
        else:
            mode = 5
        if use_c:
            small_c = {
                "OUT0_C": OUT[0],
                "OUT1_C": OUT[1],
                "OUT2_C": OUT[2],
                "IN0_C": IN[0],
                "IN1_C": IN[1],
                "IN2_C": IN[2],
                "KVOL_C": KVOL,
                "K12_C": K12,
                "K2_C": K[2],
                "CINP_C": C_in_pg,
                "COUTP_C": C_out_pg,
                "S0_C": S[0],
                "S1_C": S[1],
                "S2_C": S[2],
                "P0_C": P[0],
                "P1_C": P[1],
                "P2_C": P[2],
                "DL0_C": DL[0],
                "DL1_C": DL[1],
                "DL2_C": DL[2],
            }
        else:
            small_c = _SPATIAL_C_ZEROS
        ce = {
            "F32": f32,
            "HAS_BIAS": has_bias,
            "MODE": mode,
            "ND": nd,
            "BLOCK_C": 16,
            "BLOCK_S": bs,
            "BLOCK_K": 32,
            **small_c,
        }
        plan = ("small", out_shape, runtimes, grid, ce, 1)

    if (
        plan is None
        and not is_transposed
        and fp_ok
        and KVOL == 1
        and S[0] == 1
        and S[1] == 1
        and S[2] == 1
        and P[0] == 0
        and P[1] == 0
        and P[2] == 0
        and x.is_contiguous()
        and out.is_contiguous()
        and int(w.stride(1)) == 1
        and int(n_) * g <= 255
    ):
        BC = _next_pow2(C_out_pg, 16, 64)
        BKC = _next_pow2(C_in_pg, 16, 64)
        BS = _next_pow2(HW, 16, 512 if f32 else 1024)
        nw = 4 if f32 else 1
        grid = (triton.cdiv(HW, BS), triton.cdiv(C_out_pg, BC), n_ * g)
        gargs = (
            C_out_pg,
            C_in_pg,
            HW,
            g,
            int(x.stride(0)),
            C_in_pg * int(x.stride(1)),
            int(x.stride(1)),
            C_out_pg * w_oc_s,
            w_oc_s,
            out_ns,
            out_cs,
        )
        ce = {
            "F32": f32,
            "HAS_BIAS": has_bias,
            "BLOCK_C": BC,
            "BLOCK_S": BS,
            "BLOCK_K": BKC,
        }
        plan = ("gemm", out_shape, gargs, grid, ce, nw)

    if (
        plan is None
        and not is_transposed
        and fp_ok
        and x.is_contiguous()
        and w.is_contiguous()
        and out.is_contiguous()
        and KVOL > 1
        and (C_in_pg >= 8 or KVOL >= 16)
        and C_in * KVOL * n_ * HW <= (64 << 20)
        and int(n_) * g <= 255
    ):
        KDIM_pg = C_in_pg * KVOL
        BCG, BSG, BKG, NWG = _select_gemm_tiles(C_out_pg, KDIM_pg, f32, nd, HW)
        BS_I, BCI = _select_im2col_tiles(C_in, HW)
        exact = HW % BS_I == 0 and C_in % BCI == 0
        if exact and nd == 3 and HW >= 2048 and HW % 1024 == 0:
            BS_I = 1024
        if exact:
            inw = 4 if (f32 or nd in (1, 3)) else 2
        else:
            inw = 1 if f32 else 2
        igrid = (triton.cdiv(HW, BS_I), n_, triton.cdiv(C_in, BCI))
        ggrid = (
            triton.cdiv(HW, BSG),
            triton.cdiv(C_out_pg, BCG),
            n_ * g,
        )
        if (
            igrid[0] <= 65535
            and n_ <= 255
            and igrid[2] <= 255
            and ggrid[0] <= 65535
            and ggrid[1] <= 255
            and ggrid[2] <= 255
        ):
            M_total = n_ * HW
            col_shape = (C_in * KVOL, M_total)
            ice = {
                "F32": f32,
                "HAS_BIAS": has_bias,
                "MODE": 4 if exact else 2,
                "ND": nd,
                "BLOCK_C": BCI,
                "BLOCK_S": BS_I,
                "BLOCK_K": 32,
                **_SPATIAL_C_ZEROS,
            }
            gargs = (
                C_out_pg,
                KDIM_pg,
                HW,
                g,
                HW,
                KDIM_pg * M_total,
                M_total,
                C_out_pg * w_oc_s,
                w_oc_s,
                out_ns,
                out_cs,
            )
            gce = {
                "F32": f32,
                "HAS_BIAS": has_bias,
                "BLOCK_C": BCG,
                "BLOCK_S": BSG,
                "BLOCK_K": BKG,
            }
            plan = (
                "im2col",
                out_shape,
                col_shape,
                runtimes,
                igrid,
                ice,
                inw,
                gargs,
                ggrid,
                gce,
                NWG,
            )

    if plan is None:
        if is_transposed:
            BM, BN, BK, nw = _select_tiles(M, C_out_pg, KDIM, f32, nd)
            grid = (triton.cdiv(M, BM), triton.cdiv(C_out_pg, BN), g)
            ce = {
                "F32": f32,
                "HAS_BIAS": has_bias,
                "TRANSPOSED": True,
                "BLOCK_M": BM,
                "BLOCK_N": BN,
                "BLOCK_K": BK,
            }
            plan = ("transposed", out_shape, runtimes, grid, ce, nw)
        else:
            BC, BS, BK, nw = _select_spatial_tiles(
                M,
                C_out_pg,
                KDIM,
                f32,
                nd,
                any(DL[i] > 1 for i in range(nd)),
            )
            grid = (triton.cdiv(M, BS), triton.cdiv(C_out_pg, BC), g)
            ce = {
                "F32": f32,
                "HAS_BIAS": has_bias,
                "MODE": 0,
                "ND": nd,
                "BLOCK_C": BC,
                "BLOCK_S": BS,
                "BLOCK_K": BK,
                **_SPATIAL_C_ZEROS,
            }
            plan = ("spatial", out_shape, runtimes, grid, ce, nw)

    if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = plan

    kind = plan[0]
    if kind == "small":
        return _launch_small(plan, input, weight, bias)
    if kind == "im2col":
        return _launch_im2col(plan, input, weight, bias)
    if kind == "gemm":
        return _launch_gemm(plan, input, weight, bias)
    return _launch_fallback(plan, input, weight, bias)


__all__ = ["convolution"]
