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
import math
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Continuous UB capacity thresholds on Ascend 910B/910C (192 KB UB).
_SVD_UB_MAX_DIM = 64
_INV_UB_MAX_DIM = 32
_SVD_BLOCK_TILE = 64
_INV_BLOCK_TILE = 64
_STURM_HALF_LANES = 256


@lru_cache(maxsize=None)
def _get_vectorcore_count(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    if isinstance(props, dict):
        cores = props.get("num_vectorcore") or props.get("num_aicore")
    else:
        cores = getattr(props, "num_vectorcore", None) or getattr(
            props, "multi_processor_count", None
        )
    return int(cores) if cores else 1


@triton.jit
def _row_slice(mat, row_idx, B: tl.constexpr):
    return tl.reshape(tle.dsa.extract_slice(mat, (row_idx, 0), (1, B), (1, 1)), (B,))


@triton.jit
def _elem_get(vec, idx):
    return tl.sum(tle.dsa.extract_slice(vec, (idx,), (1,), (1,)), axis=0)


@triton.jit
def _hh_bidiag_ub(work, rows, cols, R, K, k_lim, BK: tl.constexpr):
    """In-UB Householder bidiagonalization returning upper bidiagonal (d_vec, e_vec)."""
    col_valid = cols < K
    d_vec = tl.zeros((BK,), dtype=tl.float32)
    e_vec = tl.zeros((BK,), dtype=tl.float32)
    for k in range(k_lim):
        col_k = tl.sum(tl.where(cols[None, :] == k, work, 0.0), axis=1)
        c_vec = tl.where((rows >= k) & (rows < R), col_k, 0.0)
        norm_x = tl.sqrt(tl.sum(c_vec * c_vec, axis=0))
        x0 = _elem_get(c_vec, k)
        alpha = tl.where(x0 >= 0.0, -norm_x, norm_x)
        d_vec = tl.where(cols == k, alpha, d_vec)
        v = tl.where(rows == k, x0 - alpha, c_vec)
        v_sq = tl.sum(v * v, axis=0)
        beta = tl.where(v_sq > 0.0, 2.0 / v_sq, 0.0)
        w = tl.sum(v[:, None] * work, axis=0) * beta
        w = tl.where((cols > k) & col_valid, w, 0.0)
        work = work - v[:, None] * w[None, :]
        if k + 1 < k_lim:
            row_k = _row_slice(work, k, BK)
            r_vec = tl.where((cols > k) & col_valid, row_k, 0.0)
            norm_r = tl.sqrt(tl.sum(r_vec * r_vec, axis=0))
            r0_v = _elem_get(r_vec, k + 1)
            gamma = tl.where(r0_v >= 0.0, -norm_r, norm_r)
            e_vec = tl.where(cols == k, gamma, e_vec)
            if k + 2 < k_lim:
                u = tl.where(cols == (k + 1), r0_v - gamma, r_vec)
                u_sq = tl.sum(u * u, axis=0)
                beta_r = tl.where(u_sq > 0.0, 2.0 / u_sq, 0.0)
                z = tl.sum(work * u[None, :], axis=1) * beta_r
                z = tl.where((rows > k) & (rows < R), z, 0.0)
                work = work - z[:, None] * u[None, :]
    return d_vec, e_vec


@triton.jit
def _sturm_pass(d2_src, e2_src, K, sig, FROM_GM: tl.constexpr):
    """Vectorized Sturm count on Golub-Kahan 2K x 2K symmetric tridiagonal H.

    Uses +1e-30 at exact zero pivots (matching Kahan's +0 convention since 0.0 < 0.0
    is False, ensuring the next step contributes the exact +1 sign change).
    """
    neg = tl.full(sig.shape, 1, dtype=tl.int32)
    q = -sig
    for k in range(K):
        if FROM_GM:
            d2 = tl.load(d2_src + k)
            e2 = tl.load(e2_src + k)
        else:
            d2 = _elem_get(d2_src, k)
            e2 = _elem_get(e2_src, k)
        q = -sig - d2 / tl.where(q == 0.0, 1.0e-30, q)
        neg += (q < 0.0).to(tl.int32)
        q = -sig - e2 / tl.where(q == 0.0, 1.0e-30, q)
        neg += (q < 0.0).to(tl.int32)
    return neg


@triton.jit
def _sturm_extrema(d2_src, e2_src, K, HALF: tl.constexpr, FROM_GM: tl.constexpr):
    """3-pass 256-way packed Sturm bisection for normalized (sigma_max, sigma_min)."""
    lanes = tl.arange(0, 2 * HALF)
    is_min = lanes >= HALF
    sub_i = lanes & (HALF - 1)
    sub_f = sub_i.to(tl.float32)
    inv_half: tl.constexpr = 1.0 / HALF

    g_max0 = 0.999 + (sub_f + 1.0) * (1.0015 * inv_half)
    g_min0 = (((65 + (sub_i // 4)) << 23) | ((sub_i & 3) << 21)).to(
        tl.float32, bitcast=True
    )
    lo_max = tl.full((), 0.999, dtype=tl.float32)
    hi_max = tl.full((), 2.0005, dtype=tl.float32)
    lo_min = tl.full((), 0.0, dtype=tl.float32)
    hi_min = tl.full((), 2.0005, dtype=tl.float32)
    t_max, t_min = 2 * K + 1, K + 2

    for p_it in tl.static_range(3):
        if p_it == 0:
            sig = tl.where(is_min, g_min0, g_max0)
        else:
            gm = lo_max + (sub_f + 1.0) * ((hi_max - lo_max) * inv_half)
            gn = lo_min + (sub_f + 1.0) * ((hi_min - lo_min) * inv_half)
            sig = tl.where(is_min, gn, gm)
        cnt = _sturm_pass(d2_src, e2_src, K, sig, FROM_GM)
        lo_max = tl.max(tl.where((~is_min) & (cnt < t_max), sig, lo_max), axis=0)
        hi_max = tl.min(tl.where((~is_min) & (cnt >= t_max), sig, hi_max), axis=0)
        lo_min = tl.max(tl.where(is_min & (cnt < t_min), sig, lo_min), axis=0)
        hi_min = tl.min(tl.where(is_min & (cnt >= t_min), sig, hi_min), axis=0)

    s_max = 0.5 * (lo_max + hi_max)
    s_min = tl.where(hi_min <= 2.5e-19, 0.0, 0.5 * (lo_min + hi_min))
    return s_max, s_min


@triton.jit
def _sturm_all_svals(d2_src, e2_src, K, HALF: tl.constexpr, FROM_GM: tl.constexpr):
    """Find all K singular values via 3-pass 256-way Sturm (for p='nuc')."""
    sub_i = tl.arange(0, HALF)
    sub_f = sub_i.to(tl.float32)
    inv_half: tl.constexpr = 1.0 / HALF
    g_all0 = (((65 + (sub_i // 4)) << 23) | ((sub_i & 3) << 21)).to(
        tl.float32, bitcast=True
    )
    s_sum = tl.full((), 0.0, dtype=tl.float32)
    inv_sum = tl.full((), 0.0, dtype=tl.float32)
    s_min = tl.full((), float("inf"), dtype=tl.float32)

    for j in range(K):
        tgt = K + j + 2
        lo = tl.full((), 0.0, dtype=tl.float32)
        hi = tl.full((), 2.0005, dtype=tl.float32)
        for p_it in tl.static_range(3):
            sig = g_all0 if p_it == 0 else lo + (sub_f + 1.0) * ((hi - lo) * inv_half)
            cnt = _sturm_pass(d2_src, e2_src, K, sig, FROM_GM)
            lo = tl.max(tl.where(cnt < tgt, sig, lo), axis=0)
            hi = tl.min(tl.where(cnt >= tgt, sig, hi), axis=0)
        sv = tl.where(hi <= 2.5e-19, 0.0, 0.5 * (lo + hi))
        s_min = tl.minimum(s_min, sv)
        safe_sv = tl.where(sv > 0.0, sv, 1.0)
        s_sum += sv
        inv_sum += tl.where(sv > 0.0, 1.0 / safe_sv, 0.0)

    return tl.where(s_min > 0.0, s_sum * inv_sum, float("inf"))


@triton.jit
def _finalize_svd_cond(
    d2_src,
    e2_src,
    bmax,
    k_lim,
    HALF: tl.constexpr,
    P_MODE: tl.constexpr,
    FROM_GM: tl.constexpr,
):
    if (P_MODE == 0) | (P_MODE == 1):
        s_max, s_min = _sturm_extrema(d2_src, e2_src, k_lim, HALF, FROM_GM)
        if P_MODE == 0:
            return tl.where(
                bmax == 0.0,
                float("nan"),
                tl.where(s_min > 0.0, s_max / s_min, float("inf")),
            )
        return tl.where(bmax > 0.0, s_min / s_max, float("nan"))
    res = _sturm_all_svals(d2_src, e2_src, k_lim, HALF, FROM_GM)
    return tl.where(bmax == 0.0, float("nan"), res)


# ---------------------------------------------------------------------------
# Kernel 1: UB-resident Householder Bidiagonalization + Sturm (max(m,n) <= 64)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["b_offset", "R", "K", "stride_b", "stride_r"])
def _cond_svd_ub_tle_kernel(
    A_ptr,
    out_ptr,
    b_offset,
    R,
    K,
    stride_b,
    stride_r,
    BR: tl.constexpr,
    BK: tl.constexpr,
    HALF: tl.constexpr,
    P_MODE: tl.constexpr,
    IS_ALIGNED: tl.constexpr,
):
    """UB-resident Householder bidiagonalization + 3-pass 256-way Sturm (max(m,n) <= 64)."""
    b = (b_offset + tl.program_id(0)).to(tl.int64)
    rows, cols = tl.arange(0, BR), tl.arange(0, BK)
    base = b * stride_b.to(tl.int64)

    if IS_ALIGNED:
        offs = rows[:, None] * BK + cols[None, :]
        a_ub = tle.dsa.alloc(
            [BR, BK], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
        )
        tle.dsa.copy(A_ptr + base + offs, a_ub, [BR, BK])
        work = tle.dsa.to_tensor(a_ub, writable=True)
    else:
        offs = rows[:, None] * stride_r + cols[None, :]
        lmask = (rows[:, None] < R) & (cols[None, :] < K)
        work = tl.load(A_ptr + base + offs, mask=lmask, other=0.0)
        work = tl.where(lmask, work, 0.0)

    scale = tl.max(tl.max(tl.abs(work), axis=1), axis=0)
    safe_scale = tl.where((scale > 0.0) & (scale < float("inf")), scale, 1.0)
    work = work / safe_scale
    s_chk = tl.sum(tl.sum(work, axis=1), axis=0)
    is_bad = (s_chk != s_chk) | (scale == float("inf")) | (scale == 0.0)
    k_lim = tl.where(is_bad | (K <= 1), 0, K)

    d_vec, e_vec = _hh_bidiag_ub(work, rows, cols, R, K, k_lim, BK)
    d = tl.where(cols < k_lim, tl.abs(d_vec), 0.0)
    e = tl.where(cols < (k_lim - 1), tl.abs(e_vec), 0.0)
    bmax = tl.maximum(tl.max(d, axis=0), tl.max(e, axis=0))
    inv_b = tl.where(bmax > 0.0, 1.0 / bmax, 1.0)
    d2, e2 = (d * inv_b) * (d * inv_b), (e * inv_b) * (e * inv_b)

    res = _finalize_svd_cond(d2, e2, bmax, k_lim, HALF, P_MODE, False)
    tl.store(out_ptr + b, tl.where(is_bad, float("nan"), tl.where(K == 1, 1.0, res)))


# ---------------------------------------------------------------------------
# Kernel 2: Hybrid Tiled Householder + UB 64x64 Tail + Sturm (max(m,n) > 64)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=["b_offset", "R", "K", "R_pad", "K_pad", "stride_b", "stride_r"]
)
def _cond_svd_blocked_tle_kernel(
    A_ptr,
    W_ptr,
    D_ptr,
    E_ptr,
    V_ptr,
    Y_ptr,
    out_ptr,
    b_offset,
    R,
    K,
    R_pad,
    K_pad,
    stride_b,
    stride_r,
    TILE: tl.constexpr,
    HALF: tl.constexpr,
    P_MODE: tl.constexpr,
):
    """Hybrid tiled Householder bidiagonalization + UB 64x64 tail for max(m,n) > 64."""
    b64 = (b_offset + tl.program_id(0)).to(tl.int64)
    t_idx = tl.arange(0, TILE)
    ub = tle.dsa.alloc([TILE, TILE], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    a_base = b64 * stride_b.to(tl.int64)
    w_base = tl.program_id(0).to(tl.int64) * R_pad.to(tl.int64) * K_pad.to(tl.int64)
    d_base = tl.program_id(0).to(tl.int64) * K_pad.to(tl.int64)
    v_base = tl.program_id(0).to(tl.int64) * R_pad.to(tl.int64)

    scale = tl.full((), 0.0, dtype=tl.float32)
    s_chk = tl.full((), 0.0, dtype=tl.float32)
    for r0 in range(0, R_pad, TILE):
        rr = r0 + t_idx
        for c0 in range(0, K_pad, TILE):
            cc = c0 + t_idx
            vmask = (rr[:, None] < R) & (cc[None, :] < K)
            val = tl.load(
                A_ptr + a_base + rr[:, None] * stride_r + cc[None, :],
                mask=vmask,
                other=0.0,
            )
            val = tl.where(vmask, val, 0.0)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(val), axis=1), axis=0))
            s_chk += tl.sum(tl.sum(val * 0.0, axis=1), axis=0)
            tl.store(W_ptr + w_base + rr[:, None] * K_pad + cc[None, :], val)

    is_bad = (s_chk != s_chk) | (scale == float("inf")) | (scale == 0.0)
    inv_scale = tl.where(is_bad, 1.0, 1.0 / tl.where(is_bad, 1.0, scale))
    for r0 in range(0, R_pad, TILE):
        rr = r0 + t_idx
        for c0 in range(0, K_pad, TILE):
            w_offs = rr[:, None] * K_pad + (c0 + t_idx)[None, :]
            tle.dsa.copy(W_ptr + w_base + w_offs, ub, [TILE, TILE])
            tl.store(
                W_ptr + w_base + w_offs,
                tle.dsa.to_tensor(ub, writable=True) * inv_scale,
            )

    k_active = tl.where(is_bad | (K <= 1), 0, K)
    k_switch = tl.minimum(k_active, tl.maximum(0, tl.maximum(K - TILE, R - TILE)))
    for k in range(k_switch):
        norm_sq = tl.full((), 0.0, dtype=tl.float32)
        x0 = tl.load(W_ptr + w_base + k * K_pad + k)
        r_start = (k // TILE) * TILE
        for r0 in range(r_start, R_pad, TILE):
            rr = r0 + t_idx
            col = tl.load(
                W_ptr + w_base + rr * K_pad + k,
                mask=(rr >= k) & (rr < R),
                other=0.0,
            )
            norm_sq += tl.sum(col * col, axis=0)
            tl.store(V_ptr + v_base + rr, col)

        alpha = tl.where(x0 >= 0.0, -tl.sqrt(norm_sq), tl.sqrt(norm_sq))
        tl.store(D_ptr + d_base + k, alpha)
        v0 = x0 - alpha
        v_sq = norm_sq - x0 * x0 + v0 * v0
        beta = tl.where(v_sq > 0.0, 2.0 / v_sq, 0.0)
        tl.store(V_ptr + v_base + k, v0)
        tl.debug_barrier()

        c_start = ((k + 1) // TILE) * TILE
        for c0 in range(c_start, K_pad, TILE):
            cc = c0 + t_idx
            w_acc = tl.zeros((TILE,), dtype=tl.float32)
            for r0 in range(r_start, R_pad, TILE):
                rr = r0 + t_idx
                vc = tl.load(V_ptr + v_base + rr)
                tle.dsa.copy(
                    W_ptr + w_base + rr[:, None] * K_pad + cc[None, :],
                    ub,
                    [TILE, TILE],
                )
                w_acc += tl.sum(
                    vc[:, None] * tle.dsa.to_tensor(ub, writable=False), axis=0
                )
            w_acc = tl.where((cc > k) & (cc < K), w_acc * beta, 0.0)
            for r0 in range(r_start, R_pad, TILE):
                rr = r0 + t_idx
                vc = tl.load(V_ptr + v_base + rr)
                w_offs = rr[:, None] * K_pad + cc[None, :]
                tle.dsa.copy(W_ptr + w_base + w_offs, ub, [TILE, TILE])
                tl.store(
                    W_ptr + w_base + w_offs,
                    tle.dsa.to_tensor(ub, writable=True) - vc[:, None] * w_acc[None, :],
                )
        tl.debug_barrier()

        if k + 1 < K:
            norm_sq_r = tl.full((), 0.0, dtype=tl.float32)
            r0_val = tl.load(W_ptr + w_base + k * K_pad + (k + 1))
            for c0 in range(c_start, K_pad, TILE):
                cc = c0 + t_idx
                row = tl.load(
                    W_ptr + w_base + k * K_pad + cc,
                    mask=(cc > k) & (cc < K),
                    other=0.0,
                )
                norm_sq_r += tl.sum(row * row, axis=0)
                tl.store(Y_ptr + d_base + cc, row)

            gamma = tl.where(r0_val >= 0.0, -tl.sqrt(norm_sq_r), tl.sqrt(norm_sq_r))
            tl.store(E_ptr + d_base + k, gamma)
            if k + 2 < K:
                u0 = r0_val - gamma
                u_sq = norm_sq_r - r0_val * r0_val + u0 * u0
                beta_r = tl.where(u_sq > 0.0, 2.0 / u_sq, 0.0)
                tl.store(Y_ptr + d_base + (k + 1), u0)
                tl.debug_barrier()

                r_next = ((k + 1) // TILE) * TILE
                for r0 in range(r_next, R_pad, TILE):
                    rr = r0 + t_idx
                    z_acc = tl.zeros((TILE,), dtype=tl.float32)
                    for c0 in range(c_start, K_pad, TILE):
                        cc = c0 + t_idx
                        uc = tl.load(Y_ptr + d_base + cc)
                        tle.dsa.copy(
                            W_ptr + w_base + rr[:, None] * K_pad + cc[None, :],
                            ub,
                            [TILE, TILE],
                        )
                        z_acc += tl.sum(
                            tle.dsa.to_tensor(ub, writable=False) * uc[None, :],
                            axis=1,
                        )
                    z_acc = tl.where((rr > k) & (rr < R), z_acc * beta_r, 0.0)
                    for c0 in range(c_start, K_pad, TILE):
                        cc = c0 + t_idx
                        uc = tl.load(Y_ptr + d_base + cc)
                        w_offs = rr[:, None] * K_pad + cc[None, :]
                        tle.dsa.copy(W_ptr + w_base + w_offs, ub, [TILE, TILE])
                        tl.store(
                            W_ptr + w_base + w_offs,
                            tle.dsa.to_tensor(ub, writable=True)
                            - z_acc[:, None] * uc[None, :],
                        )
                tl.debug_barrier()
        else:
            tl.store(E_ptr + d_base + k, 0.0)

    rem_r, rem_k = R - k_switch, k_active - k_switch
    if rem_k > 0:
        ro, co = k_switch + t_idx, k_switch + t_idx
        tmask = (ro[:, None] < R) & (co[None, :] < K)
        work = tl.load(
            W_ptr + w_base + ro[:, None] * K_pad + co[None, :],
            mask=tmask,
            other=0.0,
        )
        work = tl.where(tmask, work, 0.0)
        d_tail, e_tail = _hh_bidiag_ub(work, t_idx, t_idx, rem_r, rem_k, rem_k, TILE)
        tl.store(D_ptr + d_base + k_switch + t_idx, d_tail, mask=t_idx < rem_k)
        tl.store(E_ptr + d_base + k_switch + t_idx, e_tail, mask=t_idx < rem_k)
    tl.debug_barrier()

    bmax = tl.full((), 0.0, dtype=tl.float32)
    for k0 in range(0, K_pad, TILE):
        kk = k0 + t_idx
        dv = tl.abs(tl.load(D_ptr + d_base + kk, mask=kk < k_active, other=0.0))
        ev = tl.abs(tl.load(E_ptr + d_base + kk, mask=kk < (k_active - 1), other=0.0))
        bmax = tl.maximum(bmax, tl.maximum(tl.max(dv, axis=0), tl.max(ev, axis=0)))
    inv_b = tl.where(bmax > 0.0, 1.0 / bmax, 1.0)
    for k0 in range(0, K_pad, TILE):
        kk = k0 + t_idx
        km = kk < k_active
        dv = tl.load(D_ptr + d_base + kk, mask=km, other=0.0) * inv_b
        ev = tl.load(E_ptr + d_base + kk, mask=kk < (k_active - 1), other=0.0) * inv_b
        tl.store(D_ptr + d_base + kk, dv * dv, mask=km)
        tl.store(E_ptr + d_base + kk, ev * ev, mask=km)
    tl.debug_barrier()

    res = _finalize_svd_cond(
        D_ptr + d_base, E_ptr + d_base, bmax, k_active, HALF, P_MODE, True
    )
    tl.store(out_ptr + b64, tl.where(is_bad, float("nan"), tl.where(K == 1, 1.0, res)))


# ---------------------------------------------------------------------------
# Kernel 3: Fused Virtual-Pivoting Gauss-Jordan Inverse + Matrix Norm
# Exploits row-permutation invariance: ||P A^{-1}||_p == ||A^{-1}||_p
# ---------------------------------------------------------------------------


@triton.jit
def _compute_matrix_norm_ub(mat, rows, cols, N, NORM_MODE: tl.constexpr):
    """Matrix norm on zero-padded [BLOCK_N, BLOCK_N] UB matrix; returns (norm, nan_chk)."""
    if NORM_MODE == 0:
        s = tl.sum(tl.sum(mat * mat, axis=1), axis=0)
        return tl.sqrt(s), s
    elif (NORM_MODE == 1) | (NORM_MODE == 2):
        cs = tl.sum(tl.abs(mat), axis=0)
        val = (
            tl.max(tl.where(cols < N, cs, 0.0), axis=0)
            if NORM_MODE == 1
            else tl.min(tl.where(cols < N, cs, float("inf")), axis=0)
        )
        return val, tl.sum(cs, axis=0)
    else:
        rs = tl.sum(tl.abs(mat), axis=1)
        val = (
            tl.max(tl.where(rows < N, rs, 0.0), axis=0)
            if NORM_MODE == 3
            else tl.min(tl.where(rows < N, rs, float("inf")), axis=0)
        )
        return val, tl.sum(rs, axis=0)


@triton.jit
def _matrix_norm_gm(M_ptr, m_base, N, BLOCK_N: tl.constexpr, NORM_MODE: tl.constexpr):
    t_idx = tl.arange(0, BLOCK_N)
    if NORM_MODE == 0:
        s = tl.full((), 0.0, dtype=tl.float32)
        for i in range(N):
            for j0 in range(0, N, BLOCK_N):
                jj, jm = j0 + t_idx, (j0 + t_idx) < N
                v = tl.load(M_ptr + m_base + i * N + jj, mask=jm, other=0.0)
                s += tl.sum(tl.where(jm, v * v, 0.0), axis=0)
        return tl.sqrt(s)
    is_col: tl.constexpr = (NORM_MODE == 1) | (NORM_MODE == 2)
    is_max: tl.constexpr = (NORM_MODE == 1) | (NORM_MODE == 3)
    res = tl.full((), 0.0 if is_max else float("inf"), dtype=tl.float32)
    if is_col:
        for j0 in range(0, N, BLOCK_N):
            jj, jm = j0 + t_idx, (j0 + t_idx) < N
            cs = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for i in range(N):
                v = tl.load(M_ptr + m_base + i * N + jj, mask=jm, other=0.0)
                cs += tl.where(jm, tl.abs(v), 0.0)
            res = (
                tl.maximum(res, tl.max(tl.where(jm, cs, 0.0), axis=0))
                if is_max
                else tl.minimum(res, tl.min(tl.where(jm, cs, float("inf")), axis=0))
            )
    else:
        for i in range(N):
            rs = tl.full((), 0.0, dtype=tl.float32)
            for j0 in range(0, N, BLOCK_N):
                jj, jm = j0 + t_idx, (j0 + t_idx) < N
                v = tl.abs(tl.load(M_ptr + m_base + i * N + jj, mask=jm, other=0.0))
                rs += tl.sum(tl.where(jm, v, 0.0), axis=0)
            res = tl.maximum(res, rs) if is_max else tl.minimum(res, rs)
    return res


@libentry()
@triton.jit(do_not_specialize=["b_offset", "N", "stride_b", "stride_r"])
def _cond_inv_norm_tle_kernel(
    A_ptr,
    W_ptr,
    X_ptr,
    out_ptr,
    b_offset,
    N,
    stride_b,
    stride_r,
    BLOCK_N: tl.constexpr,
    NORM_MODE: tl.constexpr,
    IS_ALIGNED: tl.constexpr,
    IS_BLOCKED: tl.constexpr,
):
    """Fused matrix norm + virtual-pivoting Gauss-Jordan inverse norm."""
    b64 = (b_offset + tl.program_id(0)).to(tl.int64)
    a_base = b64 * stride_b.to(tl.int64)
    if not IS_BLOCKED:
        rows, cols = tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_N)
        rf, nf = rows.to(tl.float32), N.to(tl.float32)

        if IS_ALIGNED:
            offs = rows[:, None] * BLOCK_N + cols[None, :]
            a_ub = tle.dsa.alloc(
                [BLOCK_N, BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
            )
            tle.dsa.copy(A_ptr + a_base + offs, a_ub, [BLOCK_N, BLOCK_N])
            work = tle.dsa.to_tensor(a_ub, writable=True)
        else:
            offs = rows[:, None] * stride_r + cols[None, :]
            lmask = (rows[:, None] < N) & (cols[None, :] < N)
            work = tl.load(A_ptr + a_base + offs, mask=lmask, other=0.0)
            work = tl.where(lmask, work, 0.0)

        scale = tl.max(tl.max(tl.abs(work), axis=1), axis=0)
        safe_scale = tl.where((scale > 0.0) & (scale < float("inf")), scale, 1.0)
        work = work / safe_scale

        norm_a, nan_chk = _compute_matrix_norm_ub(work, rows, cols, N, NORM_MODE)
        is_bad = (nan_chk != nan_chk) | (scale == float("inf")) | (scale == 0.0)
        inv = tl.where((rows[:, None] == cols[None, :]) & (rows[:, None] < N), 1.0, 0.0)
        act = (rf < nf).to(tl.float32)
        singular = tl.where(is_bad, 1.0, 0.0)
        k_lim = tl.where(is_bad, 0, N)

        for k in range(k_lim):
            ck = tl.sum(tl.where(cols[None, :] == k, work, 0.0), axis=1)
            mag = tl.abs(ck)
            ac = tl.where((act > 0.0) & (mag == mag), mag, -1.0)
            pval = tl.max(ac, axis=0)
            pf = tl.min(tl.where(ac == pval, rf, float(BLOCK_N)), axis=0)
            pf = tl.where(pf >= float(BLOCK_N), k.to(tl.float32), pf)
            pi = pf.to(tl.int32)
            piv = _elem_get(ck, pi)
            bad_p = (piv == 0.0) | (piv != piv) | (tl.abs(piv) == float("inf"))
            singular += tl.where(bad_p, 1.0, 0.0)
            inv_piv = tl.where(bad_p, 0.0, 1.0 / tl.where(bad_p, 1.0, piv))

            row_w = _row_slice(work, pi, BLOCK_N) * inv_piv
            row_x = _row_slice(inv, pi, BLOCK_N) * inv_piv
            is_pi = rows == pi
            fac = tl.where(is_pi | (rows >= N), 0.0, ck)

            work = work - fac[:, None] * row_w[None, :]
            work = tle.dsa.insert_slice(
                work, tl.reshape(row_w, (1, BLOCK_N)), (pi, 0), (1, BLOCK_N), (1, 1)
            )
            inv = inv - fac[:, None] * row_x[None, :]
            inv = tle.dsa.insert_slice(
                inv, tl.reshape(row_x, (1, BLOCK_N)), (pi, 0), (1, BLOCK_N), (1, 1)
            )
            act = act * (1.0 - is_pi.to(tl.float32))

        norm_inv, _ = _compute_matrix_norm_ub(inv, rows, cols, N, NORM_MODE)
        cond = tl.where(singular > 0.0, float("inf"), norm_a * norm_inv)
        tl.store(out_ptr + b64, tl.where(cond != cond, float("inf"), cond))
    else:
        t_idx = tl.arange(0, BLOCK_N)
        m_base = tl.program_id(0).to(tl.int64) * N.to(tl.int64) * N.to(tl.int64)
        s_chk = tl.full((), 0.0, dtype=tl.float32)
        scale = tl.full((), 0.0, dtype=tl.float32)
        for i in range(N):
            for j0 in range(0, N, BLOCK_N):
                jj, jm = j0 + t_idx, (j0 + t_idx) < N
                val = tl.load(A_ptr + a_base + i * stride_r + jj, mask=jm, other=0.0)
                val = tl.where(jm, val, 0.0)
                s_chk += tl.sum(val * 0.0, axis=0)
                scale = tl.maximum(scale, tl.max(tl.abs(val), axis=0))

        if (s_chk != s_chk) | (scale == float("inf")) | (scale == 0.0):
            tl.store(out_ptr + b64, float("inf"))
        else:
            inv_scale = 1.0 / scale
            for i in range(N):
                for j0 in range(0, N, BLOCK_N):
                    jj, jm = j0 + t_idx, (j0 + t_idx) < N
                    val = tl.load(
                        A_ptr + a_base + i * stride_r + jj, mask=jm, other=0.0
                    )
                    tl.store(W_ptr + m_base + i * N + jj, val * inv_scale, mask=jm)
                    tl.store(
                        X_ptr + m_base + i * N + jj,
                        tl.where(jj == i, 1.0, 0.0),
                        mask=jm,
                    )
            tl.debug_barrier()

            norm_a = _matrix_norm_gm(W_ptr, m_base, N, BLOCK_N, NORM_MODE)
            singular = tl.full((), 0.0, dtype=tl.float32)
            for k in range(N):
                best_val, best_row = tl.full((), -1.0, dtype=tl.float32), k
                for i in range(k, N):
                    v = tl.abs(tl.load(W_ptr + m_base + i * N + k))
                    ib = v > best_val
                    best_val = tl.where(ib, v, best_val)
                    best_row = tl.where(ib, i, best_row)
                if best_row != k:
                    for j0 in range(0, N, BLOCK_N):
                        jj, jm = j0 + t_idx, (j0 + t_idx) < N
                        wk = tl.load(W_ptr + m_base + k * N + jj, mask=jm)
                        wp = tl.load(W_ptr + m_base + best_row * N + jj, mask=jm)
                        tl.store(W_ptr + m_base + k * N + jj, wp, mask=jm)
                        tl.store(W_ptr + m_base + best_row * N + jj, wk, mask=jm)
                        xk = tl.load(X_ptr + m_base + k * N + jj, mask=jm)
                        xp = tl.load(X_ptr + m_base + best_row * N + jj, mask=jm)
                        tl.store(X_ptr + m_base + k * N + jj, xp, mask=jm)
                        tl.store(X_ptr + m_base + best_row * N + jj, xk, mask=jm)
                    tl.debug_barrier()

                piv = tl.load(W_ptr + m_base + k * N + k)
                bad_p = (piv == 0.0) | (piv != piv) | (tl.abs(piv) == float("inf"))
                singular += tl.where(bad_p, 1.0, 0.0)
                inv_piv = tl.where(bad_p, 0.0, 1.0 / tl.where(bad_p, 1.0, piv))
                for j0 in range(0, N, BLOCK_N):
                    jj, jm = j0 + t_idx, (j0 + t_idx) < N
                    tl.store(
                        W_ptr + m_base + k * N + jj,
                        tl.load(W_ptr + m_base + k * N + jj, mask=jm) * inv_piv,
                        mask=jm,
                    )
                    tl.store(
                        X_ptr + m_base + k * N + jj,
                        tl.load(X_ptr + m_base + k * N + jj, mask=jm) * inv_piv,
                        mask=jm,
                    )
                tl.debug_barrier()

                for i in range(N):
                    if i != k:
                        fac = tl.load(W_ptr + m_base + i * N + k)
                        if fac != 0.0:
                            for j0 in range(0, N, BLOCK_N):
                                jj, jm = j0 + t_idx, (j0 + t_idx) < N
                                wi = tl.load(W_ptr + m_base + i * N + jj, mask=jm)
                                wk = tl.load(W_ptr + m_base + k * N + jj, mask=jm)
                                xi = tl.load(X_ptr + m_base + i * N + jj, mask=jm)
                                xk = tl.load(X_ptr + m_base + k * N + jj, mask=jm)
                                tl.store(
                                    W_ptr + m_base + i * N + jj, wi - fac * wk, mask=jm
                                )
                                tl.store(
                                    X_ptr + m_base + i * N + jj, xi - fac * xk, mask=jm
                                )
                tl.debug_barrier()

            norm_inv = _matrix_norm_gm(X_ptr, m_base, N, BLOCK_N, NORM_MODE)
            cond = tl.where(singular > 0.0, float("inf"), norm_a * norm_inv)
            tl.store(out_ptr + b64, tl.where(cond != cond, float("inf"), cond))


def _prepare_batched_view(A: torch.Tensor):
    *batch_dims, m, n = A.shape
    batch_size = math.prod(batch_dims) if batch_dims else 1
    if len(batch_dims) == 0:
        return A.unsqueeze(0), batch_dims, 1
    if len(batch_dims) == 1:
        return A, batch_dims, batch_size
    try:
        return A.view(batch_size, m, n), batch_dims, batch_size
    except RuntimeError:
        return A.contiguous().view(batch_size, m, n), batch_dims, batch_size


_P_MAP = {
    None: ("svd", 0),
    "fro": ("norm", 0),
    "nuc": ("svd", 2),
    2: ("svd", 0),
    -2: ("svd", 1),
    1: ("norm", 1),
    -1: ("norm", 2),
    float("inf"): ("norm", 3),
    float("-inf"): ("norm", 4),
}


def _parse_p(p):
    if p in _P_MAP:
        return _P_MAP[p]
    raise RuntimeError(f"linalg.cond: Invalid norm order {p}")


def linalg_cond(A: torch.Tensor, p=None) -> torch.Tensor:
    """Computes the condition number of a matrix on Ascend NPU using dynamic TLE/Triton kernels.

    Args:
        A: Input tensor of shape (*, m, n) with dtype torch.float32.
        p: Norm order. Supports None, 2, -2, 'fro', 'nuc', 1, -1, float('inf'), float('-inf').

    Returns:
        Tensor of shape (*) containing the condition number(s).
    """
    logger.debug("GEMS_ASCEND LINALG_COND")

    if A.ndim < 2:
        raise RuntimeError(
            f"linalg.cond: The input tensor A must be at least 2-dimensional, got {A.ndim}D"
        )
    if A.dtype != torch.float32:
        raise RuntimeError(
            f"linalg.cond: Only torch.float32 is supported on Ascend, got {A.dtype}"
        )

    family, mode = _parse_p(p)
    *batch_dims, m, n = A.shape

    if p not in (None, 2, -2) and m != n:
        raise RuntimeError(
            f"linalg.cond(ord={p}): A must be batches of square matrices, "
            f"but they are {m} by {n} matrices"
        )

    batch_size = math.prod(batch_dims) if batch_dims else 1
    if batch_size == 0:
        return torch.empty(batch_dims, dtype=A.dtype, device=A.device)
    if m == 0 or n == 0:
        return torch.zeros(batch_dims, dtype=A.dtype, device=A.device)

    A3, batch_dims, batch_size = _prepare_batched_view(A)
    out = torch.empty((batch_size,), dtype=torch.float32, device=A.device)
    vcores = _get_vectorcore_count(A.device.index or 0)
    max_chunk = vcores * 512

    with torch_device_fn.device(A.device):
        if family == "svd":
            p_mode = mode
            if m > n or (m == n and A3.stride(2) <= A3.stride(1)):
                A_eff = A3
            else:
                A_eff = A3.transpose(1, 2)
            if A_eff.stride(2) != 1:
                A_eff = A_eff.contiguous()
            R, K = A_eff.shape[1], A_eff.shape[2]
            stride_b, stride_r = A_eff.stride(0), A_eff.stride(1)

            if R <= _SVD_UB_MAX_DIM and K <= _SVD_UB_MAX_DIM:
                BR, BK = max(8, triton.next_power_of_2(R)), max(
                    8, triton.next_power_of_2(K)
                )
                is_aligned = (R == BR) and (K == BK) and (stride_r == K)
                for b0 in range(0, batch_size, max_chunk):
                    chunk = min(max_chunk, batch_size - b0)
                    _cond_svd_ub_tle_kernel[(chunk,)](
                        A_eff,
                        out,
                        b0,
                        R,
                        K,
                        stride_b,
                        stride_r,
                        BR=BR,
                        BK=BK,
                        HALF=_STURM_HALF_LANES,
                        P_MODE=p_mode,
                        IS_ALIGNED=is_aligned,
                        multibuffer=False,
                    )
            else:
                tile = _SVD_BLOCK_TILE
                R_pad = ((R + tile - 1) // tile) * tile
                K_pad = ((K + tile - 1) // tile) * tile
                blk_chunk = min(batch_size, vcores)
                W = torch.empty(
                    (blk_chunk, R_pad, K_pad), dtype=torch.float32, device=A.device
                )
                D = torch.empty(
                    (blk_chunk, K_pad), dtype=torch.float32, device=A.device
                )
                E = torch.empty(
                    (blk_chunk, K_pad), dtype=torch.float32, device=A.device
                )
                V = torch.empty(
                    (blk_chunk, R_pad), dtype=torch.float32, device=A.device
                )
                Y = torch.empty(
                    (blk_chunk, K_pad), dtype=torch.float32, device=A.device
                )
                for b0 in range(0, batch_size, blk_chunk):
                    chunk = min(blk_chunk, batch_size - b0)
                    _cond_svd_blocked_tle_kernel[(chunk,)](
                        A_eff,
                        W,
                        D,
                        E,
                        V,
                        Y,
                        out,
                        b0,
                        R,
                        K,
                        R_pad,
                        K_pad,
                        stride_b,
                        stride_r,
                        TILE=tile,
                        HALF=_STURM_HALF_LANES,
                        P_MODE=p_mode,
                        multibuffer=False,
                    )
        else:
            A_eff = A3 if A3.stride(2) == 1 else A3.contiguous()
            stride_b, stride_r = A_eff.stride(0), A_eff.stride(1)
            if n <= _INV_UB_MAX_DIM:
                BLOCK_N = max(8, triton.next_power_of_2(n))
                is_aligned = (n == BLOCK_N) and (stride_r == n)
                for b0 in range(0, batch_size, max_chunk):
                    chunk = min(max_chunk, batch_size - b0)
                    _cond_inv_norm_tle_kernel[(chunk,)](
                        A_eff,
                        A_eff,
                        A_eff,
                        out,
                        b0,
                        n,
                        stride_b,
                        stride_r,
                        BLOCK_N=BLOCK_N,
                        NORM_MODE=mode,
                        IS_ALIGNED=is_aligned,
                        IS_BLOCKED=False,
                        multibuffer=False,
                    )
            else:
                blk_chunk = min(batch_size, vcores)
                W = torch.empty((blk_chunk, n, n), dtype=torch.float32, device=A.device)
                X = torch.empty((blk_chunk, n, n), dtype=torch.float32, device=A.device)
                for b0 in range(0, batch_size, blk_chunk):
                    chunk = min(blk_chunk, batch_size - b0)
                    _cond_inv_norm_tle_kernel[(chunk,)](
                        A_eff,
                        W,
                        X,
                        out,
                        b0,
                        n,
                        stride_b,
                        stride_r,
                        BLOCK_N=_INV_BLOCK_TILE,
                        NORM_MODE=mode,
                        IS_ALIGNED=False,
                        IS_BLOCKED=True,
                        multibuffer=False,
                    )

    if batch_dims:
        return out.view(batch_dims)
    return out.squeeze(0)


def linalg_cond_p_str(A: torch.Tensor, p: str) -> torch.Tensor:
    """Dispatch wrapper for aten::linalg_cond.p_str (string p values like 'fro', 'nuc')."""
    logger.debug("GEMS_ASCEND LINALG_COND_P_STR")
    return linalg_cond(A, p)
