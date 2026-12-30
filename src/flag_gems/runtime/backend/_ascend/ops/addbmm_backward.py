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

"""Fused dynamic ``addbmm_backward`` for Ascend NPU using FlagTree + TLE/DSA.

Computes all requested ``aten::addbmm`` gradients in a single fused launch:

    grad_bias[m, n]      = beta  * grad_output[m, n]
    grad_batch1[b, m, k] = alpha * sum_n grad_output[m, n] * batch2[b, k, n]
    grad_batch2[b, k, n] = alpha * sum_m batch1[b, m, k] * grad_output[m, n]

Two dynamic kernels (0 static shape/stride constexpr, 0 hardcoded core counts):
1. ``_addbmm_backward_m1_kernel``: skinny ``M == 1`` fused AIV vector kernel.
   Aligned full rows use direct loads and stores with a separate masked K tail.
2. ``_addbmm_backward_cube_tle_kernel``: general ``M > 1`` fused persistent AIC
   Cube+TLE kernel with ``GRAD_RESIDENT`` L1 reuse (loads shared ``grad_output``
   once per AIC core with ``grad_bias`` decoupled in UB) and multi-tile fallback
   for large ``(M, N)``.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.ops.addbmm import addbmm_backward as _generic_addbmm_backward
from flag_gems.ops.to import to_copy
from flag_gems.runtime import torch_device_fn

from ..native_runtime import get_raw_stream_no_wait

logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def _device_cores(dev_index):
    from triton.runtime import driver

    props = driver.active.utils.get_device_properties(dev_index)
    return int(props["num_aicore"]), int(props["num_vectorcore"])


def _next_pow2(x, lo=16):
    v = lo
    while v < x:
        v *= 2
    return v


@triton.jit(
    do_not_specialize=["B", "N", "K", "alpha", "beta", "sB1_b", "sB2_b", "sB2_k"]
)
def _addbmm_backward_m1_kernel(
    g_ptr,
    b1_ptr,
    b2_ptr,
    gb_ptr,
    g1_ptr,
    g2_ptr,
    alpha,
    beta,
    B,
    N,
    K,
    sG_n,
    sB1_b,
    sB1_k,
    sB2_b,
    sB2_k,
    sB2_n,
    BK: tl.constexpr,
    BN: tl.constexpr,
    NEED_BIAS: tl.constexpr,
    NEED_B1: tl.constexpr,
    NEED_B2: tl.constexpr,
    FULL_ROW: tl.constexpr,
    SINGLE_N_TILE: tl.constexpr,
    B2_COL_MAJOR: tl.constexpr,
):
    """Fused AIV vector kernel for M == 1 (GEMV + outer product + bias)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = g_ptr.dtype.element_ty

    # The last program has the fewest full K tiles. Keep bias off pid 0.
    if NEED_BIAS and pid == nprog - 1:
        for n0 in range(0, N, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < N
            gv = tl.load(g_ptr + offs_n * sG_n, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(gb_ptr + offs_n, (gv * beta).to(dtype), mask=mask_n)

    if not (NEED_B1 or NEED_B2):
        return

    k_local = tl.arange(0, BK)

    # Scale the completed products, as in the Cube path. Scaling G first
    # can overflow or destroy cancellation before the reduction.
    if FULL_ROW:
        offs_n = tl.arange(0, BN)
        g = tl.load(g_ptr + offs_n).to(tl.float32)
        nfull_k = K // BK
        total_full = B * nfull_k

        nit = (total_full - pid + nprog - 1) // nprog
        for i in range(nit):
            t = pid + i * nprog
            b = t // nfull_k
            k0 = (t - b * nfull_k) * BK
            b64 = b.to(tl.int64)
            k_rows = (k0 + k_local[:, None]).to(tl.int64)
            if NEED_B1:
                b2_2d = tl.load(
                    b2_ptr + b64 * sB2_b + k_rows * sB2_k + offs_n[None, :]
                ).to(tl.float32)
                g1_val = tl.sum(b2_2d * g[None, :], axis=1) * alpha
                tl.store(g1_ptr + b64 * K + k0 + k_local, g1_val.to(dtype))
            if NEED_B2:
                b1_val = tl.load(b1_ptr + b64 * sB1_b + (k0 + k_local) * sB1_k).to(
                    tl.float32
                )
                tl.store(
                    g2_ptr + b64 * K * N + k_rows * N + offs_n[None, :],
                    (b1_val[:, None] * g[None, :] * alpha).to(dtype),
                )

        if K - nfull_k * BK > 0:
            offs_k = nfull_k * BK + k_local
            mask_k = offs_k < K
            # Start tails halfway around the grid so small batches do not
            # queue them behind the first full tiles or the bias store.
            for b in range((pid + nprog // 2) % nprog, B, nprog):
                b64 = b.to(tl.int64)
                k_rows = offs_k[:, None].to(tl.int64)
                if NEED_B1:
                    b2_2d = tl.load(
                        b2_ptr + b64 * sB2_b + k_rows * sB2_k + offs_n[None, :],
                        mask=mask_k[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    g1_val = tl.sum(b2_2d * g[None, :], axis=1) * alpha
                    tl.store(g1_ptr + b64 * K + offs_k, g1_val.to(dtype), mask=mask_k)
                if NEED_B2:
                    b1_val = tl.load(
                        b1_ptr + b64 * sB1_b + offs_k * sB1_k, mask=mask_k, other=0.0
                    ).to(tl.float32)
                    tl.store(
                        g2_ptr + b64 * K * N + k_rows * N + offs_n[None, :],
                        (b1_val[:, None] * g[None, :] * alpha).to(dtype),
                        mask=mask_k[:, None],
                    )
    else:
        # Reuse the upstream row across K tiles even for transposed B2.
        if SINGLE_N_TILE:
            cols = tl.arange(0, BN)
            g_row = tl.load(g_ptr + cols * sG_n, mask=cols < N, other=0.0).to(
                tl.float32
            )
        n_tiles_k = tl.cdiv(K, BK)
        for t in range(pid, B * n_tiles_k, nprog):
            b = t // n_tiles_k
            offs_k = (t - b * n_tiles_k) * BK + k_local
            mask_k = offs_k < K
            b64 = b.to(tl.int64)
            k_rows = offs_k[:, None].to(tl.int64)
            b1_val = (
                tl.load(
                    b1_ptr + b64 * sB1_b + offs_k * sB1_k, mask=mask_k, other=0.0
                ).to(tl.float32)
                if NEED_B2
                else tl.zeros((BK,), dtype=tl.float32)
            )
            g1_acc = tl.zeros((BK,), dtype=tl.float32)
            for n0 in range(0, BN if SINGLE_N_TILE else N, BN):
                offs_n = n0 + tl.arange(0, BN)
                mask_n = offs_n < N
                m2d = mask_k[:, None] & mask_n[None, :]
                if SINGLE_N_TILE:
                    g = g_row
                else:
                    g = tl.load(g_ptr + offs_n * sG_n, mask=mask_n, other=0.0).to(
                        tl.float32
                    )
                if NEED_B1:
                    if B2_COL_MAJOR:
                        # Load contiguous K rows. Gathering strided N lanes can
                        # exhaust UB for a transposed matrix with a large pitch.
                        b2_nk = tl.load(
                            b2_ptr
                            + b64 * sB2_b
                            + offs_n[:, None].to(tl.int64) * sB2_n
                            + offs_k[None, :],
                            mask=mask_n[:, None] & mask_k[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        g1_acc += tl.sum(b2_nk * g[:, None], axis=0)
                    else:
                        b2_2d = tl.load(
                            b2_ptr + b64 * sB2_b + k_rows * sB2_k + offs_n[None, :],
                            mask=m2d,
                            other=0.0,
                        ).to(tl.float32)
                        g1_acc += tl.sum(b2_2d * g[None, :], axis=1)
                if NEED_B2:
                    tl.store(
                        g2_ptr + b64 * K * N + k_rows * N + offs_n[None, :],
                        (b1_val[:, None] * g[None, :] * alpha).to(dtype),
                        mask=m2d,
                    )
            if NEED_B1:
                tl.store(
                    g1_ptr + b64 * K + offs_k, (g1_acc * alpha).to(dtype), mask=mask_k
                )


@triton.jit(
    do_not_specialize=[
        "B",
        "M",
        "N",
        "K",
        "alpha",
        "beta",
        "sG_m",
        "sB1_b",
        "sB1_m",
        "sB2_b",
        "sB2_k",
    ]
)
def _addbmm_backward_cube_tle_kernel(
    g_ptr,
    b1_ptr,
    b2_ptr,
    gb_ptr,
    g1_ptr,
    g2_ptr,
    alpha,
    beta,
    B,
    M,
    N,
    K,
    sG_m,
    sG_n,
    sB1_b,
    sB1_m,
    sB1_k,
    sB2_b,
    sB2_k,
    sB2_n,
    BM1: tl.constexpr,
    BN1: tl.constexpr,
    BK1: tl.constexpr,
    BM2: tl.constexpr,
    BN2: tl.constexpr,
    BK2: tl.constexpr,
    NEED_BIAS: tl.constexpr,
    NEED_B1: tl.constexpr,
    NEED_B2: tl.constexpr,
    GRAD_RESIDENT: tl.constexpr,
    USE_TLE_L1: tl.constexpr,
    B1_COL_MAJOR: tl.constexpr,
    B2_COL_MAJOR: tl.constexpr,
):
    """Single-launch fused persistent Cube+TLE kernel for general M > 1."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = g_ptr.dtype.element_ty

    if GRAD_RESIDENT:
        # Phase 0: grad_bias decoupled in UB so Cube L1 g_tile stays pure L1.
        if NEED_BIAS and pid == 0:
            if USE_TLE_L1:
                gb_ub = tle.dsa.alloc([BM1, BK1], dtype, tle.dsa.ascend.UB)
                gb_in = tl.make_block_ptr(
                    g_ptr, (M, N), (sG_m, 1), (0, 0), (BM1, BK1), (1, 0)
                )
                tle.dsa.copy(gb_in, gb_ub, [BM1, BK1])
                gv = tle.dsa.to_tensor(gb_ub, writable=False).to(tl.float32)
                ob_bp = tl.make_block_ptr(
                    gb_ptr, (M, N), (N, 1), (0, 0), (BM1, BK1), (1, 0)
                )
                tl.store(ob_bp, (gv * beta).to(dtype))
            else:
                gb_in = tl.make_block_ptr(
                    g_ptr, (M, N), (sG_m, sG_n), (0, 0), (BM1, BK1), (1, 0)
                )
                gv = tl.load(gb_in, boundary_check=(0, 1), padding_option="zero").to(
                    tl.float32
                )
                ob_bp = tl.make_block_ptr(
                    gb_ptr, (M, N), (N, 1), (0, 0), (BM1, BK1), (1, 0)
                )
                tl.store(ob_bp, (gv * beta).to(dtype), boundary_check=(0, 1))

        if NEED_B1 or NEED_B2:
            if USE_TLE_L1:
                g_l1 = tle.dsa.alloc([BM1, BK1], dtype, tle.dsa.ascend.L1)
                g_bp = tl.make_block_ptr(
                    g_ptr, (M, N), (sG_m, 1), (0, 0), (BM1, BK1), (1, 0)
                )
                with tle.dsa.hint(inter_no_alias=True):
                    tle.dsa.copy(g_bp, g_l1, [BM1, BK1])
                g_tile = tle.dsa.to_tensor(g_l1, writable=False)
            else:
                g_bp = tl.make_block_ptr(
                    g_ptr, (M, N), (sG_m, sG_n), (0, 0), (BM1, BK1), (1, 0)
                )
                g_tile = tl.load(g_bp, boundary_check=(0, 1), padding_option="zero")

            if NEED_B1:
                tn1 = tl.cdiv(K, BN1)
                tot1 = B * tn1
                if USE_TLE_L1:
                    b2_l1 = tle.dsa.alloc([BN1, BK1], dtype, tle.dsa.ascend.L1)
                    nit1 = (tot1 - pid + nprog - 1) // nprog
                    for i in tle.dsa.pipeline(0, nit1, 1, num_stages=2):
                        t = pid + i * nprog
                        b = t // tn1
                        k0 = (t - b * tn1) * BN1
                        b2_bp = tl.make_block_ptr(
                            b2_ptr + b.to(tl.int64) * sB2_b,
                            (K, N),
                            (sB2_k, 1),
                            (k0, 0),
                            (BN1, BK1),
                            (1, 0),
                        )
                        with tle.dsa.hint(inter_no_alias=True):
                            tle.dsa.copy(b2_bp, b2_l1, [BN1, BK1])
                        acc1 = tl.dot(
                            g_tile,
                            tl.trans(tle.dsa.to_tensor(b2_l1, writable=False)),
                            input_precision="ieee",
                            out_dtype=tl.float32,
                        )
                        o1_bp = tl.make_block_ptr(
                            g1_ptr + b.to(tl.int64) * M * K,
                            (M, K),
                            (K, 1),
                            (0, k0),
                            (BM1, BN1),
                            (1, 0),
                        )
                        tl.store(o1_bp, (acc1 * alpha).to(dtype))
                else:
                    for t in range(pid, tot1, nprog):
                        b = t // tn1
                        k0 = (t - b * tn1) * BN1
                        b2_base = b2_ptr + b.to(tl.int64) * sB2_b
                        if B2_COL_MAJOR:
                            b2_bp = tl.make_block_ptr(
                                b2_base, (N, K), (sB2_n, 1), (0, k0), (BK1, BN1), (1, 0)
                            )
                        else:
                            b2_bp = tl.make_block_ptr(
                                b2_base, (N, K), (1, sB2_k), (0, k0), (BK1, BN1), (0, 1)
                            )
                        b2t = tl.load(
                            b2_bp, boundary_check=(0, 1), padding_option="zero"
                        )
                        acc1 = tl.dot(
                            g_tile, b2t, input_precision="ieee", out_dtype=tl.float32
                        )
                        o1_bp = tl.make_block_ptr(
                            g1_ptr + b.to(tl.int64) * M * K,
                            (M, K),
                            (K, 1),
                            (0, k0),
                            (BM1, BN1),
                            (1, 0),
                        )
                        tl.store(o1_bp, (acc1 * alpha).to(dtype), boundary_check=(0, 1))

            if NEED_B2:
                tm2 = tl.cdiv(K, BM2)
                tot2 = B * tm2
                if USE_TLE_L1:
                    b1_l1 = tle.dsa.alloc([BM1, BM2], dtype, tle.dsa.ascend.L1)
                    nit2 = (tot2 - pid + nprog - 1) // nprog
                    for i in tle.dsa.pipeline(0, nit2, 1, num_stages=2):
                        t = pid + i * nprog
                        b = t // tm2
                        k0 = (t - b * tm2) * BM2
                        b1_bp = tl.make_block_ptr(
                            b1_ptr + b.to(tl.int64) * sB1_b,
                            (M, K),
                            (sB1_m, 1),
                            (0, k0),
                            (BM1, BM2),
                            (1, 0),
                        )
                        with tle.dsa.hint(inter_no_alias=True):
                            tle.dsa.copy(b1_bp, b1_l1, [BM1, BM2])
                        acc2 = tl.dot(
                            tl.trans(tle.dsa.to_tensor(b1_l1, writable=False)),
                            g_tile,
                            input_precision="ieee",
                            out_dtype=tl.float32,
                        )
                        o2_bp = tl.make_block_ptr(
                            g2_ptr + b.to(tl.int64) * K * N,
                            (K, N),
                            (N, 1),
                            (k0, 0),
                            (BM2, BK1),
                            (1, 0),
                        )
                        tl.store(o2_bp, (acc2 * alpha).to(dtype))
                else:
                    for t in range(pid, tot2, nprog):
                        b = t // tm2
                        k0 = (t - b * tm2) * BM2
                        b1_base = b1_ptr + b.to(tl.int64) * sB1_b
                        if B1_COL_MAJOR:
                            b1_bp = tl.make_block_ptr(
                                b1_base, (K, M), (sB1_k, 1), (k0, 0), (BM2, BM1), (1, 0)
                            )
                        else:
                            b1_bp = tl.make_block_ptr(
                                b1_base, (K, M), (1, sB1_m), (k0, 0), (BM2, BM1), (0, 1)
                            )
                        b1t = tl.load(
                            b1_bp, boundary_check=(0, 1), padding_option="zero"
                        )
                        acc2 = tl.dot(
                            b1t, g_tile, input_precision="ieee", out_dtype=tl.float32
                        )
                        o2_bp = tl.make_block_ptr(
                            g2_ptr + b.to(tl.int64) * K * N,
                            (K, N),
                            (N, 1),
                            (k0, 0),
                            (BM2, BK1),
                            (1, 0),
                        )
                        tl.store(o2_bp, (acc2 * alpha).to(dtype), boundary_check=(0, 1))
    else:
        # Multi-tile path for arbitrary large (M, N) exceeding a single L1 tile.
        if NEED_BIAS:
            btn = tl.cdiv(N, BN2)
            for t in range(pid, tl.cdiv(M, BM1) * btn, nprog):
                m0, n0 = (t // btn) * BM1, (t % btn) * BN2
                gb_in = tl.make_block_ptr(
                    g_ptr, (M, N), (sG_m, sG_n), (m0, n0), (BM1, BN2), (1, 0)
                )
                gv = tl.load(gb_in, boundary_check=(0, 1), padding_option="zero").to(
                    tl.float32
                )
                ob_bp = tl.make_block_ptr(
                    gb_ptr, (M, N), (N, 1), (m0, n0), (BM1, BN2), (1, 0)
                )
                tl.store(ob_bp, (gv * beta).to(dtype), boundary_check=(0, 1))

        if NEED_B1:
            tn1 = tl.cdiv(K, BN1)
            per1 = tl.cdiv(M, BM1) * tn1
            for t in range(pid, B * per1, nprog):
                b = t // per1
                rem = t - b * per1
                m0, k0 = (rem // tn1) * BM1, (rem % tn1) * BN1
                b2_base = b2_ptr + b.to(tl.int64) * sB2_b
                acc1 = tl.zeros((BM1, BN1), dtype=tl.float32)
                for n0 in range(0, N, BK1):
                    gt1 = tl.load(
                        tl.make_block_ptr(
                            g_ptr, (M, N), (sG_m, sG_n), (m0, n0), (BM1, BK1), (1, 0)
                        ),
                        boundary_check=(0, 1),
                        padding_option="zero",
                    )
                    if B2_COL_MAJOR:
                        b2_bp = tl.make_block_ptr(
                            b2_base, (N, K), (sB2_n, 1), (n0, k0), (BK1, BN1), (1, 0)
                        )
                    else:
                        b2_bp = tl.make_block_ptr(
                            b2_base, (N, K), (1, sB2_k), (n0, k0), (BK1, BN1), (0, 1)
                        )
                    b2t = tl.load(b2_bp, boundary_check=(0, 1), padding_option="zero")
                    acc1 = tl.dot(
                        gt1, b2t, acc1, input_precision="ieee", out_dtype=tl.float32
                    )
                o1_bp = tl.make_block_ptr(
                    g1_ptr + b.to(tl.int64) * M * K,
                    (M, K),
                    (K, 1),
                    (m0, k0),
                    (BM1, BN1),
                    (1, 0),
                )
                tl.store(o1_bp, (acc1 * alpha).to(dtype), boundary_check=(0, 1))

        if NEED_B2:
            tn2 = tl.cdiv(N, BN2)
            per2 = tl.cdiv(K, BM2) * tn2
            for t in range(pid, B * per2, nprog):
                b = t // per2
                rem = t - b * per2
                k0, n0 = (rem // tn2) * BM2, (rem % tn2) * BN2
                b1_base = b1_ptr + b.to(tl.int64) * sB1_b
                acc2 = tl.zeros((BM2, BN2), dtype=tl.float32)
                for m0 in range(0, M, BK2):
                    if B1_COL_MAJOR:
                        b1_bp = tl.make_block_ptr(
                            b1_base, (K, M), (sB1_k, 1), (k0, m0), (BM2, BK2), (1, 0)
                        )
                    else:
                        b1_bp = tl.make_block_ptr(
                            b1_base, (K, M), (1, sB1_m), (k0, m0), (BM2, BK2), (0, 1)
                        )
                    b1t = tl.load(b1_bp, boundary_check=(0, 1), padding_option="zero")
                    gt2 = tl.load(
                        tl.make_block_ptr(
                            g_ptr, (M, N), (sG_m, sG_n), (m0, n0), (BK2, BN2), (1, 0)
                        ),
                        boundary_check=(0, 1),
                        padding_option="zero",
                    )
                    acc2 = tl.dot(
                        b1t, gt2, acc2, input_precision="ieee", out_dtype=tl.float32
                    )
                o2_bp = tl.make_block_ptr(
                    g2_ptr + b.to(tl.int64) * K * N,
                    (K, N),
                    (N, 1),
                    (k0, n0),
                    (BM2, BN2),
                    (1, 0),
                )
                tl.store(o2_bp, (acc2 * alpha).to(dtype), boundary_check=(0, 1))


def _select_cube_tiles(M, N, K, esize, b1_col, b2_col):
    """Select continuous power-of-2 L1/L0C tiles purely from hardware capacities."""
    m_p2, n_p2, k_p2 = _next_pow2(M, 16), _next_pow2(N, 16), _next_pow2(K, 16)
    if m_p2 <= 128 and n_p2 <= 256 and m_p2 * n_p2 <= 16384:
        bm1, bk1 = m_p2, n_p2
        aligned_mn = not b1_col and not b2_col and M == bm1 and N == bk1
        bn1_cap = 256 if (bm1 <= 64 and esize <= 2 and aligned_mn and K >= 256) else 128
        bn1, bm2 = min(bn1_cap, k_p2), min(128, k_p2)
        use_tle_l1 = aligned_mn and K >= max(bn1, bm2)
        return (bm1, bn1, bk1, bm2, bk1, bm1, True, use_tle_l1)

    bm1, bn2 = min(128, m_p2), min(128, n_p2)
    bn1, bm2 = min(128, k_p2), min(128, k_p2)
    bk_cap = 128 if esize <= 2 else 64
    return (bm1, bn1, min(bk_cap, n_p2), bm2, bn2, min(bk_cap, m_p2), False, False)


@lru_cache(maxsize=128)
def _backward_launcher(
    device, dtype, B, M, N, K, sg, sx, sy, b1_col, b2_col, aligned, needs
):
    """Cache the launch plan, never tensors, scaling factors or the active stream."""
    num_aic, num_aiv = _device_cores(device)
    esize = dtype.itemsize
    _, run_b1, run_b2 = needs
    if M == 1:
        kernel = _addbmm_backward_m1_kernel
        bn = min(128, _next_pow2(N))
        bk = min(64, (2048 if b2_col else 4096) // bn)
        full_row = (
            aligned
            and N == bn
            and K >= bk
            and sg[1] == 1
            and sy[1:] == (N, 1)
            and sy[0] * esize % 32 == 0
        )
        args = (
            B,
            N,
            K,
            sg[1],
            sx[0],
            sx[2],
            *sy,
            bk,
            bn,
            *needs,
            full_row,
            N <= bn,
            b2_col,
        )
        blocks = num_aiv if run_b1 or run_b2 else 1
        options = {}
    else:
        kernel = _addbmm_backward_cube_tle_kernel
        bm1, bn1, bk1, bm2, bn2, bk2, resident, tle_l1 = _select_cube_tiles(
            M, N, K, esize, b1_col, b2_col
        )
        # Unmasked TLE copies require complete tiles and 32-byte DMA strides.
        use_tle = (
            tle_l1
            and aligned
            and (run_b1 or run_b2)
            and K % bn1 == 0
            and K % bm2 == 0
            and all(s * esize % 32 == 0 for s in (sg[0], *sx[:2], *sy[:2]))
        )
        args = (
            B,
            M,
            N,
            K,
            *sg,
            *sx,
            *sy,
            bm1,
            bn1,
            bk1,
            bm2,
            bn2,
            bk2,
            *needs,
            resident,
            use_tle,
            b1_col,
            b2_col,
        )
        blocks = num_aic
        options = dict(multibuffer=True, unit_flag=False)

    grid = (blocks, 1, 1)
    if not aligned:
        # Offset views may be less aligned than Triton's warmup pointers.
        return lambda *inputs: kernel[grid](*inputs, *args, **options)

    from triton.runtime import driver

    stream = get_raw_stream_no_wait() or driver.active.get_current_stream
    compiled = kernel.warmup(*([dtype] * 6), 1.0, 1.0, *args, grid=grid, **options)
    run = compiled[grid]

    # FlagTree exposes a low-overhead launcher. Keep the standard
    # runner for instrumentation, debugging and other Triton backends.
    launcher = compiled.run
    direct = getattr(launcher, "launch", None)
    hooks = getattr(getattr(triton, "knobs", None), "runtime", None)
    if (
        direct is not None
        and hooks is not None
        and not getattr(launcher, "compile_only", False)
        and not getattr(launcher, "enable_msprof_register_tensor", False)
        and not getattr(compiled.metadata, "debug_enabled", False)
        and not getattr(compiled.metadata, "debug", False)
    ):
        function, packed = compiled.function, compiled.packed_metadata

        def launch_direct(*inputs):
            # Keep tensors intact. Ascend profiling can start after warmup
            # and needs size/stride metadata even without Python hooks.
            enter, leave = hooks.launch_enter_hook, hooks.launch_exit_hook
            if getattr(enter, "calls", enter) or getattr(leave, "calls", leave):
                run(*inputs, *args, stream=stream(device))
                return
            direct(
                blocks,
                1,
                1,
                stream(device),
                function,
                packed,
                None,
                None,
                None,
                *inputs,
                *args,
            )

        return launch_direct

    def launch(*inputs):
        run(*inputs, *args, stream=stream(device))

    return launch


def _matrix_layout(x, allow_transpose=True):
    """Keep usable row/column strides and materialize expanded or stepped views."""
    if min(x.stride()) > 0:
        if x.stride(-1) == 1:
            return x, False
        if allow_transpose and x.stride(-2) == 1 and x.size(-2) > 1:
            return x, True

    # contiguous() alone can preserve a zero stride on singleton dimensions.
    rows, cols = x.shape[-2:]
    strides = (cols, 1) if x.ndim == 2 else (rows * cols, cols, 1)
    return x.contiguous().as_strided(x.shape, strides), False


def addbmm_backward(
    grad_output,
    batch1,
    batch2,
    beta=1.0,
    alpha=1.0,
    needs_input_grad=(True, True, True),
):
    logger.debug("GEMS_ASCEND ADDBMM_BACKWARD")
    if grad_output.dtype != batch1.dtype or grad_output.dtype != batch2.dtype:
        raise ValueError("addbmm_backward inputs must have the same dtype")
    return _addbmm_backward_impl(
        grad_output, batch1, batch2, beta, alpha, needs_input_grad
    )


def _addbmm_backward_impl(grad_output, batch1, batch2, beta, alpha, needs_input_grad):
    if grad_output.device != batch1.device or grad_output.device != batch2.device:
        raise ValueError("addbmm_backward inputs must be on one device")
    if batch1.ndim != 3 or batch2.ndim != 3 or grad_output.ndim != 2:
        raise ValueError("addbmm_backward input shapes are incompatible")

    B, M, K = batch1.shape
    B2, K2, N = batch2.shape
    if B != B2 or K != K2 or grad_output.shape != (M, N):
        raise ValueError("addbmm_backward input shapes are incompatible")

    need_bias, need_batch1, need_batch2 = needs_input_grad
    if not any(needs_input_grad):
        return None, None, None

    dtype, device = grad_output.dtype, grad_output.device
    if M == 0 or N == 0:
        # An empty contraction can still have a nonempty gradient for one operand.
        return tuple(
            torch.zeros(x.shape, dtype=dtype, device=device) if need else None
            for x, need in zip((grad_output, batch1, batch2), needs_input_grad)
        )
    # Only the opposite operand is read for each matrix gradient. In
    # particular, neither expanded input should be copied for bias alone.
    run_b1 = need_batch1 and B > 0 and K > 0
    run_b2 = need_batch2 and B > 0 and K > 0
    if batch1.dtype != dtype and (run_b2 or dtype == torch.float64):
        batch1 = to_copy(batch1, dtype=dtype)
    if batch2.dtype != dtype and (run_b1 or dtype == torch.float64):
        batch2 = to_copy(batch2, dtype=dtype)
    if dtype == torch.float64:
        # Ascend Cube does not implement fp64 dot.
        return _generic_addbmm_backward(
            grad_output, batch1, batch2, beta, alpha, needs_input_grad
        )

    grad_bias = torch.empty((M, N), dtype=dtype, device=device) if need_bias else None
    grad_batch1 = (
        torch.empty(batch1.shape, dtype=dtype, device=device) if need_batch1 else None
    )
    grad_batch2 = (
        torch.empty(batch2.shape, dtype=dtype, device=device) if need_batch2 else None
    )
    run_bias = need_bias
    if not (run_bias or run_b1 or run_b2):
        return grad_bias, grad_batch1, grad_batch2

    grad_output, _ = _matrix_layout(grad_output, allow_transpose=False)
    b1_col = b2_col = False
    if run_b2:
        batch1, b1_col = _matrix_layout(batch1)
    if run_b1:
        batch2, b2_col = _matrix_layout(batch2)

    alpha_f, beta_f = float(alpha), float(beta)
    dev_idx = (
        device.index if device.index is not None else torch_device_fn.current_device()
    )
    aligned = (grad_output.data_ptr() | batch1.data_ptr() | batch2.data_ptr()) % 32 == 0
    with torch_device_fn.device(device):
        launch = _backward_launcher(
            dev_idx,
            dtype,
            B,
            M,
            N,
            K,
            grad_output.stride(),
            batch1.stride(),
            batch2.stride(),
            b1_col,
            b2_col,
            aligned,
            (run_bias, run_b1, run_b2),
        )
        launch(
            grad_output,
            batch1 if run_b2 else grad_output,
            batch2 if run_b1 else grad_output,
            grad_bias if run_bias else grad_output,
            grad_batch1 if run_b1 else grad_output,
            grad_batch2 if run_b2 else grad_output,
            alpha_f,
            beta_f,
        )

    return grad_bias, grad_batch1, grad_batch2
