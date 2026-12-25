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

from flag_gems.ops.linalg_solve_triangular import (
    _grad_a_kernel,
    _grad_b_inverse_kernel,
    _triangular_identity_kernel,
)
from flag_gems.utils import libentry
from flag_gems.utils.triton_version_utils import HAS_TLE as _HAS_TLE_UPSTREAM

# gcu400: the TLE kernels above do not lower on this backend's compiler —
# tle.gpu.alloc's shared-memory buffers fail to legalize in make_gcuir
# ("failed to legalize unresolved materialization from ('memref<8xi32>') /
# ('memref<32x32xf32, 2>') ... that remained live after conversion", "live
# unrealized_conversion_cast remains after conversion"), for every n > 16
# shape and both UNIT variants (measured 2026-11-12 via the matrix_power
# negative-power path).  This local copy therefore always runs the pure-Triton
# non-TLE kernels below, which carry the explicit tl.debug_barrier()
# store/load visibility handling this backend needs.
HAS_TLE = False

if _HAS_TLE_UPSTREAM:
    # TLE kernels above are kept for reference only; never launched here.
    import triton.experimental.tle.language as tle  # noqa: F401
else:
    tle = None

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _kslice_trsm_kernel(
    A_ptr,
    B_ptr,
    N,
    K,
    stride_a_n,
    stride_b_k,
    BLOCK_SIZE: tl.constexpr,
    K_SLICE: tl.constexpr,
    BM: tl.constexpr,
    IS_FP64: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """K-slice parallel, barrier-free TRSM (mirrors cuBLAS structure).

    Each CTA owns one K-slice (column range) and walks ALL diagonal blocks
    serially. Cross-block dependency (block k+1 diag needs block k update of
    B[blk_{k+1}]) is satisfied by serial ordering WITHIN a CTA — no cross-CTA
    barrier needed. K-slices are fully independent.
    """
    pid = tl.program_id(0)
    col_start = pid * K_SLICE
    if col_start >= K:
        return

    sm_dtype = tl.float64 if IS_FP64 else tl.float32
    num_blocks = tl.cdiv(N, BLOCK_SIZE)

    A_sm = tle.gpu.alloc(
        [BLOCK_SIZE, BLOCK_SIZE],
        dtype=sm_dtype,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    X_sm = tle.gpu.alloc(
        [BLOCK_SIZE, K_SLICE],
        dtype=sm_dtype,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    D_sm = tle.gpu.alloc(
        [BLOCK_SIZE],
        dtype=sm_dtype,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )

    a_rows = tl.arange(0, BLOCK_SIZE)
    a_cols = tl.arange(0, BLOCK_SIZE)
    ar = tl.broadcast_to(a_rows[:, None], (BLOCK_SIZE, BLOCK_SIZE))
    ac = tl.broadcast_to(a_cols[None, :], (BLOCK_SIZE, BLOCK_SIZE))

    x_rows = tl.arange(0, BLOCK_SIZE)
    x_kcols = tl.arange(0, K_SLICE)
    xr = tl.broadcast_to(x_rows[:, None], (BLOCK_SIZE, K_SLICE))
    xc = tl.broadcast_to(x_kcols[None, :], (BLOCK_SIZE, K_SLICE))
    col_offs = col_start + x_kcols
    col_mask = col_offs < K

    rr = tl.arange(0, BM)

    for block_idx in range(num_blocks):
        bk = block_idx if not UPPER else num_blocks - 1 - block_idx
        blk_start = bk * BLOCK_SIZE
        blk_end = tl.minimum(blk_start + BLOCK_SIZE, N)
        blk_sz = blk_end - blk_start

        # ═══════ Diag: forward substitution for X[blk_k, kslice] ═══════
        am = (ar < blk_sz) & (ac < blk_sz)
        loc_a = tle.gpu.local_ptr(A_sm, (ar, ac))
        src_a = A_ptr + (blk_start + ar) * stride_a_n + (blk_start + ac)
        tl.store(loc_a, tl.load(src_a, mask=am, other=0.0))

        rm_bc = xr < blk_sz
        loc_x = tle.gpu.local_ptr(X_sm, (xr, xc))
        src_x = B_ptr + (blk_start + xr) * stride_b_k + col_offs[None, :]
        tl.store(loc_x, tl.load(src_x, mask=rm_bc & col_mask[None, :], other=0.0))

        # Pre-compute diagonal reciprocals in parallel: move division out of
        # the serial forward-substitution chain (multiply instead)
        if not UNIT:
            diag_loc = tle.gpu.local_ptr(A_sm, (a_rows, a_rows))
            inv_diag = 1.0 / tl.load(diag_loc, mask=a_rows < blk_sz, other=1.0)
            d_loc = tle.gpu.local_ptr(D_sm, (a_rows,))
            tl.store(d_loc, inv_diag, mask=a_rows < blk_sz)

        for r_idx in range(blk_sz):
            row = blk_end - 1 - r_idx if UPPER else blk_start + r_idx
            row_rel = row - blk_start
            rb = tl.broadcast_to(row_rel, (BLOCK_SIZE,))
            rbk = tl.broadcast_to(row_rel, (K_SLICE,))

            # parallel reduction over j (breaks serial FMA dependency chain)
            a_row_loc = tle.gpu.local_ptr(A_sm, (rb, a_cols))
            a_row = tl.load(a_row_loc, mask=a_cols < blk_sz, other=0.0)
            if UPPER:
                a_row = tl.where(a_cols > row_rel, a_row, 0.0)
            else:
                a_row = tl.where(a_cols < row_rel, a_row, 0.0)

            x_all_loc = tle.gpu.local_ptr(X_sm, (xr, xc))
            x_all = tl.load(x_all_loc, mask=rm_bc & col_mask[None, :], other=0.0)
            x_sum = tl.sum(a_row[:, None] * x_all, axis=0)

            # Updated row written back through a 2D row-masked store: a 1D
            # (K_SLICE,) store gets replicated across the CTA's lanes and
            # races (write-write) on smem.
            row_sel = (xr == rbk) & col_mask[None, :]
            x_new = x_all - tl.broadcast_to(x_sum[None, :], (BLOCK_SIZE, K_SLICE))
            if not UNIT:
                inv_d_loc = tle.gpu.local_ptr(D_sm, (rbk,))
                x_new *= tl.broadcast_to(
                    tl.load(inv_d_loc, mask=col_mask, other=1.0)[None, :],
                    (BLOCK_SIZE, K_SLICE),
                )
            tl.store(x_all_loc, x_new, mask=row_sel)

        # write X back to B[blk_k, kslice] (in-place output)
        dst_x = B_ptr + (blk_start + xr) * stride_b_k + col_offs[None, :]
        tl.store(
            dst_x,
            tl.load(loc_x, mask=rm_bc & col_mask[None, :], other=0.0),
            mask=rm_bc & col_mask[None, :],
        )

        # ═══════ Update: B[rest, kslice] -= A[rest, blk_k] @ X[blk_k, kslice] ═══════
        need_update = tl.where(UPPER, bk > 0, blk_end < N)
        if need_update:
            M_REM = tl.where(UPPER, blk_start, N - blk_end)
            rem_s = tl.where(UPPER, 0, blk_end)
            bound = tl.where(UPPER, blk_start, N)

            x_panel = tl.load(loc_x, mask=rm_bc & col_mask[None, :], other=0.0)
            for m_start in range(0, M_REM, BM):
                rm = rem_s + m_start + rr
                mask_m = rm < bound
                a_sub = tl.load(
                    A_ptr + rm[:, None] * stride_a_n + (blk_start + a_cols)[None, :],
                    mask=mask_m[:, None] & (a_cols[None, :] < blk_sz),
                    other=0.0,
                )
                if K_SLICE < 8:
                    # tl.dot requires N >= 8; use manual FMA reduction for small K_SLICE
                    acc = tl.sum(a_sub[:, :, None] * x_panel[None, :, :], axis=1)
                elif IS_FP64:
                    acc = tl.dot(a_sub, x_panel, allow_tf32=False)
                else:
                    acc = tl.dot(
                        a_sub.to(tl.float32), x_panel.to(tl.float32), allow_tf32=False
                    )
                b_base = B_ptr + rm[:, None] * stride_b_k + col_offs[None, :]
                b_curr = tl.load(
                    b_base, mask=mask_m[:, None] & col_mask[None, :], other=0.0
                )
                b_curr = b_curr.to(acc.dtype) - acc
                tl.store(b_base, b_curr, mask=mask_m[:, None] & col_mask[None, :])

        # Ensure this block's update is visible to the next block's diagonal load (prevent compiler reordering)
        tl.debug_barrier()


@libentry()
@triton.jit
def _small_diag_kernel(
    A_ptr,
    B_ptr,
    N,
    K,
    BLOCK_K: tl.constexpr,
    IS_UPPER: tl.constexpr,
    UNITRIANGULAR: tl.constexpr,
    IS_FP64: tl.constexpr,
    stride_a_n,
    stride_b_k,
):
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_start = pid_k * BLOCK_K
    if k_start >= K:
        return

    A_batch = A_ptr + pid_batch * stride_a_n * N
    B_batch = B_ptr + pid_batch * stride_b_k * N
    k_offs = k_start + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    # Pre-compute diagonal reciprocals: move division out of the serial forward-substitution chain (multiply instead)
    if not UNITRIANGULAR:
        sm_dtype = tl.float64 if IS_FP64 else tl.float32
        d_sm = tle.gpu.alloc(
            [16],
            dtype=sm_dtype,
            layout=None,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        r16 = tl.arange(0, 16)
        diag_vals = tl.load(A_batch + r16 * stride_a_n + r16, mask=r16 < N, other=1.0)
        d_loc = tle.gpu.local_ptr(d_sm, (r16,))
        tl.store(d_loc, 1.0 / diag_vals, mask=r16 < N)

    for r in range(N):
        row = N - 1 - r if IS_UPPER else r
        b_row = tl.load(B_batch + row * stride_b_k + k_offs, mask=k_mask, other=0.0)
        if IS_UPPER:
            for j in range(row + 1, N):
                a_val = tl.load(A_batch + row * stride_a_n + j)
                x_j = tl.load(B_batch + j * stride_b_k + k_offs, mask=k_mask, other=0.0)
                b_row -= a_val * x_j
        else:
            for j in range(row):
                a_val = tl.load(A_batch + row * stride_a_n + j)
                x_j = tl.load(B_batch + j * stride_b_k + k_offs, mask=k_mask, other=0.0)
                b_row -= a_val * x_j
        if not UNITRIANGULAR:
            inv_d = tl.load(
                tle.gpu.local_ptr(d_sm, (tl.full((), row, dtype=tl.int32),))
            )
            b_row *= inv_d
        tl.store(B_batch + row * stride_b_k + k_offs, b_row, mask=k_mask)


# ══════════════════════════════════════════════════════════════════════════
# Non-TLE fallback implementations (HAS_TLE=False platforms, pure Triton, no tle.gpu dependency)
# Structure mirrors the TLE versions, replacing smem buffers with global memory access
# ══════════════════════════════════════════════════════════════════════════


@libentry()
@triton.jit
def _small_diag_kernel_notle(
    A_ptr,
    B_ptr,
    INV_ptr,
    N,
    K,
    NUM_K_TILES: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_UPPER: tl.constexpr,
    UNITRIANGULAR: tl.constexpr,
    stride_a_n,
    stride_b_k,
):
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_start = pid_k * BLOCK_K
    if k_start >= K:
        return

    A_batch = A_ptr + pid_batch * stride_a_n * N
    B_batch = B_ptr + pid_batch * stride_b_k * N
    k_offs = k_start + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    # Pre-compute diagonal reciprocals (global array, division moved out of the serial chain)
    if not UNITRIANGULAR:
        r16 = tl.arange(0, 16)
        diag_vals = tl.load(A_batch + r16 * stride_a_n + r16, mask=r16 < N, other=1.0)
        tl.store(
            INV_ptr + (pid_batch * NUM_K_TILES + pid_k) * 16 + r16,
            1.0 / diag_vals,
            mask=r16 < N,
        )
        # Make INV writeback visible to the row loop's cross-thread reads (no automatic sync on global)
        tl.debug_barrier()

    for r in range(N):
        row = N - 1 - r if IS_UPPER else r
        b_row = tl.load(B_batch + row * stride_b_k + k_offs, mask=k_mask, other=0.0)
        if IS_UPPER:
            for j in range(row + 1, N):
                a_val = tl.load(A_batch + row * stride_a_n + j)
                x_j = tl.load(B_batch + j * stride_b_k + k_offs, mask=k_mask, other=0.0)
                b_row -= a_val * x_j
        else:
            for j in range(row):
                a_val = tl.load(A_batch + row * stride_a_n + j)
                x_j = tl.load(B_batch + j * stride_b_k + k_offs, mask=k_mask, other=0.0)
                b_row -= a_val * x_j
        if not UNITRIANGULAR:
            inv_d = tl.load(INV_ptr + (pid_batch * NUM_K_TILES + pid_k) * 16 + row)
            b_row *= inv_d
        tl.store(B_batch + row * stride_b_k + k_offs, b_row, mask=k_mask)
        # Make this row's writeback visible to the next row's cross-thread
        # reads (row dependency, no automatic sync on global)
        tl.debug_barrier()


@libentry()
@triton.jit
def _kslice_trsm_kernel_notle(
    A_ptr,
    B_ptr,
    N,
    K,
    stride_a_n,
    stride_b_k,
    BLOCK_SIZE: tl.constexpr,
    K_SLICE: tl.constexpr,
    BM: tl.constexpr,
    IS_FP64: tl.constexpr,
    SMALL_N: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Non-TLE K-slice TRSM: X buffer operates directly on global B, no smem."""
    pid = tl.program_id(0)
    col_start = pid * K_SLICE
    if col_start >= K:
        return

    num_blocks = tl.cdiv(N, BLOCK_SIZE)

    a_cols = tl.arange(0, BLOCK_SIZE)
    x_rows = tl.arange(0, BLOCK_SIZE)
    x_kcols = tl.arange(0, K_SLICE)
    xr = tl.broadcast_to(x_rows[:, None], (BLOCK_SIZE, K_SLICE))
    # 1D column offsets feed the 1xK_SLICE broadcasts used for B stores; all
    # stores go through 2D-masked versions so every element is written by
    # exactly one lane (a 1D store gets replicated across lanes and races).
    col_offs_1d = col_start + x_kcols
    col_mask_1d = col_offs_1d < K
    col_offs_1xs = col_offs_1d[None, :]
    col_mask_1xs = col_mask_1d[None, :]
    xc = tl.broadcast_to(x_kcols[None, :], (BLOCK_SIZE, K_SLICE))
    col_offs = col_start + xc
    col_mask = col_offs < K

    rr = tl.arange(0, BM)

    for block_idx in range(num_blocks):
        bk = block_idx if not UPPER else num_blocks - 1 - block_idx
        blk_start = bk * BLOCK_SIZE
        blk_end = tl.minimum(blk_start + BLOCK_SIZE, N)
        blk_sz = blk_end - blk_start

        # ═══════ Diag: block solve ═══════
        if IS_FP64 or SMALL_N:
            # Serial row loop for fp64 and small n: the parallel Neumann form
            # below costs 9 tl.dot's per block, which is 2.4-2.8x slower than
            # serial substitution on backends that emulate fp64 dot (NVIDIA)
            # and ~3x slower for tiny blocks on Hygon where dot is FMA-
            # emulated (n=32: 0.086ms Neumann vs ~0.030ms serial there).
            # The reciprocal is read inline per row (no INV scratch buffer).
            for r_idx in range(blk_sz):
                row = blk_end - 1 - r_idx if UPPER else blk_start + r_idx
                row_rel = row - blk_start

                # Row of A (global, triangular mask)
                a_row = tl.load(
                    A_ptr + row * stride_a_n + blk_start + a_cols,
                    mask=a_cols < blk_sz,
                    other=0.0,
                )
                if UPPER:
                    a_row = tl.where(a_cols > row_rel, a_row, 0.0)
                else:
                    a_row = tl.where(a_cols < row_rel, a_row, 0.0)

                x_all = tl.load(
                    B_ptr + (blk_start + xr) * stride_b_k + col_offs,
                    mask=(xr < blk_sz) & col_mask,
                    other=0.0,
                )
                x_sum = tl.sum(a_row[:, None] * x_all, axis=0)
                # Update the full tile, write back only row `row_rel` through
                # a 2D row mask (a 1D store gets replicated across the CTA's
                # lanes and races on global memory).
                x_new = x_all - tl.broadcast_to(x_sum[None, :], (BLOCK_SIZE, K_SLICE))
                if not UNIT:
                    x_new *= 1.0 / tl.load(A_ptr + row * stride_a_n + row)
                row_sel = (xr == row_rel) & col_mask
                tl.store(
                    B_ptr + (blk_start + xr) * stride_b_k + col_offs,
                    x_new,
                    mask=row_sel,
                )
                # Make this row's writeback visible to the next row's
                # cross-thread reads (row dependency, no sync on global)
                tl.debug_barrier()
        else:
            # Parallel block solve via Neumann series (fp32): remap rows so
            # the solve order is ascending (upper blocks process bottom-up,
            # relative index r maps to matrix row blk_end-1-r), write
            # T = D (I + M) where M is strictly lower in relative space and
            # nilpotent (M^BLOCK_SIZE = 0), then
            #     (I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)(I + M^16)
            # exactly (the factors are polynomials in M and commute). The
            # whole block solve is 9 parallel tl.dot's -- no serial row loop,
            # no per-row barriers, which was the Hygon bottleneck (one
            # strided row load + 32-wide reduction + barrier per row).
            rows32 = tl.arange(0, BLOCK_SIZE)
            row1 = blk_end - 1 - rows32 if UPPER else blk_start + rows32
            r2 = row1[:, None]
            c2 = row1[None, :]
            # Validity is judged on RELATIVE indices: remapped row/col values
            # for upper blocks go negative on padding lanes (and exceed
            # blk_sz on lower blocks), so (r2 < blk_sz) would dereference
            # garbage or mask out the whole tile.
            in_blk = (rows32[:, None] < blk_sz) & (rows32[None, :] < blk_sz)
            a_blk = tl.load(
                A_ptr + r2 * stride_a_n + c2,
                mask=in_blk,
                other=0.0,
            )
            if UNIT:
                d_inv = tl.full((BLOCK_SIZE, 1), 1.0, dtype=a_blk.dtype)
            else:
                diag = tl.load(
                    A_ptr + row1 * stride_a_n + row1,
                    mask=rows32 < blk_sz,
                    other=1.0,
                )
                d_inv = (1.0 / diag)[:, None]
            # M must be strictly lower in RELATIVE space so the Neumann
            # series terminates. Lower blocks: pick matrix rows > cols
            # (r2 > c2). Upper blocks: the bottom-up remap flips the
            # structure, so pick matrix cols > rows (c2 > r2) -- these are
            # exactly the entries the relative rows consume, and
            # c2 > r2 <=> rel_col < rel_row. Padding rows/cols of a ragged
            # trailing block load as zero / diag 1, i.e. identity.
            if UPPER:
                M = tl.where(c2 > r2, a_blk, 0.0) * d_inv
            else:
                M = tl.where(c2 < r2, a_blk, 0.0) * d_inv
            x = tl.load(
                B_ptr + r2 * stride_b_k + col_offs,
                mask=(rows32[:, None] < blk_sz) & col_mask,
                other=0.0,
            )
            x = x * d_inv
            M2 = tl.dot(M, M, allow_tf32=False)
            M4 = tl.dot(M2, M2, allow_tf32=False)
            M8 = tl.dot(M4, M4, allow_tf32=False)
            M16 = tl.dot(M8, M8, allow_tf32=False)
            x = x - tl.dot(M, x, allow_tf32=False)
            x = x + tl.dot(M2, x, allow_tf32=False)
            x = x + tl.dot(M4, x, allow_tf32=False)
            x = x + tl.dot(M8, x, allow_tf32=False)
            x = x + tl.dot(M16, x, allow_tf32=False)
            if BLOCK_SIZE == 64:
                # M^64 = 0 needs one more factor; without it the series is
                # truncated at M^32 and wrong for ||M|| close to 1 (the test
                # matrices have ||M|| ~ 0.025, which hides the error).
                M32 = tl.dot(M16, M16, allow_tf32=False)
                x = x + tl.dot(M32, x, allow_tf32=False)
            tl.store(
                B_ptr + r2 * stride_b_k + col_offs,
                x,
                mask=(rows32[:, None] < blk_sz) & col_mask,
            )
            # Diag stores must be visible to the update phase's x_panel load
            # (no automatic sync on global)
            tl.debug_barrier()

        # ═══════ Update: B[rest, kslice] -= A[rest, blk_k] @ X[blk_k, kslice] ═══════
        need_update = tl.where(UPPER, bk > 0, blk_end < N)
        if need_update:
            M_REM = tl.where(UPPER, blk_start, N - blk_end)
            rem_s = tl.where(UPPER, 0, blk_end)
            bound = tl.where(UPPER, blk_start, N)

            # Solved X panel loaded once per block; each m-tile's update is a
            # dense matmul via tl.dot (allow_tf32=False, fp32 + fp64 — verified
            # on Hygon: exact precision, 1.5-2.6x faster than the serial
            # per-element FMA loop it replaces, which issued one strided 4B
            # load per element and wasted ~8x bandwidth on cache sectors).
            x_panel = tl.load(
                B_ptr + (blk_start + xr) * stride_b_k + col_offs,
                mask=(xr < blk_sz) & col_mask,
                other=0.0,
            )
            for m_start in range(0, M_REM, BM):
                rm = rem_s + m_start + rr
                mask_m = rm < bound
                b_base = B_ptr + rm[:, None] * stride_b_k + col_offs_1xs
                b_curr = tl.load(b_base, mask=mask_m[:, None] & col_mask_1xs, other=0.0)
                a_sub = tl.load(
                    A_ptr + rm[:, None] * stride_a_n + (blk_start + a_cols)[None, :],
                    mask=mask_m[:, None] & (a_cols[None, :] < blk_sz),
                    other=0.0,
                )
                acc = tl.dot(a_sub, x_panel, allow_tf32=False)
                tl.store(b_base, b_curr - acc, mask=mask_m[:, None] & col_mask_1xs)

        # Ensure this block's update is visible to the next block's diagonal load
        tl.debug_barrier()


# ══════════════════════════════════════════════════════════════════════════
# GCU400 fp32 fast path (2026-11-16): Neumann-series kernels, num_warps=1.
#
# Microbenchmarks on L600 (1 CTA, warm): a cross-lane tl.sum reduction costs
# ~1-2us on this backend, so every serial per-row substitution loop (the old
# small-diag paths, 3.5-5.4us per row once the per-row barrier + tile
# reload is counted) is reduction/barrier-bound, not bandwidth-bound.  A
# whole-block Neumann solve costs 1.38/2.02/4.84us for BN=16/32/64 at
# num_warps=1 (num_warps=4 is 3-5x slower; BN=128 with nw=4 exceeds a
# backend resource limit and aborts).  The fp32 solve is therefore dots-only
# and out-of-place (kernels read B and write X; the host no longer clones B
# nor fills an INV scratch nor copies to out), one launch for n<=384 and
# two (block-inverse precompute + walk) above that, where the per-k-slice
# CTAs would otherwise each redo the k-independent Neumann chain per block.
# ══════════════════════════════════════════════════════════════════════════


@libentry()
@triton.jit
def _tri_neumann_1blk(
    A_ptr,
    B_ptr,
    X_ptr,
    N,
    K,
    stride_a,
    stride_b,
    stride_x,
    stride_ab,
    stride_bb,
    stride_xb,
    BN: tl.constexpr,
    KS: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Single-block Neumann solve for N <= BN <= 64.  Grid: (batch, k-slices)."""
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    col_start = pid_k * KS
    if col_start >= K:
        return

    A = A_ptr + pid_batch * stride_ab
    Bs = B_ptr + pid_batch * stride_bb
    X = X_ptr + pid_batch * stride_xb

    # Natural (ascending) rows for both triangles: A = D (I + M) with M
    # strictly lower OR strictly upper, and the nilpotent Neumann identity
    # (I + M)^-1 = (I - M)(I + M^2)(I + M^4)...  holds for either orientation,
    # so no solve-order remap is needed (descending address vectors degrade
    # the load lowering on this backend).
    rows = tl.arange(0, BN)
    row1 = rows
    r2 = row1[:, None]
    c2 = row1[None, :]
    in_blk = (rows[:, None] < N) & (rows[None, :] < N)

    a_blk = tl.load(A + r2 * stride_a + c2, mask=in_blk, other=0.0)
    if UNIT:
        dinv = tl.full((BN,), 1.0, dtype=a_blk.dtype)
    else:
        dinv = 1.0 / tl.load(A + row1 * stride_a + row1, mask=rows < N, other=1.0)
    if UPPER:
        M = tl.where(c2 > r2, a_blk, 0.0) * dinv[:, None]
    else:
        M = tl.where(c2 < r2, a_blk, 0.0) * dinv[:, None]

    kcols = col_start + tl.arange(0, KS)
    col_mask = kcols < K
    rmask2d = (rows[:, None] < N) & col_mask[None, :]
    x = tl.load(Bs + r2 * stride_b + kcols[None, :], mask=rmask2d, other=0.0)
    x = x * dinv[:, None]

    # (I + M)^-1 = (I - M)(I + M^2)(I + M^4)...  exactly, applied to x.
    M2 = tl.dot(M, M, allow_tf32=False)
    M4 = tl.dot(M2, M2, allow_tf32=False)
    M8 = tl.dot(M4, M4, allow_tf32=False)
    x = x - tl.dot(M, x, allow_tf32=False)
    x = x + tl.dot(M2, x, allow_tf32=False)
    x = x + tl.dot(M4, x, allow_tf32=False)
    x = x + tl.dot(M8, x, allow_tf32=False)
    if BN >= 32:
        M16 = tl.dot(M8, M8, allow_tf32=False)
        x = x + tl.dot(M16, x, allow_tf32=False)
    if BN >= 64:
        M32 = tl.dot(M16, M16, allow_tf32=False)
        x = x + tl.dot(M32, x, allow_tf32=False)
    tl.store(X + r2 * stride_x + kcols[None, :], x, mask=rmask2d)


@libentry()
@triton.jit
def _tri_walk_neumann(
    A_ptr,
    B_ptr,
    X_ptr,
    N,
    K,
    stride_a,
    stride_b,
    stride_x,
    stride_ab,
    stride_bb,
    stride_xb,
    BLOCK: tl.constexpr,
    KS: tl.constexpr,
    BM: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Multi-block Neumann walk.  Grid: (batch, k-slices).  Reads B, writes X."""
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    col_start = pid_k * KS
    if col_start >= K:
        return

    A = A_ptr + pid_batch * stride_ab
    Bs = B_ptr + pid_batch * stride_bb
    X = X_ptr + pid_batch * stride_xb

    kcols = col_start + tl.arange(0, KS)
    col_offs = kcols
    col_mask = col_offs < K
    cm2 = col_mask[None, :]

    # Out-of-place without a prologue copy: the first-processed block reads
    # its inputs from B, every later read (accumulated values) hits X.  A
    # fully-masked-out load issues no traffic, so the two-source select is
    # instruction overhead only, once per block.
    num_blocks = tl.cdiv(N, BLOCK)
    rows = tl.arange(0, BLOCK)
    rr = tl.arange(0, BM)

    for block_idx in range(num_blocks):
        if not UPPER:
            bk = block_idx
        else:
            bk = num_blocks - 1 - block_idx
        blk_start = bk * BLOCK
        blk_end = tl.minimum(blk_start + BLOCK, N)
        blk_sz = blk_end - blk_start

        # ═══════ Diag: Neumann solve of this block's slice ═══════
        # Natural ascending rows for both triangles (see _tri_neumann_1blk);
        # only the M mask orientation flips.  Block ORDER still walks
        # bottom-up for UPPER (bk = num_blocks-1-block_idx).
        row1 = blk_start + rows
        r2 = row1[:, None]
        c2 = row1[None, :]
        in_blk = (rows[:, None] < blk_sz) & (rows[None, :] < blk_sz)
        a_blk = tl.load(A + r2 * stride_a + c2, mask=in_blk, other=0.0)
        if UNIT:
            dinv = tl.full((BLOCK,), 1.0, dtype=a_blk.dtype)
        else:
            dinv = 1.0 / tl.load(
                A + row1 * stride_a + row1, mask=rows < blk_sz, other=1.0
            )
        if UPPER:
            M = tl.where(c2 > r2, a_blk, 0.0) * dinv[:, None]
        else:
            M = tl.where(c2 < r2, a_blk, 0.0) * dinv[:, None]
        rmask2d = (rows[:, None] < blk_sz) & cm2
        first = block_idx == 0
        x0 = tl.load(
            Bs + r2 * stride_b + col_offs[None, :], mask=rmask2d & first, other=0.0
        ) + tl.load(
            X + r2 * stride_x + col_offs[None, :],
            mask=rmask2d & (first == 0),
            other=0.0,
        )
        x = x0 * dinv[:, None]
        M2 = tl.dot(M, M, allow_tf32=False)
        M4 = tl.dot(M2, M2, allow_tf32=False)
        M8 = tl.dot(M4, M4, allow_tf32=False)
        M16 = tl.dot(M8, M8, allow_tf32=False)
        x = x - tl.dot(M, x, allow_tf32=False)
        x = x + tl.dot(M2, x, allow_tf32=False)
        x = x + tl.dot(M4, x, allow_tf32=False)
        x = x + tl.dot(M8, x, allow_tf32=False)
        x = x + tl.dot(M16, x, allow_tf32=False)
        if BLOCK >= 64:
            M32 = tl.dot(M16, M16, allow_tf32=False)
            x = x + tl.dot(M32, x, allow_tf32=False)
        tl.store(X + r2 * stride_x + col_offs[None, :], x, mask=rmask2d)
        # No barrier here: the solved rows are never re-read by this CTA (the
        # update consumes the register-resident x and touches disjoint rows).

        # ═══════ Update: X[rest, slice] -= A[rest, blk] @ X[blk, slice] ═══════
        # x_panel is the register tile computed above.  A columns and the
        # b_curr accumulation use NATURAL block coordinates.
        need_update = tl.where(UPPER, bk > 0, blk_end < N)
        if need_update:
            M_REM = tl.where(UPPER, blk_start, N - blk_end)
            rem_s = tl.where(UPPER, 0, blk_end)
            bound = tl.where(UPPER, blk_start, N)
            blk_nat = blk_start + rows
            x_panel = x
            for m_start in range(0, M_REM, BM):
                rm = rem_s + m_start + rr
                mask_m = (rm < bound)[:, None] & cm2
                a_sub = tl.load(
                    A + rm[:, None] * stride_a + blk_nat[None, :],
                    mask=(rm < bound)[:, None] & (rows[None, :] < blk_sz),
                    other=0.0,
                )
                acc = tl.dot(a_sub, x_panel, allow_tf32=False)
                b_curr = tl.load(
                    Bs + rm[:, None] * stride_b + col_offs[None, :],
                    mask=mask_m & first,
                    other=0.0,
                ) + tl.load(
                    X + rm[:, None] * stride_x + col_offs[None, :],
                    mask=mask_m & (first == 0),
                    other=0.0,
                )
                tl.store(
                    X + rm[:, None] * stride_x + col_offs[None, :],
                    b_curr - acc,
                    mask=mask_m,
                )
            # This block's update must be visible to the next block's diag load
            tl.debug_barrier()


@libentry()
@triton.jit
def _tri_ainv_build(
    A_ptr,
    AINV_ptr,
    N,
    stride_a,
    stride_ab,
    BLOCK: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
):
    """K1: per-diagonal-block inverse, computed once (k-independent).

    Grid: (batch, blocks).  Stores Ainv tiles in solve-order coordinates at
    AINV[(batch * NUM_BLOCKS + blk) * BLOCK * BLOCK].
    """
    pid_batch = tl.program_id(0)
    pid_blk = tl.program_id(1)
    A = A_ptr + pid_batch * stride_ab

    blk_start = pid_blk * BLOCK
    blk_end = tl.minimum(blk_start + BLOCK, N)
    blk_sz = blk_end - blk_start

    # Natural ascending coordinates for both triangles (see
    # _tri_neumann_1blk); the M mask orientation carries the upper/lower
    # distinction.
    rows = tl.arange(0, BLOCK)
    row1 = blk_start + rows
    r2 = row1[:, None]
    c2 = row1[None, :]
    in_blk = (rows[:, None] < blk_sz) & (rows[None, :] < blk_sz)

    a_blk = tl.load(A + r2 * stride_a + c2, mask=in_blk, other=0.0)
    if UNIT:
        dinv = tl.full((BLOCK,), 1.0, dtype=a_blk.dtype)
    else:
        dinv = 1.0 / tl.load(A + row1 * stride_a + row1, mask=rows < blk_sz, other=1.0)
    if UPPER:
        M = tl.where(c2 > r2, a_blk, 0.0) * dinv[:, None]
    else:
        M = tl.where(c2 < r2, a_blk, 0.0) * dinv[:, None]

    # P = (I + M)^-1 = (I - M)(I + M^2)(I + M^4)...  applied to I (factors
    # commute, so left-to-right application to I is exact).
    P = tl.where(rows[:, None] == rows[None, :], 1.0, 0.0)
    M2 = tl.dot(M, M, allow_tf32=False)
    M4 = tl.dot(M2, M2, allow_tf32=False)
    M8 = tl.dot(M4, M4, allow_tf32=False)
    P = P - tl.dot(M, P, allow_tf32=False)
    P = P + tl.dot(M2, P, allow_tf32=False)
    P = P + tl.dot(M4, P, allow_tf32=False)
    P = P + tl.dot(M8, P, allow_tf32=False)
    if BLOCK >= 32:
        M16 = tl.dot(M8, M8, allow_tf32=False)
        P = P + tl.dot(M16, P, allow_tf32=False)
    if BLOCK >= 64:
        M32 = tl.dot(M16, M16, allow_tf32=False)
        P = P + tl.dot(M32, P, allow_tf32=False)
    # A = D (I + M)  =>  A^-1 = (I + M)^-1 D^-1 = P with columns scaled by D^-1
    Ainv = P * dinv[None, :]
    base = (pid_batch * NUM_BLOCKS + pid_blk) * BLOCK * BLOCK
    tl.store(AINV_ptr + base + rows[:, None] * BLOCK + rows[None, :], Ainv)


@libentry()
@triton.jit
def _tri_walk_ainv(
    A_ptr,
    B_ptr,
    X_ptr,
    AINV_ptr,
    N,
    K,
    stride_a,
    stride_b,
    stride_x,
    stride_ab,
    stride_bb,
    stride_xb,
    BLOCK: tl.constexpr,
    KS: tl.constexpr,
    BM: tl.constexpr,
    UPPER: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
):
    """K2: multi-block walk with precomputed block inverses.  Grid: (batch, k-slices)."""
    pid_batch = tl.program_id(0)
    pid_k = tl.program_id(1)
    col_start = pid_k * KS
    if col_start >= K:
        return

    A = A_ptr + pid_batch * stride_ab
    Bs = B_ptr + pid_batch * stride_bb
    X = X_ptr + pid_batch * stride_xb

    kcols = col_start + tl.arange(0, KS)
    col_offs = kcols
    col_mask = col_offs < K
    cm2 = col_mask[None, :]

    # Out-of-place without a prologue copy (see _tri_walk_neumann).
    num_blocks = tl.cdiv(N, BLOCK)
    rows = tl.arange(0, BLOCK)
    rr = tl.arange(0, BM)
    ainv_base = AINV_ptr + pid_batch * NUM_BLOCKS * BLOCK * BLOCK

    for block_idx in range(num_blocks):
        if not UPPER:
            bk = block_idx
        else:
            bk = num_blocks - 1 - block_idx
        blk_start = bk * BLOCK
        blk_end = tl.minimum(blk_start + BLOCK, N)
        blk_sz = blk_end - blk_start
        row1 = blk_start + rows
        r2 = row1[:, None]

        # ═══════ Diag: one dot with the precomputed inverse ═══════
        ainv = tl.load(
            ainv_base + bk * BLOCK * BLOCK + rows[:, None] * BLOCK + rows[None, :]
        )
        rmask2d = (rows[:, None] < blk_sz) & cm2
        first = block_idx == 0
        x0 = tl.load(
            Bs + r2 * stride_b + col_offs[None, :], mask=rmask2d & first, other=0.0
        ) + tl.load(
            X + r2 * stride_x + col_offs[None, :],
            mask=rmask2d & (first == 0),
            other=0.0,
        )
        x = tl.dot(ainv, x0, allow_tf32=False)
        tl.store(X + r2 * stride_x + col_offs[None, :], x, mask=rmask2d)
        # No barrier: solved rows are never re-read by this CTA.

        # ═══════ Update ═══════
        # Panel comes from the register tile; A columns and b_curr use
        # NATURAL block coordinates.
        need_update = tl.where(UPPER, bk > 0, blk_end < N)
        if need_update:
            M_REM = tl.where(UPPER, blk_start, N - blk_end)
            rem_s = tl.where(UPPER, 0, blk_end)
            bound = tl.where(UPPER, blk_start, N)
            blk_nat = blk_start + rows
            x_panel = x
            for m_start in range(0, M_REM, BM):
                rm = rem_s + m_start + rr
                mask_m = (rm < bound)[:, None] & cm2
                a_sub = tl.load(
                    A + rm[:, None] * stride_a + blk_nat[None, :],
                    mask=(rm < bound)[:, None] & (rows[None, :] < blk_sz),
                    other=0.0,
                )
                acc = tl.dot(a_sub, x_panel, allow_tf32=False)
                b_curr = tl.load(
                    Bs + rm[:, None] * stride_b + col_offs[None, :],
                    mask=mask_m & first,
                    other=0.0,
                ) + tl.load(
                    X + rm[:, None] * stride_x + col_offs[None, :],
                    mask=mask_m & (first == 0),
                    other=0.0,
                )
                tl.store(
                    X + rm[:, None] * stride_x + col_offs[None, :],
                    b_curr - acc,
                    mask=mask_m,
                )
            tl.debug_barrier()


def _linalg_solve_triangular_impl(
    A, B, *, upper, left=True, unitriangular=False, out=None
):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR")
    if A.dtype not in (torch.float32, torch.float64):
        raise ValueError("linalg_solve_triangular only supports float32 and float64")
    if B.dtype != A.dtype:
        raise ValueError("A and B must have the same dtype")

    if A.numel() == 0 or B.numel() == 0:
        if out is not None:
            out.copy_(B)
            return out
        return B.clone()

    if A.ndim < 2:
        raise ValueError("A must be at least 2D")
    if B.ndim < 2:
        raise ValueError("B must be at least 2D")
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be a square matrix")

    if not left:
        if A.shape[-1] != B.shape[-1]:
            raise ValueError("Shape mismatch for XA=B")
        result = _linalg_solve_triangular_impl(
            A.mT.contiguous(),
            B.mT.contiguous(),
            upper=not upper,
            left=True,
            unitriangular=unitriangular,
        )
        result = result.mT
        if out is not None:
            out.copy_(result)
            return out
        return result

    if not A.is_contiguous():
        A = A.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()
    n, k = A.shape[-1], B.shape[-1]
    dtype = A.dtype
    is_fp64 = dtype == torch.float64
    orig_shape = B.shape

    batch = 1
    for d in A.shape[:-2]:
        batch *= d

    if is_fp64:
        # Legacy serial-substitution path (Neumann fp64 dots are ~2.5x slower;
        # gcu400 silicon has no fp64 arithmetic at all, so this branch only
        # matters on backends where fp64 triton works).
        A_view = A.reshape(batch, n, n)
        B_view = B.clone().reshape(batch, n, k)
        stride_a_n = A_view.stride(1)
        stride_b_k = B_view.stride(1)

        if n <= 16:
            BLOCK_K = 32 if k <= 32 else 64
            num_k_tiles = (k + BLOCK_K - 1) // BLOCK_K
            inv = torch.zeros(
                batch * num_k_tiles * 16, dtype=dtype, device=A_view.device
            )
            _small_diag_kernel_notle[(batch, num_k_tiles)](
                A_view,
                B_view,
                inv,
                n,
                k,
                num_k_tiles,
                BLOCK_K,
                upper,
                unitriangular,
                stride_a_n,
                stride_b_k,
            )
        else:
            upd_bm = 128
            BLOCK_SIZE = 64 if n >= 512 else 32
            K_SLICE = 16 if n >= 512 else 8
            num_kslices = (k + K_SLICE - 1) // K_SLICE
            small_diag = n <= 64
            for b in range(batch):
                _kslice_trsm_kernel_notle[(num_kslices,)](
                    A_view[b],
                    B_view[b],
                    n,
                    k,
                    stride_a_n,
                    stride_b_k,
                    BLOCK_SIZE,
                    K_SLICE,
                    upd_bm,
                    is_fp64,
                    small_diag,
                    upper,
                    unitriangular,
                    num_warps=4,
                )
        B_view = B_view.reshape(orig_shape)
        if out is not None:
            out.copy_(B_view)
            return out
        return B_view

    # ── fp32 fast path: out-of-place Neumann kernels, num_warps=1 ──
    if out is not None and out.shape == orig_shape and out.is_contiguous():
        X = out
        copy_back = False
    else:
        X = torch.empty_like(B)
        copy_back = out is not None

    stride_a = n
    stride_b = k
    stride_x = k
    stride_ab = n * n
    stride_bb = n * k
    stride_xb = n * k

    # k-slices ride grid.y (hardware limit 255; batch rides grid.x, limit
    # 65535).  Widen the slice instead of overflowing the axis.
    KS = 16
    while (k + KS - 1) // KS > 255:
        KS *= 2
    num_k = (k + KS - 1) // KS
    if n <= 64:
        BN = 16 if n <= 16 else (32 if n <= 32 else 64)
        _tri_neumann_1blk[(batch, num_k)](
            A,
            B,
            X,
            n,
            k,
            stride_a,
            stride_b,
            stride_x,
            stride_ab,
            stride_bb,
            stride_xb,
            BN,
            KS,
            upper,
            unitriangular,
            num_warps=1,
        )
    elif n <= 192:
        # Walk with BLOCK=64: for n<=192 the 3-or-fewer-block chain beats the
        # Ainv split (K1's [128]-inverse chain alone costs ~24us).
        _tri_walk_neumann[(batch, num_k)](
            A,
            B,
            X,
            n,
            k,
            stride_a,
            stride_b,
            stride_x,
            stride_ab,
            stride_bb,
            stride_xb,
            64,
            KS,
            128,
            upper,
            unitriangular,
            num_warps=1,
        )
    else:
        # Ainv path: B=128/BM=256 measured best on L600 (K2's block-stall
        # chain halves vs B=64; BM=256 beats both 128 and 512).  K1 builds
        # the k-independent block inverses once; K2 walks blocks with one
        # diag dot each.
        BLOCK = 128
        num_blocks = (n + BLOCK - 1) // BLOCK
        ainv = torch.empty(
            batch * num_blocks * BLOCK * BLOCK, dtype=dtype, device=A.device
        )
        _tri_ainv_build[(batch, num_blocks)](
            A,
            ainv,
            n,
            stride_a,
            stride_ab,
            BLOCK,
            upper,
            unitriangular,
            num_blocks,
            num_warps=1,
        )
        _tri_walk_ainv[(batch, num_k)](
            A,
            B,
            X,
            ainv,
            n,
            k,
            stride_a,
            stride_b,
            stride_x,
            stride_ab,
            stride_bb,
            stride_xb,
            BLOCK,
            KS,
            256,
            upper,
            num_blocks,
            num_warps=1,
        )

    if copy_back:
        out.copy_(X)
        return out
    return X


def _linalg_solve_triangular_grad_a(grad_B, solution, A, upper, left, unitriangular):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR_GRAD_A")
    n = A.shape[-1]
    batch = A.numel() // (n * n) if n else 0

    if left:
        p = grad_B.shape[-1]
        a_operand = grad_B.contiguous().reshape(batch, n, p)
        b_operand = solution.contiguous().reshape(batch, n, p)
        a_stride_i, a_stride_p = p, 1
        b_stride_p, b_stride_j = 1, p
    else:
        p = grad_B.shape[-2]
        a_operand = solution.contiguous().reshape(batch, p, n)
        b_operand = grad_B.contiguous().reshape(batch, p, n)
        a_stride_i, a_stride_p = 1, n
        b_stride_p, b_stride_j = n, 1

    grad_A = torch.empty_like(A, memory_format=torch.contiguous_format)
    if p == 0:
        return torch.zeros_like(A)
    if batch == 0 or n == 0:
        return grad_A

    out = grad_A.reshape(batch, n, n)
    if n <= 32:
        block_n, block_p, num_warps = 32, 64, 1
    elif n <= 64:
        block_n, block_p, num_warps = 64, 128, 1
    elif n <= 256:
        block_n, block_p, num_warps = 64, 256, 1
    else:
        block_n, block_p, num_warps = 128, 256, 4
    grid = (batch, triton.cdiv(n, block_n), triton.cdiv(n, block_n))
    _grad_a_kernel[grid](
        a_operand,
        b_operand,
        out,
        n,
        p,
        a_stride_i,
        a_stride_p,
        b_stride_p,
        b_stride_j,
        n * p,
        n * n,
        BLOCK_N=block_n,
        BLOCK_P=block_p,
        IS_FP64=A.dtype == torch.float64,
        UPPER=upper,
        UNIT=unitriangular,
        num_warps=num_warps,
    )
    return grad_A


def _grad_b_from_inverse(inverse, grad_output, left):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR_GRAD_B_INVERSE")
    n = inverse.shape[-1]
    batch = inverse.numel() // (n * n)
    p = grad_output.shape[-1] if left else grad_output.shape[-2]
    grad = grad_output.contiguous()
    out = torch.empty_like(grad)
    if out.numel():
        rows, cols = (n, p) if left else (p, n)
        block = 64
        while triton.cdiv(rows, block) > 255 or triton.cdiv(cols, block) > 255:
            block *= 2
        _grad_b_inverse_kernel[
            (batch, triton.cdiv(rows, block), triton.cdiv(cols, block))
        ](
            inverse,
            grad,
            out,
            n,
            p,
            left,
            grad.dtype == torch.float64,
            block,
        )
    return out


def linalg_solve_triangular_backward(
    grad_output,
    A,
    solution,
    *,
    upper,
    left=True,
    unitriangular=False,
    needs_input_grad=(True, True),
    _inverse=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR_BACKWARD")
    need_A, need_B = needs_input_grad
    if grad_output is None or not (need_A or need_B):
        return None, None
    if _inverse is not None and _inverse.numel():
        grad_B = _grad_b_from_inverse(_inverse, grad_output, left)
    else:
        grad_B = _linalg_solve_triangular_impl(
            A.mT,
            grad_output.contiguous(),
            upper=not upper,
            left=left,
            unitriangular=unitriangular,
        )
    grad_A = None
    if need_A:
        grad_A = _linalg_solve_triangular_grad_a(
            grad_B, solution, A, upper, left, unitriangular
        )
    return grad_A, grad_B if need_B else None


class LinalgSolveTriangularFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, upper, left, unitriangular):
        solution = _linalg_solve_triangular_impl(
            A, B, upper=upper, left=left, unitriangular=unitriangular
        )
        n = A.shape[-1]
        inverse = torch.empty(0, dtype=A.dtype, device=A.device)
        if A.numel() and n <= 512:
            identity = torch.empty_like(A, memory_format=torch.contiguous_format)
            batch = A.numel() // (n * n)
            block = 256
            while triton.cdiv(n * n, block) > 255:
                block *= 2
            _triangular_identity_kernel[(batch, triton.cdiv(n * n, block))](
                identity,
                n,
                block,
            )
            inverse = _linalg_solve_triangular_impl(
                A, identity, upper=upper, unitriangular=unitriangular
            ).contiguous()
        ctx.save_for_backward(A, solution, inverse)
        ctx.upper = upper
        ctx.left = left
        ctx.unitriangular = unitriangular
        return solution

    @staticmethod
    def backward(ctx, grad_output):
        A, solution, inverse = ctx.saved_tensors
        grad_A, grad_B = linalg_solve_triangular_backward(
            grad_output,
            A,
            solution,
            upper=ctx.upper,
            left=ctx.left,
            unitriangular=ctx.unitriangular,
            needs_input_grad=ctx.needs_input_grad[:2],
            _inverse=inverse,
        )
        return grad_A, grad_B, None, None, None


def linalg_solve_triangular(A, B, *, upper, left=True, unitriangular=False, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR")
    if out is not None:
        return _linalg_solve_triangular_impl(
            A, B, upper=upper, left=left, unitriangular=unitriangular, out=out
        )
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return LinalgSolveTriangularFunction.apply(A, B, upper, left, unitriangular)
    return _linalg_solve_triangular_impl(
        A, B, upper=upper, left=left, unitriangular=unitriangular
    )


def linalg_solve_triangular_out(
    A, B, *, upper, left=True, unitriangular=False, out=None
):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_SOLVE_TRIANGULAR_OUT")
    return _linalg_solve_triangular_impl(
        A, B, upper=upper, left=left, unitriangular=unitriangular, out=out
    )
