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

"""linalg_lstsq via Householder TSQR on the augmented matrix [A | B].

Scope mirrors PyTorch's CUDA path (driver="gels"), real float32/float64, both
overdetermined (m >= n, TSQR) and underdetermined (m < n, min-norm via QR of
A^T); rank / singular_values are not produced (returned empty, as gels does).
Anything outside that - complex, a non-gels driver, or shapes beyond the native
tile / register-spill ceiling - falls back to the reference implementation
on CPU.

Method: QR([A | B]) = [[R_A, C], [0, R_D]]; back-substitute R_A X = C. Q is
never formed, so there is no ormqr step (the serial bottleneck in PyTorch's CUDA
composed path). Residual per RHS is ||R_D[:,k]||^2, free from the same factor.
Three stages: per-chunk panel QR -> tree-reduction combine -> back-substitution.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems import runtime
from flag_gems.ops.sum_to_size import sum_to_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Row budget for any single stacked block; drives the reduction fan-in.
# BLOCK_S * BLOCK_NC * 4 bytes is the SRAM/UB footprint.
_TARGET_STACK_ROWS = 256
# Byte budget for a panel tile, used by the block_m heuristic.
_TARGET_TILE_BYTES = 96 * 1024
# Tall-path routing ceiling on NC = n + nrhs: NC <= ceiling takes the
# monolithic kernel, above it the blocked TSQR path (both native).
# fp32 (measured on H20): the monolithic tile spills registers once BLOCK_NC
# reaches 256; NC<=128 beats torch-GPU, NC=160/256 spills to 230-370ms.
# fp64 (measured on H20, probe_f64.py, 2026-07-23): the 8-byte tile makes the
# monolithic kernel 3.5-10x SLOWER than blocked at EVERY NC (already 3.7x at
# NC=33) and it exhausts shared memory outright at NC>=129 — so fp64 tall
# always routes to the blocked path (ceiling 0).
_TALL_MAX_NC_F32 = 128
_TALL_MAX_NC_F64 = 0

# native compute dtypes (torch supports fp32/fp64 gels on CUDA)
_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _tl_dtype(torch_dtype):
    """Triton compute dtype for a supported torch float dtype."""
    return tl.float64 if torch_dtype == torch.float64 else tl.float32


# ---------------------------------------------------------------------------
# Shared device function: in-register Householder QR of a (BLOCK_R, BLOCK_C)
# tile. Returns the tile with R in its upper triangle (rows 0..NC-1).
# ---------------------------------------------------------------------------
@triton.jit
def _householder_qr(V, NC, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.arange(0, BLOCK_R)
    col = tl.arange(0, BLOCK_C)

    # Dynamic loop (NOT unrolled): every use of j below is a mask, which works
    # with a runtime j. Unrolling was measured strictly worse: superlinear
    # compile times and slower runtime from instruction-cache pressure.
    for j in range(NC):
        # extract column j, zeroing rows above the diagonal (select-and-reduce,
        # since Triton has no dynamic column slice)
        x = tl.sum(tl.where(col[None, :] == j, V, 0.0), axis=1)
        x = tl.where(row >= j, x, 0.0)

        # reflector v = x - alpha*e1; sign opposite the pivot avoids cancellation
        norm_x = tl.sqrt(tl.sum(x * x, axis=0))
        x_j = tl.sum(tl.where(row == j, x, 0.0), axis=0)
        sign = tl.where(x_j >= 0.0, 1.0, -1.0)
        alpha = -sign * norm_x

        v = tl.where(row == j, x - alpha, x)
        v = tl.where(row >= j, v, 0.0)

        vtv = tl.sum(v * v, axis=0)
        # zero column -> identity reflector; beta = 0 makes the update a no-op
        beta = tl.where(vtv > 0.0, 2.0 / tl.where(vtv > 0.0, vtv, 1.0), 0.0)

        # apply H = I - beta*v*v^T to the trailing submatrix. v is zero for
        # rows < j, so the row restriction is implicit; only cols >= j needed.
        w = tl.sum(v[:, None] * V, axis=0)
        w = tl.where(col >= j, w, 0.0)
        V = V - beta * v[:, None] * w[None, :]

    return V


# ---------------------------------------------------------------------------
# Stage 1: QR of each row-chunk of the augmented matrix [A | B].
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _panel_qr_kernel(
    A_ptr,
    B_ptr,
    R_ptr,
    M,
    stride_ab,
    stride_am,
    stride_an,
    stride_bb,
    stride_bm,
    stride_br,
    stride_rb,
    stride_rc,
    stride_ri,
    stride_rj,
    N,
    NC,
    BLOCK_M: tl.constexpr,
    BLOCK_NC: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    row = tl.arange(0, BLOCK_M)
    col = tl.arange(0, BLOCK_NC)
    m0 = pid_c * BLOCK_M
    rows_valid = (m0 + row) < M

    a_off = (
        pid_b * stride_ab + (m0 + row)[:, None] * stride_am + col[None, :] * stride_an
    )
    a_mask = rows_valid[:, None] & (col[None, :] < N)
    V = tl.load(A_ptr + a_off, mask=a_mask, other=0.0).to(COMPUTE)

    # B occupies columns [N, NC). rhs_idx clamped so masked lanes never form a
    # negative offset.
    rhs_idx = tl.maximum(col - N, 0)
    b_off = (
        pid_b * stride_bb
        + (m0 + row)[:, None] * stride_bm
        + rhs_idx[None, :] * stride_br
    )
    b_mask = rows_valid[:, None] & (col[None, :] >= N) & (col[None, :] < NC)
    Bblk = tl.load(B_ptr + b_off, mask=b_mask, other=0.0).to(COMPUTE)
    V = tl.where(col[None, :] >= N, Bblk, V)

    # Rows past M are zero-padded; zero rows do not change the QR factor.
    V = _householder_qr(V, NC, BLOCK_M, BLOCK_NC)

    r_off = (
        pid_b * stride_rb
        + pid_c * stride_rc
        + row[:, None] * stride_ri
        + col[None, :] * stride_rj
    )
    r_mask = (row[:, None] < NC) & (col[None, :] < NC)
    tl.store(R_ptr + r_off, tl.where(row[:, None] <= col[None, :], V, 0.0), mask=r_mask)


# ---------------------------------------------------------------------------
# Stage 2: fold G consecutive R-factors into one. Launched once per tree level.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _reduce_qr_kernel(
    RIN_ptr,
    ROUT_ptr,
    n_blocks,
    stride_ib,
    stride_ic,
    stride_ii,
    stride_ij,
    stride_ob,
    stride_oc,
    stride_oi,
    stride_oj,
    NC,
    G: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_NC: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)

    srow = tl.arange(0, BLOCK_S)
    col = tl.arange(0, BLOCK_NC)

    sub = srow // NC
    within = srow % NC
    src = pid_g * G + sub

    # Partial tail groups load as zero, leaving the QR factor unchanged.
    s_mask = (sub < G)[:, None] & (src < n_blocks)[:, None] & (col[None, :] < NC)
    s_off = (
        pid_b * stride_ib
        + src[:, None] * stride_ic
        + within[:, None] * stride_ii
        + col[None, :] * stride_ij
    )
    S = tl.load(RIN_ptr + s_off, mask=s_mask, other=0.0).to(COMPUTE)

    S = _householder_qr(S, NC, BLOCK_S, BLOCK_NC)

    o_off = (
        pid_b * stride_ob
        + pid_g * stride_oc
        + srow[:, None] * stride_oi
        + col[None, :] * stride_oj
    )
    o_mask = (srow[:, None] < NC) & (col[None, :] < NC)
    tl.store(
        ROUT_ptr + o_off, tl.where(srow[:, None] <= col[None, :], S, 0.0), mask=o_mask
    )


# ---------------------------------------------------------------------------
# Stage 3: back-substitution on the single surviving R. One program per batch.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _solve_kernel(
    R_ptr,
    X_ptr,
    RES_ptr,
    INFO_ptr,
    stride_rb,
    stride_ri,
    stride_rj,
    stride_xb,
    stride_xn,
    stride_xr,
    stride_eb,
    stride_er,
    RCOND,
    N,
    NC,
    BLOCK_NC: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid_b = tl.program_id(0)

    rr = tl.arange(0, BLOCK_NC)
    col = tl.arange(0, BLOCK_NC)

    r_off = pid_b * stride_rb + rr[:, None] * stride_ri + col[None, :] * stride_rj
    r_mask = (rr[:, None] < NC) & (col[None, :] < NC)
    S = tl.load(R_ptr + r_off, mask=r_mask, other=0.0).to(COMPUTE)

    # rank test on diag(R_A): |r_ii| relative to max|r_ii| (scale-free). Only A
    # columns participate. An exactly-zero column already gave beta=0 above.
    diag = tl.sum(tl.where(rr[:, None] == col[None, :], S, 0.0), axis=0)
    diag_abs = tl.where(col < N, tl.abs(diag), 0.0)
    r_max = tl.max(diag_abs, axis=0)
    tol = RCOND * r_max

    deficient_vec = (diag_abs <= tol) & (col < N)
    first_bad = tl.min(tl.where(deficient_vec, col + 1, N + 1), axis=0)
    info = tl.where(first_bad > N, 0, first_bad)
    tl.store(INFO_ptr + pid_b, info.to(tl.int32))

    # back-substitution R_A X = C, all RHS at once, kept in S's column frame.
    X = tl.zeros((BLOCK_NC, BLOCK_NC), dtype=COMPUTE)
    for t in range(N):
        i = N - 1 - t
        r_i = tl.sum(tl.where(rr[:, None] == i, S, 0.0), axis=0)
        c_i = tl.where(col >= N, r_i, 0.0)
        r_ii = tl.sum(tl.where(col == i, r_i, 0.0), axis=0)
        coef = tl.where((col > i) & (col < N), r_i, 0.0)
        dot = tl.sum(coef[:, None] * X, axis=0)

        # NaN (not 0) on a negligible pivot: 0 is not the minimum-norm solution,
        # so it would look plausible while being wrong. NaN propagates loudly.
        deficient = tl.abs(r_ii) <= tol
        safe_rii = tl.where(deficient, 1.0, r_ii)
        x_i = (c_i - dot) / safe_rii
        x_i = tl.where(deficient, float("nan"), x_i)
        X = tl.where(rr[:, None] == i, x_i[None, :], X)

    rhs_idx = tl.maximum(col - N, 0)
    x_off = pid_b * stride_xb + rr[:, None] * stride_xn + rhs_idx[None, :] * stride_xr
    x_mask = (rr[:, None] < N) & (col[None, :] >= N) & (col[None, :] < NC)
    tl.store(X_ptr + x_off, X, mask=x_mask)

    # residual per RHS = ||R_D[:,k]||^2, i.e. column norms of the rows n.. block.
    below = (rr[:, None] >= N) & (rr[:, None] < NC)
    res = tl.sum(tl.where(below, S * S, 0.0), axis=0)
    e_off = pid_b * stride_eb + rhs_idx * stride_er
    e_mask = (col >= N) & (col < NC)
    tl.store(RES_ptr + e_off, res, mask=e_mask)


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------
def _next_pow2(x):
    return 1 << (max(1, x) - 1).bit_length()


def _choose_block_m(m, block_nc):
    """Pick a power-of-two panel height.

    Small problems collapse to a single chunk (no reduction overhead); large
    ones are capped so the tile stays within _TARGET_TILE_BYTES. block_m only
    affects chunking/perf, never the result, as long as block_m >= NC.
    """
    budget = _prev_pow2(max(block_nc, _TARGET_TILE_BYTES // (block_nc * 4)))
    return max(block_nc, min(budget, _next_pow2(m)))


def _prev_pow2(x):
    p = _next_pow2(x)
    return p if p == x else p >> 1


def _lstsq_gels_tall(A, B, block_m=None, rcond=None):
    """A: (batch, m, n), m >= n.  B: (batch, m, nrhs).  fp32 or fp64, contiguous.

    Returns (X (batch, n, nrhs), residuals (batch, nrhs), info (batch,)).
    """
    batch, m, n = A.shape
    nrhs = B.shape[-1]
    dt = A.dtype
    compute = _tl_dtype(dt)
    NC = n + nrhs
    BLOCK_NC = _next_pow2(NC)
    if block_m is None:
        block_m = _choose_block_m(m, BLOCK_NC)
    assert block_m >= NC, f"block_m ({block_m}) must be >= n + nrhs ({NC})"

    n_chunks = triton.cdiv(m, block_m)
    G = max(2, _TARGET_STACK_ROWS // NC)
    BLOCK_S = _next_pow2(G * NC)

    A = A.contiguous()
    B = B.contiguous()

    buf_a = torch.zeros((batch, n_chunks, NC, NC), dtype=dt, device=A.device)
    buf_b = torch.zeros(
        (batch, max(1, triton.cdiv(n_chunks, G)), NC, NC), dtype=dt, device=A.device
    )

    if rcond is None:
        rcond = torch.finfo(dt).eps * max(m, n)

    with torch_device_fn.device(A.device):
        _panel_qr_kernel[(batch, n_chunks)](
            A,
            B,
            buf_a,
            m,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            buf_a.stride(0),
            buf_a.stride(1),
            buf_a.stride(2),
            buf_a.stride(3),
            N=n,
            NC=NC,
            BLOCK_M=block_m,
            BLOCK_NC=BLOCK_NC,
            COMPUTE=compute,
        )

        cur, nxt, live = buf_a, buf_b, n_chunks
        while live > 1:
            n_groups = triton.cdiv(live, G)
            _reduce_qr_kernel[(batch, n_groups)](
                cur,
                nxt,
                live,
                cur.stride(0),
                cur.stride(1),
                cur.stride(2),
                cur.stride(3),
                nxt.stride(0),
                nxt.stride(1),
                nxt.stride(2),
                nxt.stride(3),
                NC=NC,
                G=G,
                BLOCK_S=BLOCK_S,
                BLOCK_NC=BLOCK_NC,
                COMPUTE=compute,
            )
            cur, nxt, live = nxt, cur, n_groups

        X = torch.empty((batch, n, nrhs), dtype=dt, device=A.device)
        RES = torch.empty((batch, nrhs), dtype=dt, device=A.device)
        INFO = torch.empty((batch,), dtype=torch.int32, device=A.device)

        _solve_kernel[(batch,)](
            cur,
            X,
            RES,
            INFO,
            cur.stride(0),
            cur.stride(2),
            cur.stride(3),  # cur[:, 0] view
            X.stride(0),
            X.stride(1),
            X.stride(2),
            RES.stride(0),
            RES.stride(1),
            rcond,
            N=n,
            NC=NC,
            BLOCK_NC=BLOCK_NC,
            COMPUTE=compute,
        )
    return X, RES, INFO


# ---------------------------------------------------------------------------
# Blocked (no-ceiling) tall path. Right-looking PANEL-blocked Householder QR
# streams column panels through global memory, so NC is only a loop bound (no
# BLOCK_NC-wide register tile -> no spill at any NC). One generic kernel factors
# any (ROWS x NC) tile; it serves both the per-chunk panel factor and the TSQR
# reduce (stacked R-factors). Used when n+nrhs exceeds the monolithic ceiling;
# correct for all NC (validated bit-identical to monolithic). Never falls back.
# ---------------------------------------------------------------------------
def _blk_panel(block_rows, dt):
    """Panel width keeping ~3 working tiles within an SRAM budget (power of 2)."""
    bpe = 8 if dt == torch.float64 else 4
    p = (150 * 1024) // max(1, 3 * block_rows * bpe)
    return max(1, _prev_pow2(max(1, min(16, p))))


@libentry()
@triton.jit
def _blk_qr_kernel(
    W_ptr,
    ROWS,
    NC,
    swt,
    swi,
    swj,
    BLOCK_ROWS: tl.constexpr,
    PANEL: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.arange(0, BLOCK_ROWS)
    pj = tl.arange(0, PANEL)
    wb = pid * swt
    for p in range(0, NC, PANEL):
        pcols = p + pj
        po = wb + row[:, None] * swi + pcols[None, :] * swj
        pm = (row[:, None] < ROWS) & (pcols[None, :] < NC)
        Pblk = tl.load(W_ptr + po, mask=pm, other=0.0).to(COMPUTE)
        Vp = tl.zeros((BLOCK_ROWS, PANEL), dtype=COMPUTE)
        betas = tl.zeros((PANEL,), dtype=COMPUTE)
        for jj in range(PANEL):
            gj = p + jj  # global col == pivot row
            x = tl.sum(tl.where(pj[None, :] == jj, Pblk, 0.0), axis=1)
            x = tl.where(row >= gj, x, 0.0)
            active = gj < NC
            nrm = tl.sqrt(tl.sum(x * x, axis=0))
            xg = tl.sum(tl.where(row == gj, x, 0.0), axis=0)
            sign = tl.where(xg >= 0.0, 1.0, -1.0)
            alpha = -sign * nrm
            v = tl.where(row == gj, x - alpha, x)
            v = tl.where(row >= gj, v, 0.0)
            vtv = tl.sum(v * v, axis=0)
            beta = tl.where(
                (vtv > 0.0) & active, 2.0 / tl.where(vtv > 0.0, vtv, 1.0), 0.0
            )
            Vp = tl.where(pj[None, :] == jj, v[:, None], Vp)
            betas = tl.where(pj == jj, beta, betas)
            w = tl.sum(v[:, None] * Pblk, axis=0)
            w = tl.where(pj >= jj, w, 0.0)
            Pblk = Pblk - beta * v[:, None] * w[None, :]
        # panel columns are FINAL here (trailing updates only touch cols > p +
        # PANEL, and reflectors live in registers, never reloaded from W) — so
        # zero the sub-diagonal reflector junk at store time. W ends up exactly
        # [R; 0] and the host needs no triu (torch-free, per the no-torch rule).
        Pblk = tl.where(row[:, None] > pcols[None, :], 0.0, Pblk)
        tl.store(W_ptr + po, Pblk, mask=pm)
        for t in range(p + PANEL, NC, PANEL):
            tcols = t + pj
            to = wb + row[:, None] * swi + tcols[None, :] * swj
            tm = (row[:, None] < ROWS) & (tcols[None, :] < NC)
            Tblk = tl.load(W_ptr + to, mask=tm, other=0.0).to(COMPUTE)
            for jj in range(PANEL):
                v = tl.sum(tl.where(pj[None, :] == jj, Vp, 0.0), axis=1)
                bj = tl.sum(tl.where(pj == jj, betas, 0.0), axis=0)
                w = tl.sum(v[:, None] * Tblk, axis=0)
                Tblk = Tblk - bj * v[:, None] * w[None, :]
            tl.store(W_ptr + to, Tblk, mask=tm)


@libentry()
@triton.jit
def _blk_solve_kernel(
    R_ptr,
    X_ptr,
    RES_ptr,
    N,
    NC,
    nrhs,
    srb,
    sri,
    srj,
    sxb,
    sxn,
    sxr,
    seb,
    ser,
    RCOND,
    BLOCK_NC: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid = tl.program_id(0)
    cc = tl.arange(0, BLOCK_NC)
    rb = pid * srb
    di = rb + cc * sri + cc * srj  # diagonal as a strided vector
    diag = tl.load(R_ptr + di, mask=cc < NC, other=0.0).to(COMPUTE)
    diag_abs = tl.where(cc < N, tl.abs(diag), 0.0)
    tol = RCOND * tl.max(diag_abs, axis=0)

    # residual per rhs = sum_{i in [N,NC)} R[i, N+k]^2
    resv = tl.zeros((BLOCK_NC,), dtype=COMPUTE)
    for i in range(N, NC):
        ro = rb + i * sri + cc * srj
        r_i = tl.load(R_ptr + ro, mask=cc < NC, other=0.0).to(COMPUTE)
        resv += tl.where((cc >= N) & (cc < NC), r_i * r_i, 0.0)
    e_off = pid * seb + tl.maximum(cc - N, 0) * ser
    tl.store(RES_ptr + e_off, resv, mask=(cc >= N) & (cc < NC))

    for k in range(nrhs):
        x = tl.zeros((BLOCK_NC,), dtype=COMPUTE)
        for t in range(N):
            i = N - 1 - t
            ro = rb + i * sri + cc * srj
            r_i = tl.load(R_ptr + ro, mask=cc < NC, other=0.0).to(COMPUTE)
            r_ii = tl.sum(tl.where(cc == i, r_i, 0.0), axis=0)
            c_i = tl.sum(tl.where(cc == (N + k), r_i, 0.0), axis=0)
            dot = tl.sum(tl.where((cc > i) & (cc < N), r_i * x, 0.0), axis=0)
            defi = tl.abs(r_ii) <= tol
            xi = (c_i - dot) / tl.where(defi, 1.0, r_ii)
            xi = tl.where(defi, float("nan"), xi)
            x = tl.where(cc == i, xi, x)
        x_off = pid * sxb + cc * sxn + k * sxr
        tl.store(X_ptr + x_off, x, mask=cc < N)


def _tsqr_R(aug, NC, dt, compute):
    """Blocked TSQR of aug (batch, M, NC), M >= NC -> R (batch, NC, NC).
    Must run inside a torch_device_fn.device() context. Shared by the tall
    (aug = [A|B]) and wide (aug = A^T) no-ceiling paths.

    WARNING: consumes `aug` as scratch. When M is already a multiple of the
    chunk size (no padding), the reshape below ALIASES aug's storage and the
    in-place QR kernel destroys its contents. Callers must not reuse aug."""
    batch, M, _ = aug.shape
    dev = aug.device
    block_m = max(256, _next_pow2(NC))  # >= NC (need NC pivots)
    n_chunks = triton.cdiv(M, block_m)
    pad = n_chunks * block_m - M
    if pad:
        aug = flag_gems.cat(
            [aug, torch.zeros(batch, pad, NC, dtype=dt, device=dev)], dim=1
        )
    W = aug.reshape(batch, n_chunks, block_m, NC).reshape(-1, block_m, NC).contiguous()
    _blk_qr_kernel[(W.shape[0],)](
        W,
        block_m,
        NC,
        W.stride(0),
        W.stride(1),
        W.stride(2),
        BLOCK_ROWS=block_m,
        PANEL=_blk_panel(block_m, dt),
        COMPUTE=compute,
    )
    # _blk_qr_kernel stores exact [R; 0] (sub-diagonal zeroed on store), so the
    # top NC rows ARE upper-triangular R — plain slice-copy, no torch.triu.
    R = W[:, :NC, :NC].contiguous().reshape(batch, n_chunks, NC, NC)

    live = n_chunks
    G = max(2, _TARGET_STACK_ROWS // NC)
    while live > 1:
        ng = triton.cdiv(live, G)
        padb = ng * G - live
        if padb:
            R = flag_gems.cat(
                [R, torch.zeros(batch, padb, NC, NC, dtype=dt, device=dev)], dim=1
            )
        BR = _next_pow2(G * NC)
        S = R.reshape(batch, ng, G * NC, NC)
        if BR > G * NC:
            S = flag_gems.cat(
                [S, torch.zeros(batch, ng, BR - G * NC, NC, dtype=dt, device=dev)],
                dim=2,
            )
        Sf = S.reshape(-1, BR, NC).contiguous()
        _blk_qr_kernel[(Sf.shape[0],)](
            Sf,
            G * NC,
            NC,
            Sf.stride(0),
            Sf.stride(1),
            Sf.stride(2),
            BLOCK_ROWS=BR,
            PANEL=_blk_panel(BR, dt),
            COMPUTE=compute,
        )
        R = Sf[:, :NC, :NC].contiguous().reshape(batch, ng, NC, NC)
        live = ng
    return R.reshape(batch, NC, NC).contiguous()


# ---------------------------------------------------------------------------
# Right-looking blocked QR with compact-WY reflectors.
#
# TSQR needs `block_m >= NC` (a chunk must hold NC pivot rows), so a large NC
# forces few, huge chunks -> one program -> an effectively serial QR. Measured:
# square 2048x2048 takes ~5.7 s that way. This path panels over COLUMNS with a
# width decoupled from NC, so the trailing update stays gridded at any aspect
# ratio; the same shape takes ~47 ms (123x).
#
# Q = I - V T V^T, so the trailing update is two GEMMs:
#     W        = V^T @ trailing
#     trailing = trailing - V @ (T^T @ W)
# Validated offline to be equivalent to sequential Householder (R matches to
# 4e-15), which is why the existing `_blk_solve_kernel` is reused unchanged.
#
# NOTE: every store/load of the SAME addresses inside one program needs a
# tl.debug_barrier() -- Triton adds no implicit barrier, and the tile layouts
# differ between phases, so the elements are owned by different threads. The
# symptom of getting this wrong is silent, num_warps-dependent wrong answers.
# ---------------------------------------------------------------------------

_WY_PANEL = 16  # column-panel width (measured optimum; see wy_tune.py)
_WY_BLOCK_R = 512  # panel row-block
_WY_BLOCK_C = 64  # trailing column-block
_WY_WARPS = 8

# route to blocked TSQR only when it has BOTH enough row-chunks to fill the GPU
# and a small enough NC for each chunk's QR to be cheap; otherwise use WY.
# (measured head-to-head: chunks=32 -> TSQR wins 2-6x; chunks<=8 -> WY wins
#  1.6-10x, and by 123x on square)
_TSQR_MIN_CHUNKS = 16
_TSQR_MAX_NC = 256

# GCU400 toolchain's MaskAnalysis triggers a C++ assertion ("unsupported cmpi scenario") on _wy_panel's scalar cmpi
# pattern
# so the compact-WY path cannot compile at all. Route tall-path cases that used WY to TSQR instead:
# measured 2048x300 accuracy is identical; the cost is that a few square / large-NC cases are slower than WY,
# but availability takes priority.
_WY_PANEL_AVAILABLE = False


def _wy_cfg(dt):
    """(panel BLOCK_R, update BLOCK_R, BLOCK_C, num_stages) for a dtype."""
    if dt == torch.float64:
        return 256, 64, 64, 2
    return _WY_BLOCK_R, min(_WY_BLOCK_R, 128), _WY_BLOCK_C, 3


@libentry()
@triton.jit
def _wy_panel(
    W_ptr,
    TAU_ptr,
    T_ptr,
    M,
    NC,
    J0,
    PW,
    swb,
    swi,
    swj,
    stb,
    sTb,
    sTi,
    BLOCK_R: tl.constexpr,
    P: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    """Factor W[:, J0:J0+PW] in place and emit the compact-WY T factor.

    Reads the panel as (BLOCK_R x P) tiles, one rank-1 update per column.

    T comes out free: the per-column dot `v_k^T . Tile` is already needed for
    the trailing update, and its entries for columns i < k are exactly
    v_i^T v_k -- the Gram T is built from.

    This kernel is LATENCY-bound on dependent global round-trips (4 phases x
    m/BLOCK_R iterations x N columns), NOT bandwidth-bound: two separate
    traffic reductions (a register-resident tile, 48x less; sub-panel
    blocking, 2.7x less) both made it SLOWER. BLOCK_R is therefore the lever
    that matters -- it divides the round-trip count directly.

    NOTE: store-then-load of the same addresses in one program needs
    tl.debug_barrier(); Triton adds none and the tile layouts differ between
    phases, so wrong barriers give silent num_warps-dependent wrong answers.
    """
    b = tl.program_id(0)
    wb = b * swb
    kk = tl.arange(0, P)
    pcols = J0 + kk
    G = tl.zeros((P, P), dtype=COMPUTE)
    TAUS = tl.zeros((P,), dtype=COMPUTE)

    for k in range(PW):
        j = J0 + k
        acc = tl.zeros((1,), dtype=COMPUTE)
        for rb in range(0, M, BLOCK_R):
            rows = rb + tl.arange(0, BLOCK_R)
            msk = (rows < M) & (rows >= j)
            x = tl.load(W_ptr + wb + rows * swi + j * swj, mask=msk, other=0.0)
            acc += tl.sum(x * x, axis=0)
        x0 = tl.load(W_ptr + wb + j * swi + j * swj)
        nrm = tl.sqrt(tl.sum(acc, axis=0))
        sgn = tl.where(x0 >= 0.0, 1.0, -1.0)
        alpha = -sgn * nrm
        den = x0 - alpha
        safe = tl.abs(den) > 0.0
        tau = tl.where(safe, (alpha - x0) / tl.where(alpha != 0.0, alpha, 1.0), 0.0)
        tl.store(TAU_ptr + b * stb + k, tau)
        TAUS = tl.where(kk == k, tau, TAUS)
        tl.debug_barrier()

        for rb in range(0, M, BLOCK_R):
            rows = rb + tl.arange(0, BLOCK_R)
            m_lo = (rows < M) & (rows > j)
            x = tl.load(W_ptr + wb + rows * swi + j * swj, mask=m_lo, other=0.0)
            v = tl.where(safe, x / tl.where(safe, den, 1.0), 0.0)
            tl.store(W_ptr + wb + rows * swi + j * swj, v, mask=m_lo)
        tl.store(W_ptr + wb + j * swi + j * swj, alpha)
        tl.debug_barrier()

        wfull = tl.zeros((P,), dtype=COMPUTE)
        for rb in range(0, M, BLOCK_R):
            rows = rb + tl.arange(0, BLOCK_R)
            rm = rows < M
            vv = tl.load(
                W_ptr + wb + rows * swi + j * swj, mask=rm & (rows > j), other=0.0
            )
            vv = tl.where(rows == j, 1.0, vv)
            vv = tl.where(rows < j, 0.0, vv)
            off = wb + rows[:, None] * swi + pcols[None, :] * swj
            tm = rm[:, None] & (kk[None, :] < PW)
            A = tl.load(W_ptr + off, mask=tm, other=0.0)
            wfull += tl.sum(vv[:, None] * A, axis=0)
        G = tl.where(kk[None, :] == k, tl.where(kk < k, wfull, 0.0)[:, None], G)
        w = tl.where(kk > k, wfull, 0.0)
        tl.debug_barrier()

        for rb in range(0, M, BLOCK_R):
            rows = rb + tl.arange(0, BLOCK_R)
            rm = rows < M
            vv = tl.load(
                W_ptr + wb + rows * swi + j * swj, mask=rm & (rows > j), other=0.0
            )
            vv = tl.where(rows == j, 1.0, vv)
            vv = tl.where(rows < j, 0.0, vv)
            off = wb + rows[:, None] * swi + pcols[None, :] * swj
            tm = rm[:, None] & (kk[None, :] < PW) & (kk[None, :] > k)
            A = tl.load(W_ptr + off, mask=tm, other=0.0)
            tl.store(W_ptr + off, A - tau * vv[:, None] * w[None, :], mask=tm)
        tl.debug_barrier()

    T = tl.zeros((P, P), dtype=COMPUTE)
    for k in range(PW):
        tau = tl.sum(tl.where(kk == k, TAUS, 0.0), axis=0)
        z = tl.sum(tl.where(kk[None, :] == k, G, 0.0), axis=1)
        z = tl.where(kk < k, z, 0.0)
        sT = tl.sum(T * z[None, :], axis=1)
        col = tl.where(kk < k, -tau * sT, tl.where(kk == k, tau, 0.0))
        T = tl.where(kk[None, :] == k, col[:, None], T)
    tl.store(
        T_ptr + b * sTb + kk[:, None] * sTi + kk[None, :],
        T,
        mask=(kk[:, None] < PW) & (kk[None, :] < PW),
    )


@libentry()
@triton.jit
def _wy_update(
    W_ptr,
    T_ptr,
    M,
    NC,
    J0,
    PW,
    swb,
    swi,
    swj,
    sTb,
    sTi,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    P: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    """trailing -= V @ (T^T @ (V^T @ trailing)), gridded over column blocks."""
    b = tl.program_id(0)
    cb = tl.program_id(1)
    wb = b * swb
    kk = tl.arange(0, P)
    piv = J0 + kk
    cols = J0 + PW + cb * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < NC

    # ---- pass 1: Wacc = V^T @ trailing   (P x BLOCK_C) ----
    Wacc = tl.zeros((P, BLOCK_C), dtype=COMPUTE)
    for rb in range(J0, M, BLOCK_R):
        rows = rb + tl.arange(0, BLOCK_R)
        rmask = rows < M
        vo = wb + rows[:, None] * swi + piv[None, :] * swj
        vm = rmask[:, None] & (kk[None, :] < PW)
        Vb = tl.load(W_ptr + vo, mask=vm & (rows[:, None] > piv[None, :]), other=0.0)
        Vb = tl.where((rows[:, None] == piv[None, :]) & vm, 1.0, Vb)
        Vb = tl.where(rows[:, None] < piv[None, :], 0.0, Vb)
        to = wb + rows[:, None] * swi + cols[None, :] * swj
        Tb = tl.load(W_ptr + to, mask=rmask[:, None] & cmask[None, :], other=0.0)
        Wacc += tl.dot(tl.trans(Vb), Tb, input_precision="ieee")

    tl.debug_barrier()  # WAR: pass-1 reads before pass-2 overwrites

    # ---- Y = T^T @ Wacc ----
    tof = tl.load(
        T_ptr + b * sTb + kk[:, None] * sTi + kk[None, :],
        mask=(kk[:, None] < PW) & (kk[None, :] < PW),
        other=0.0,
    )
    Y = tl.dot(tl.trans(tof), Wacc, input_precision="ieee")

    # ---- pass 2: trailing -= V @ Y ----
    for rb in range(J0, M, BLOCK_R):
        rows = rb + tl.arange(0, BLOCK_R)
        rmask = rows < M
        vo = wb + rows[:, None] * swi + piv[None, :] * swj
        vm = rmask[:, None] & (kk[None, :] < PW)
        Vb = tl.load(W_ptr + vo, mask=vm & (rows[:, None] > piv[None, :]), other=0.0)
        Vb = tl.where((rows[:, None] == piv[None, :]) & vm, 1.0, Vb)
        Vb = tl.where(rows[:, None] < piv[None, :], 0.0, Vb)
        to = wb + rows[:, None] * swi + cols[None, :] * swj
        tm = rmask[:, None] & cmask[None, :]
        Tb = tl.load(W_ptr + to, mask=tm, other=0.0)
        tl.store(W_ptr + to, Tb - tl.dot(Vb, Y, input_precision="ieee"), mask=tm)


def _lstsq_gels_tall_wy(A, B, rcond=None):
    """Tall/square solve via right-looking blocked QR (compact-WY).

    Same (X, RES, INFO) contract as the other tall paths. Used where TSQR
    degenerates -- few row-chunks and/or large NC -- which is exactly the
    square-ish regime. The R it produces is the sequential-Householder R, so
    the shared `_blk_solve_kernel` finishes the job unchanged.
    """
    batch, m, n = A.shape
    nrhs = B.shape[-1]
    NC = n + nrhs
    dt = A.dtype
    compute = _tl_dtype(dt)
    dev = A.device
    if rcond is None:
        rcond = torch.finfo(dt).eps * max(m, n)

    P = _WY_PANEL
    _br, _ubr, _bc, _st = _wy_cfg(dt)
    W = flag_gems.cat([A.contiguous(), B.contiguous()], dim=-1).contiguous()
    tau = torch.zeros((batch, P), dtype=dt, device=dev)
    T = torch.zeros((batch, P, P), dtype=dt, device=dev)
    npiv = min(m, NC)
    with torch_device_fn.device(dev):
        for j0 in range(0, npiv, P):
            pw = min(P, npiv - j0)
            _wy_panel[(batch,)](
                W,
                tau,
                T,
                m,
                NC,
                j0,
                pw,
                W.stride(0),
                W.stride(1),
                W.stride(2),
                tau.stride(0),
                T.stride(0),
                T.stride(1),
                BLOCK_R=_br,
                P=P,
                COMPUTE=compute,
                num_warps=_WY_WARPS,
                num_stages=_st,
            )
            ntrail = NC - (j0 + pw)
            if ntrail <= 0:
                continue
            _wy_update[(batch, triton.cdiv(ntrail, _WY_BLOCK_C))](
                W,
                T,
                m,
                NC,
                j0,
                pw,
                W.stride(0),
                W.stride(1),
                W.stride(2),
                T.stride(0),
                T.stride(1),
                BLOCK_R=_ubr,
                BLOCK_C=_bc,
                P=P,
                COMPUTE=compute,
                num_warps=_WY_WARPS,
                num_stages=_st,
            )

        X = torch.empty((batch, n, nrhs), dtype=dt, device=dev)
        RES = torch.empty((batch, nrhs), dtype=dt, device=dev)
        _blk_solve_kernel[(batch,)](
            W,
            X,
            RES,
            n,
            NC,
            nrhs,
            W.stride(0),
            W.stride(1),
            W.stride(2),
            X.stride(0),
            X.stride(1),
            X.stride(2),
            RES.stride(0),
            RES.stride(1),
            rcond,
            BLOCK_NC=_next_pow2(NC),
            COMPUTE=compute,
        )
    INFO = torch.zeros((batch,), dtype=torch.int32, device=dev)
    return X, RES, INFO


def _lstsq_gels_tall_blocked(A, B, rcond=None):
    """No-ceiling tall solve via blocked TSQR (any NC). Same (X, RES, INFO)
    contract as _lstsq_gels_tall; INFO is unused by the caller (zeros)."""
    batch, m, n = A.shape
    nrhs = B.shape[-1]
    NC = n + nrhs
    dt = A.dtype
    compute = _tl_dtype(dt)
    dev = A.device
    if rcond is None:
        rcond = torch.finfo(dt).eps * max(m, n)
    aug = flag_gems.cat([A.contiguous(), B.contiguous()], dim=-1)
    with torch_device_fn.device(dev):
        Rf = _tsqr_R(aug, NC, dt, compute)
        X = torch.empty((batch, n, nrhs), dtype=dt, device=dev)
        RES = torch.empty((batch, nrhs), dtype=dt, device=dev)
        _blk_solve_kernel[(batch,)](
            Rf,
            X,
            RES,
            n,
            NC,
            nrhs,
            Rf.stride(0),
            Rf.stride(1),
            Rf.stride(2),
            X.stride(0),
            X.stride(1),
            X.stride(2),
            RES.stride(0),
            RES.stride(1),
            rcond,
            BLOCK_NC=_next_pow2(NC),
            COMPUTE=compute,
        )
    INFO = torch.zeros((batch,), dtype=torch.int32, device=dev)
    return X, RES, INFO


@libentry()
@triton.jit
def _wide_solve_kernel(
    R_ptr,
    B_ptr,
    W_ptr,
    M,
    nrhs,
    srb,
    sri,
    srj,
    sbb,
    sbm,
    sbr,
    swb,
    swm,
    swr,
    RCOND,
    BLOCK_M: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    # w = R^-1 R^-T b  (min-norm coeffs; x = A^T w done by the host GEMV).
    pid = tl.program_id(0)
    cc = tl.arange(0, BLOCK_M)
    rb = pid * srb
    di = rb + cc * sri + cc * srj
    diag = tl.load(R_ptr + di, mask=cc < M, other=0.0).to(COMPUTE)
    tol = RCOND * tl.max(tl.where(cc < M, tl.abs(diag), 0.0), axis=0)
    for k in range(nrhs):
        boff = pid * sbb + cc * sbm + k * sbr
        bk = tl.load(B_ptr + boff, mask=cc < M, other=0.0).to(COMPUTE)
        # forward: R^T z = b  (uses column i of R)
        z = tl.zeros((BLOCK_M,), dtype=COMPUTE)
        for i in range(M):
            rci = tl.load(R_ptr + rb + cc * sri + i * srj, mask=cc < M, other=0.0).to(
                COMPUTE
            )
            r_ii = tl.sum(tl.where(cc == i, rci, 0.0), axis=0)
            b_i = tl.sum(tl.where(cc == i, bk, 0.0), axis=0)
            s = tl.sum(tl.where(cc < i, rci * z, 0.0), axis=0)
            defi = tl.abs(r_ii) <= tol
            zi = tl.where(defi, float("nan"), (b_i - s) / tl.where(defi, 1.0, r_ii))
            z = tl.where(cc == i, zi, z)
        # back: R w = z  (uses row i of R)
        w = tl.zeros((BLOCK_M,), dtype=COMPUTE)
        for t in range(M):
            i = M - 1 - t
            rri = tl.load(R_ptr + rb + i * sri + cc * srj, mask=cc < M, other=0.0).to(
                COMPUTE
            )
            r_ii = tl.sum(tl.where(cc == i, rri, 0.0), axis=0)
            z_i = tl.sum(tl.where(cc == i, z, 0.0), axis=0)
            s = tl.sum(tl.where(cc > i, rri * w, 0.0), axis=0)
            defi = tl.abs(r_ii) <= tol
            wi = tl.where(defi, float("nan"), (z_i - s) / tl.where(defi, 1.0, r_ii))
            w = tl.where(cc == i, wi, w)
        tl.store(W_ptr + pid * swb + cc * swm + k * swr, w, mask=cc < M)


@libentry()
@triton.jit
def _atw_gemv_kernel(
    A_ptr,
    W_ptr,
    X_ptr,
    M,
    N,
    nrhs,
    sab,
    sam,
    san,
    swb,
    swm,
    swr,
    sxb,
    sxn,
    sxr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    # X[b] = A[b]^T @ W[b]:  X[i, j] = sum_k A[k, i] * W[k, j].
    # Reads A through its strides directly — no A^T materialization.
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # i in [0, N)
    kk = tl.arange(0, BLOCK_K)
    ab = pid_b * sab
    for j in range(nrhs):
        acc = tl.zeros((BLOCK_N,), dtype=COMPUTE)
        for k0 in range(0, M, BLOCK_K):
            ks = k0 + kk
            a = tl.load(
                A_ptr + ab + ks[:, None] * sam + cols[None, :] * san,
                mask=(ks[:, None] < M) & (cols[None, :] < N),
                other=0.0,
            ).to(COMPUTE)
            wv = tl.load(
                W_ptr + pid_b * swb + ks * swm + j * swr, mask=ks < M, other=0.0
            ).to(COMPUTE)
            acc += tl.sum(a * wv[:, None], axis=0)
        tl.store(X_ptr + pid_b * sxb + cols * sxn + j * sxr, acc, mask=cols < N)


def _wy_R(aug, NC, dt, compute):
    """Blocked WY QR of aug (batch, M, NC), M >= NC -> R.

    Same contract as `_tsqr_R` (CONSUMES its input as in-place scratch, returns
    an (batch, NC, NC) view of R), but via the right-looking compact-WY driver,
    which does not need block_m >= NC and so does not degenerate to a single
    program when NC is large.

    The reflectors are left in the strict lower triangle (LAPACK layout); both
    `_blk_solve_kernel` and `_wide_solve_kernel` only ever read the diagonal and
    above, so no triangular cleanup is needed (and none would be allowed -- the
    op must not compute through torch).
    """
    batch, M, _ = aug.shape
    dev = aug.device
    P = _WY_PANEL
    _br, _ubr, _bc, _st = _wy_cfg(dt)
    W = aug
    tau = torch.zeros((batch, P), dtype=dt, device=dev)
    T = torch.zeros((batch, P, P), dtype=dt, device=dev)
    npiv = min(M, NC)
    for j0 in range(0, npiv, P):
        pw = min(P, npiv - j0)
        _wy_panel[(batch,)](
            W,
            tau,
            T,
            M,
            NC,
            j0,
            pw,
            W.stride(0),
            W.stride(1),
            W.stride(2),
            tau.stride(0),
            T.stride(0),
            T.stride(1),
            BLOCK_R=_br,
            P=P,
            COMPUTE=compute,
            num_warps=_WY_WARPS,
            num_stages=_st,
        )
        ntrail = NC - (j0 + pw)
        if ntrail <= 0:
            continue
        _wy_update[(batch, triton.cdiv(ntrail, _WY_BLOCK_C))](
            W,
            T,
            M,
            NC,
            j0,
            pw,
            W.stride(0),
            W.stride(1),
            W.stride(2),
            T.stride(0),
            T.stride(1),
            BLOCK_R=_ubr,
            BLOCK_C=_bc,
            P=P,
            COMPUTE=compute,
            num_warps=_WY_WARPS,
            num_stages=_st,
        )
    return W[:, :NC, :NC]


def _lstsq_gels_wide_blocked(A, B, rcond=None):
    """No-ceiling underdetermined (m < n) min-norm solve, any size.
    x = A^T R^-1 R^-T b with A^T = QR (no Q formed). The QR driver is chosen
    by m: blocked TSQR for genuinely wide inputs, compact-WY once m is large
    enough that TSQR would collapse to a single program."""
    batch, m, n = A.shape
    nrhs = B.shape[-1]
    dt = A.dtype
    compute = _tl_dtype(dt)
    dev = A.device
    if rcond is None:
        rcond = torch.finfo(dt).eps * max(m, n)
    with torch_device_fn.device(dev):
        # _tsqr_R consumes its input as in-place scratch, so hand it a clone of
        # the transpose (clone, not .contiguous(): for m == 1 the transpose
        # view is already "contiguous" and would alias the caller's A).
        scratch = A.transpose(-1, -2).clone(memory_format=torch.contiguous_format)
        # A^T is (n, m), so the SHORT dimension of this QR is m. TSQR needs
        # block_m >= m, so a wide matrix with large m degenerates to one
        # program exactly as square does on the tall path -- route those to WY.
        # (Genuinely wide inputs have small m and stay on TSQR, which is ideal
        # for the resulting tall-skinny A^T.)
        # The WY panel cannot compile on the current GCU400 toolchain (MaskAnalysis scalar cmpi assertion),
        # so even large m uses TSQR uniformly; large m degrades to a single program, trading performance for
        # availability.
        if m > _TSQR_MAX_NC and _WY_PANEL_AVAILABLE:
            R = _wy_R(scratch, m, dt, compute)  # (batch, m, m) view
        else:
            R = _tsqr_R(scratch, m, dt, compute)  # (batch, m, m)
        Bf = B.contiguous()
        w = torch.empty((batch, m, nrhs), dtype=dt, device=dev)
        _wide_solve_kernel[(batch,)](
            R,
            Bf,
            w,
            m,
            nrhs,
            R.stride(0),
            R.stride(1),
            R.stride(2),
            Bf.stride(0),
            Bf.stride(1),
            Bf.stride(2),
            w.stride(0),
            w.stride(1),
            w.stride(2),
            rcond,
            BLOCK_M=_next_pow2(m),
            COMPUTE=compute,
        )
        # final GEMV x = A^T w with our own kernel (no torch.bmm — the op must
        # not compute through torch, per the no-torch review rule). The kernel
        # indexes A itself via strides, so no transpose is materialized.
        X = torch.empty((batch, n, nrhs), dtype=dt, device=dev)
        BLOCK_N = 128  # output-column tile (n padded to this in the grid)
        BLOCK_K = 32  # K-accumulation chunk; memory-bound GEMV, not tuning-sensitive
        _atw_gemv_kernel[(batch, triton.cdiv(n, BLOCK_N))](
            A,
            w,
            X,
            m,
            n,
            nrhs,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            w.stride(0),
            w.stride(1),
            w.stride(2),
            X.stride(0),
            X.stride(1),
            X.stride(2),
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            COMPUTE=compute,
        )
    INFO = torch.zeros((batch,), dtype=torch.int32, device=dev)
    return X, INFO


def _fallback(A, b, rcond, driver):
    """Reference path for cases outside the fast-path scope. Routed through CPU
    so it does not re-enter our overridden device kernel."""
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_LSTSQ")
    res = torch.linalg.lstsq(A.cpu(), b.cpu(), rcond=rcond, driver=driver)
    dev = A.device
    return (
        res.solution.to(dev),
        res.residuals.to(dev),
        res.rank.to(dev),
        res.singular_values.to(dev),
    )


# ---------------------------------------------------------------------------
# Underdetermined (m < n): minimum-norm solve via QR of A^T (single tile).
#   A^T = Q R  ->  solve R^T z = b (forward subst)  ->  x = Q z  (min norm).
# Unlike the tall path this must APPLY Q (forward), so we store the Householder
# reflectors and apply them in reverse. One program per batch element; bounded
# by the tile (W + reflectors), else the caller uses the blocked wide path.
# ---------------------------------------------------------------------------
# GCU400's DSM limit is 917504 bytes: a single-tile kernel at 64x512 (area=32768)
# needs 1030144 bytes and raises OutOfResources directly. Lower the budget to 16384 so boundary and larger
# shapes use blocked TSQR (measured max error 1.6e-7 at 64x512).
_UNDERDET_TILE_F32 = 16384
_UNDERDET_TILE_F64 = 8192


@libentry()
@triton.jit
def _underdet_kernel(
    A_ptr,
    B_ptr,
    X_ptr,
    INFO_ptr,
    stride_ab,
    stride_am,
    stride_an,
    stride_bb,
    stride_bm,
    stride_br,
    stride_xb,
    stride_xn,
    stride_xr,
    RCOND,
    M,
    N,
    NRHS,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_NRHS: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.arange(0, BLOCK_R)  # n-dim (rows of A^T)
    col = tl.arange(0, BLOCK_M)  # m-dim (cols of A^T)
    kk = tl.arange(0, BLOCK_NRHS)

    # W = A^T : W[i,j] = A[j,i]
    a_off = pid * stride_ab + col[None, :] * stride_am + row[:, None] * stride_an
    a_mask = (row[:, None] < N) & (col[None, :] < M)
    W = tl.load(A_ptr + a_off, mask=a_mask, other=0.0).to(COMPUTE)

    Vh = tl.zeros((BLOCK_R, BLOCK_M), dtype=COMPUTE)  # reflector j in col j
    tau = tl.zeros((BLOCK_M,), dtype=COMPUTE)

    # --- Householder QR of W, storing reflectors ---------------------------
    for j in range(M):
        x = tl.sum(tl.where(col[None, :] == j, W, 0.0), axis=1)
        x = tl.where(row >= j, x, 0.0)
        norm = tl.sqrt(tl.sum(x * x, axis=0))
        xj = tl.sum(tl.where(row == j, x, 0.0), axis=0)
        sign = tl.where(xj >= 0.0, 1.0, -1.0)
        alpha = -sign * norm
        v = tl.where(row == j, x - alpha, x)
        v = tl.where(row >= j, v, 0.0)
        vtv = tl.sum(v * v, axis=0)
        beta = tl.where(vtv > 0.0, 2.0 / tl.where(vtv > 0.0, vtv, 1.0), 0.0)
        Vh = tl.where(col[None, :] == j, v[:, None], Vh)
        tau = tl.where(col == j, beta, tau)
        w = tl.sum(v[:, None] * W, axis=0)
        w = tl.where(col >= j, w, 0.0)
        W = W - beta * v[:, None] * w[None, :]

    # --- rank guard on diag(R): diag[j] = W[j,j] ---------------------------
    diag = tl.sum(tl.where(row[:, None] == col[None, :], W, 0.0), axis=0)
    diag_abs = tl.where(col < M, tl.abs(diag), 0.0)
    r_max = tl.max(diag_abs, axis=0)
    tol = RCOND * r_max
    deficient = (diag_abs <= tol) & (col < M)
    first_bad = tl.min(tl.where(deficient, col + 1, M + 1), axis=0)
    info = tl.where(first_bad > M, 0, first_bad)
    tl.store(INFO_ptr + pid, info.to(tl.int32))

    # b into rows 0..M-1
    b_off = pid * stride_bb + row[:, None] * stride_bm + kk[None, :] * stride_br
    b_mask = (row[:, None] < M) & (kk[None, :] < NRHS)
    Bblk = tl.load(B_ptr + b_off, mask=b_mask, other=0.0).to(COMPUTE)

    # --- solve R^T z = b (forward substitution), z in rows 0..M-1 ----------
    z = tl.zeros((BLOCK_R, BLOCK_NRHS), dtype=COMPUTE)
    for i in range(M):
        Rcol = tl.sum(tl.where(col[None, :] == i, W, 0.0), axis=1)  # R[:,i]
        r_ii = tl.sum(tl.where(row == i, Rcol, 0.0), axis=0)
        coef = tl.where(row < i, Rcol, 0.0)
        s = tl.sum(coef[:, None] * z, axis=0)  # (nrhs,)
        b_i = tl.sum(tl.where(row[:, None] == i, Bblk, 0.0), axis=0)
        deficient_i = tl.abs(r_ii) <= tol
        safe = tl.where(deficient_i, 1.0, r_ii)
        z_i = (b_i - s) / safe
        z_i = tl.where(deficient_i, float("nan"), z_i)
        z = tl.where(row[:, None] == i, z_i[None, :], z)

    # --- x = Q z : apply H_{M-1} .. H_0 to [z; 0] --------------------------
    y = z  # rows>=M already zero
    for t in range(M):
        j = M - 1 - t
        vj = tl.sum(tl.where(col[None, :] == j, Vh, 0.0), axis=1)
        tau_j = tl.sum(tl.where(col == j, tau, 0.0), axis=0)
        d = tl.sum(vj[:, None] * y, axis=0)  # (nrhs,)
        y = y - tau_j * vj[:, None] * d[None, :]

    x_off = pid * stride_xb + row[:, None] * stride_xn + kk[None, :] * stride_xr
    x_mask = (row[:, None] < N) & (kk[None, :] < NRHS)
    tl.store(X_ptr + x_off, y, mask=x_mask)


def _lstsq_gels_wide(A, B, rcond=None):
    """A: (batch, m, n) with m < n.  B: (batch, m, nrhs).  fp32 or fp64.

    Returns (X (batch, n, nrhs), info (batch,)) — the minimum-norm solution.
    """
    batch, m, n = A.shape
    nrhs = B.shape[-1]
    dt = A.dtype
    A = A.contiguous()
    B = B.contiguous()
    X = torch.empty((batch, n, nrhs), dtype=dt, device=A.device)
    INFO = torch.empty((batch,), dtype=torch.int32, device=A.device)
    if rcond is None:
        rcond = torch.finfo(dt).eps * max(m, n)

    with torch_device_fn.device(A.device):
        _underdet_kernel[(batch,)](
            A,
            B,
            X,
            INFO,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            X.stride(0),
            X.stride(1),
            X.stride(2),
            rcond,
            M=m,
            N=n,
            NRHS=nrhs,
            BLOCK_R=_next_pow2(n),
            BLOCK_M=_next_pow2(m),
            BLOCK_NRHS=_next_pow2(nrhs),
            COMPUTE=_tl_dtype(dt),
        )
    return X, INFO


def _empty_rank_sv(A):
    return (
        torch.empty(0, dtype=torch.int64, device=A.device),
        torch.empty(0, dtype=A.dtype, device=A.device),
    )


def _linalg_lstsq_forward(A, b, rcond=None, driver=None):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_LSTSQ")

    # non-gels driver: torch's CUDA gels backend rejects it -> raise likewise
    # (do NOT silently CPU-fall-back and compute a result torch would refuse).
    if driver not in (None, "gels"):
        raise RuntimeError(
            "torch.linalg.lstsq: `driver` other than `gels` is not " "supported on CUDA"
        )

    # unsupported dtype / shape -> reference fallback
    if A.dtype not in _SUPPORTED_DTYPES or A.is_complex() or A.dim() < 2 or b.dim() < 1:
        return _fallback(A, b, rcond, driver)

    m, n = A.shape[-2], A.shape[-1]

    # RHS classification, matching torch.linalg.lstsq exactly:
    #   - VECTOR rhs: b has one fewer dim than A AND b.shape == A.shape[:-1]
    #     exactly. batch = A's, no broadcast.
    #   - MATRIX rhs (dim_diff == 0): b is (*, m, nrhs), same ndim as A; batch
    #     dims broadcast against A's.
    #   - anything else (incl. dim_diff == 1 that is NOT an exact vector rhs, or
    #     dim_diff not in {0,1}) torch rejects -> fall back so we raise likewise.
    dim_diff = A.dim() - b.dim()
    if dim_diff == 1 and tuple(b.shape) == tuple(A.shape[:-1]):
        vector_rhs, b2 = True, b.unsqueeze(-1)
    elif dim_diff == 0:
        vector_rhs, b2 = False, b
    else:
        return _fallback(A, b, rcond, driver)
    if b2.shape[-2] != m:  # b's row count must be m
        return _fallback(A, b, rcond, driver)
    nrhs = b2.shape[-1]

    try:
        batch_shape = torch.broadcast_shapes(A.shape[:-2], b2.shape[:-2])
    except RuntimeError:  # non-broadcastable batches
        return _fallback(A, b, rcond, driver)
    A_bc = A.expand(*batch_shape, m, n)
    B_bc = b2.expand(*batch_shape, m, nrhs)

    # degenerate dims (m/n/nrhs == 0): shape-determined, no kernel work — handled
    # NATIVELY. Exact torch semantics (BatchLinearAlgebra.cpp,
    # linalg_lstsq_out_info):
    #   - solution is (*, n, nrhs) (squeezed for vector b); explicitly
    #     zero-FILLED when m == 0, 0-numel anyway when n or nrhs is 0.
    #   - residuals: torch post-processes iff m > n (gels), summing squares of
    #     the working buffer's rows n:m — but LAPACK ?gels QUICK-RETURNS when
    #     min(m, n) == 0 or nrhs == 0 and zeroes that whole buffer (dlaset), so
    #     the result is ZEROS of shape (*, nrhs) (verified on H20: NOT sum b^2).
    #     When m <= n it stays the initial empty(0).
    #   - rank / singular_values: always empty for the gels driver.
    if m == 0 or n == 0 or nrhs == 0:
        solution = torch.zeros((*batch_shape, n, nrhs), dtype=A.dtype, device=A.device)
        if vector_rhs:
            solution = solution.squeeze(-1)
        if m > n:  # here that means n or nrhs == 0
            residuals = torch.zeros(
                (*batch_shape, nrhs), dtype=A.dtype, device=A.device
            )
        else:
            residuals = torch.empty(0, dtype=A.dtype, device=A.device)
        rank, singular_values = _empty_rank_sv(A)
        return solution, residuals, rank, singular_values

    if m < n:
        # underdetermined min-norm. Within the measured tile area budget the fast
        # single-tile kernel (with Q-apply) wins; beyond it, the blocked TSQR path
        # (QR of A^T -> R, then x = A^T R^-1 R^-T b, no Q). Native either way.
        tile = _next_pow2(n) * _next_pow2(m)
        budget = _UNDERDET_TILE_F32 if A.dtype == torch.float32 else _UNDERDET_TILE_F64
        Af = A_bc.reshape(-1, m, n)
        Bf = B_bc.reshape(-1, m, nrhs)
        if tile <= budget:
            X, _INFO = _lstsq_gels_wide(Af, Bf, rcond=rcond)
        else:
            X, _INFO = _lstsq_gels_wide_blocked(Af, Bf, rcond=rcond)
        solution = X.reshape(*batch_shape, n, nrhs)
        if vector_rhs:
            solution = solution.squeeze(-1)
        residuals = torch.empty(0, dtype=A.dtype, device=A.device)  # m < n
        rank, singular_values = _empty_rank_sv(A)
        return solution, residuals, rank, singular_values

    # overdetermined or square (m >= n). Three native paths, no fallback:
    #   monolithic TSQR  - small NC, fastest when it fits in registers
    #   blocked TSQR     - tall-skinny: needs many row-chunks to fill the GPU
    #   blocked WY QR    - everything else, incl. square, where TSQR degenerates
    #                      to one program (measured 123x faster at 2048x2048)
    max_nc = _TALL_MAX_NC_F32 if A.dtype == torch.float32 else _TALL_MAX_NC_F64
    Af = A_bc.reshape(-1, m, n)
    Bf = B_bc.reshape(-1, m, nrhs)
    NC = n + nrhs
    chunks = triton.cdiv(m, max(256, _next_pow2(NC)))
    if NC <= max_nc:
        X, RES, _INFO = _lstsq_gels_tall(Af, Bf, rcond=rcond)
    elif (not _WY_PANEL_AVAILABLE) or (
        chunks >= _TSQR_MIN_CHUNKS and NC <= _TSQR_MAX_NC
    ):
        # The WY panel cannot compile on the current toolchain, so TSQR is used uniformly; other toolchains still
        # choose between TSQR and WY by chunk count / NC scale.
        X, RES, _INFO = _lstsq_gels_tall_blocked(Af, Bf, rcond=rcond)
    else:
        X, RES, _INFO = _lstsq_gels_tall_wy(Af, Bf, rcond=rcond)

    solution = X.reshape(*batch_shape, n, nrhs)
    if vector_rhs:
        solution = solution.squeeze(-1)

    # torch returns residuals only when m > n (gels), else an empty tensor.
    # Note: torch squeezes the SOLUTION for a vector b, but keeps residuals at
    # shape (*, nrhs) — so a vector b gives residuals of shape (*, 1), NOT a
    # scalar. Do not squeeze here.
    if m > n:
        residuals = RES.reshape(*batch_shape, nrhs)
    else:
        residuals = torch.empty(0, dtype=A.dtype, device=A.device)

    rank, singular_values = _empty_rank_sv(A)
    return solution, residuals, rank, singular_values


# Backward (autograd) support: gels driver VJP via Triton kernels.
# tall (m >= n): Y=(A^T A)^-1 dX, dA=(B-AX)Y^T - A Y X^T, dB=A Y
# wide (m < n):  W=(A A^T)^-1 B, V=(A A^T)^-1 A, K=V dX, dB=K,
#                dA=W dX^T - K X^T - (W dX^T A^T) V
# GEMM tile: the IEEE-precision fp32 dot path compiles/schedules poorly at 64 on GCU400.
_BWD_BLOCK = 32
_BWD_SOLVE_TILE = 8192


@libentry()
@triton.jit
def _bwd_copy_kernel(
    SRC_ptr,
    DST_ptr,
    ROWS,
    COLS,
    ssb,
    ssr,
    ssc,
    sdb,
    sdr,
    sdc,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)
    rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (rr[:, None] < ROWS) & (cc[None, :] < COLS)
    v = tl.load(
        SRC_ptr + pid_b * ssb + rr[:, None] * ssr + cc[None, :] * ssc,
        mask=mask,
        other=0.0,
    )
    tl.store(
        DST_ptr + pid_b * sdb + rr[:, None] * sdr + cc[None, :] * sdc, v, mask=mask
    )


@libentry()
@triton.jit
def _bwd_bmm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    sab,
    sam,
    sak,
    sbb,
    sbk,
    sbn,
    scb,
    scm,
    scn,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    """C = ALPHA * op(A) @ op(B) + BETA * C, batched over dim 0."""
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    ab = pid_b * sab
    bb = pid_b * sbb
    cb = pid_b * scb

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=COMPUTE)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k0 * BLOCK_K + rk
        amask = (rm[:, None] < M) & (kk[None, :] < K)
        bmask = (kk[:, None] < K) & (rn[None, :] < N)
        if TRANS_A:
            a = tl.load(
                A_ptr + ab + kk[None, :] * sam + rm[:, None] * sak,
                mask=amask,
                other=0.0,
            ).to(COMPUTE)
        else:
            a = tl.load(
                A_ptr + ab + rm[:, None] * sam + kk[None, :] * sak,
                mask=amask,
                other=0.0,
            ).to(COMPUTE)
        if TRANS_B:
            bt = tl.load(
                B_ptr + bb + rn[None, :] * sbk + kk[:, None] * sbn,
                mask=bmask,
                other=0.0,
            ).to(COMPUTE)
        else:
            bt = tl.load(
                B_ptr + bb + kk[:, None] * sbk + rn[None, :] * sbn,
                mask=bmask,
                other=0.0,
            ).to(COMPUTE)
        acc += tl.dot(a, bt, input_precision="ieee")

    cmask = (rm[:, None] < M) & (rn[None, :] < N)
    if BETA != 0.0:
        cold = tl.load(
            C_ptr + cb + rm[:, None] * scm + rn[None, :] * scn,
            mask=cmask,
            other=0.0,
        ).to(COMPUTE)
        acc = ALPHA * acc + BETA * cold
    else:
        acc = ALPHA * acc
    tl.store(C_ptr + cb + rm[:, None] * scm + rn[None, :] * scn, acc, mask=cmask)


@libentry()
@triton.jit
def _bwd_rtri_solve_kernel(
    R_ptr,
    RHS_ptr,
    Y_ptr,
    Q,
    NCOL,
    srb,
    sri,
    srj,
    shb,
    shi,
    shj,
    syb,
    syi,
    syj,
    BLOCK_Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
    COMPUTE: tl.constexpr,
):
    """Y = (R^T R)^-1 RHS for upper-triangular R: solve R^T u = RHS then R Y = u.

    One program per batch element per RHS column block; the RHS columns are
    independent. `u` is overwritten by `y` in place (back substitution only
    reads u_i at step i, after which it is final), so a single tile is live.
    """
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    q = tl.arange(0, BLOCK_Q)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < NCOL
    qmask = q < Q

    rhs = tl.load(
        RHS_ptr + pid_b * shb + q[:, None] * shi + cols[None, :] * shj,
        mask=qmask[:, None] & cmask[None, :],
        other=0.0,
    ).to(COMPUTE)
    rb = pid_b * srb

    u = tl.zeros((BLOCK_Q, BLOCK_C), dtype=COMPUTE)
    for i in range(Q):
        rcol = tl.load(R_ptr + rb + q * sri + i * srj, mask=qmask, other=0.0).to(
            COMPUTE
        )
        r_ii = tl.sum(tl.where(q == i, rcol, 0.0), axis=0)
        s = tl.sum(tl.where(q < i, rcol, 0.0)[:, None] * u, axis=0)
        rhs_i = tl.sum(tl.where(q[:, None] == i, rhs, 0.0), axis=0)
        ui = (rhs_i - s) / r_ii
        u = tl.where(q[:, None] == i, ui[None, :], u)

    y = u
    for t in range(Q):
        i = Q - 1 - t
        rrow = tl.load(R_ptr + rb + i * sri + q * srj, mask=qmask, other=0.0).to(
            COMPUTE
        )
        r_ii = tl.sum(tl.where(q == i, rrow, 0.0), axis=0)
        s = tl.sum(tl.where(q > i, rrow, 0.0)[:, None] * y, axis=0)
        u_i = tl.sum(tl.where(q[:, None] == i, y, 0.0), axis=0)
        yi = (u_i - s) / r_ii
        y = tl.where(q[:, None] == i, yi[None, :], y)

    tl.store(
        Y_ptr + pid_b * syb + q[:, None] * syi + cols[None, :] * syj,
        y,
        mask=qmask[:, None] & cmask[None, :],
    )


def _bwd_copy(src, dst):
    batch, rows, cols = src.shape
    grid = (batch, triton.cdiv(rows, _BWD_BLOCK), triton.cdiv(cols, 64))
    _bwd_copy_kernel[grid](
        src,
        dst,
        rows,
        cols,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        BLOCK_R=_BWD_BLOCK,
        BLOCK_C=64,
        num_warps=4,
    )


def _bwd_bmm(a, b, out=None, alpha=1.0, beta=0.0, trans_a=False, trans_b=False):
    """Batched C = alpha * op(A) @ op(B) + beta * C via Triton."""
    batch = a.shape[0]
    if trans_a:
        K, M = a.shape[1], a.shape[2]
    else:
        M, K = a.shape[1], a.shape[2]
    if trans_b:
        N, K2 = b.shape[1], b.shape[2]
    else:
        K2, N = b.shape[1], b.shape[2]
    if K != K2:
        raise ValueError(f"matmul shape mismatch: {a.shape} vs {b.shape}")
    if out is None:
        out = torch.empty((batch, M, N), dtype=a.dtype, device=a.device)
    block = _BWD_BLOCK
    grid = (batch, triton.cdiv(M, block), triton.cdiv(N, block))
    _bwd_bmm_kernel[grid](
        a,
        b,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        ALPHA=alpha,
        BETA=beta,
        TRANS_A=trans_a,
        TRANS_B=trans_b,
        BLOCK_M=block,
        BLOCK_N=block,
        BLOCK_K=block,
        COMPUTE=_tl_dtype(a.dtype),
        num_warps=4,
        num_stages=2,
    )
    return out


def _bwd_solve_rt_r(R, rhs):
    """Y = (R^T R)^-1 rhs, batched. R: (batch, q, q) upper-triangular."""
    batch, q = R.shape[0], R.shape[1]
    ncol = rhs.shape[-1]
    out = torch.empty((batch, q, ncol), dtype=R.dtype, device=R.device)
    block_q = _next_pow2(q)
    block_c = max(1, min(16, _BWD_SOLVE_TILE // block_q))
    grid = (batch, triton.cdiv(ncol, block_c))
    _bwd_rtri_solve_kernel[grid](
        R,
        rhs,
        out,
        q,
        ncol,
        R.stride(0),
        R.stride(1),
        R.stride(2),
        rhs.stride(0),
        rhs.stride(1),
        rhs.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_Q=block_q,
        BLOCK_C=block_c,
        COMPUTE=_tl_dtype(R.dtype),
        num_warps=4,
    )
    return out


def _bwd_qr_R(scratch, nc):
    """R factor of `scratch` (batch, rows, nc), rows >= nc. Consumes `scratch`."""
    return _tsqr_R(scratch, nc, scratch.dtype, _tl_dtype(scratch.dtype))


def _bwd_lstsq(A, B, X, G, R=None):
    """Gradients of the gels solution. A/B/X/G: (batch, m, n)/(batch, m, k)/
    (batch, n, k)/(batch, n, k). Returns (grad_A, grad_B) with Triton kernels."""
    batch, m, n = A.shape
    k = B.shape[-1]
    dt = A.dtype
    dev = A.device
    if m >= n:
        if R is None:
            R = _bwd_qr_R(A.clone(), n)
        Y = _bwd_solve_rt_r(R, G)
        AY = _bwd_bmm(A, Y)
        RX = B.clone()
        _bwd_bmm(A, X, out=RX, alpha=-1.0, beta=1.0)
        gA = _bwd_bmm(RX, Y, trans_b=True)
        _bwd_bmm(AY, X, out=gA, alpha=-1.0, beta=1.0, trans_b=True)
        gB = AY
    else:
        if R is None:
            scratch = A.transpose(-1, -2).clone(memory_format=torch.contiguous_format)
            R = _bwd_qr_R(scratch, m)
        rhs = torch.empty((batch, m, k + n), dtype=dt, device=dev)
        _bwd_copy(B, rhs[..., :k])
        _bwd_copy(A, rhs[..., k:])
        WV = _bwd_solve_rt_r(R, rhs)
        W = WV[..., :k]
        V = WV[..., k:]
        K = _bwd_bmm(V, G)
        P = _bwd_bmm(W, G, trans_b=True)
        PA = _bwd_bmm(P, A, trans_b=True)
        gA = P.clone()
        _bwd_bmm(K, X, out=gA, alpha=-1.0, beta=1.0, trans_b=True)
        _bwd_bmm(PA, V, out=gA, alpha=-1.0, beta=1.0)
        gB = K
    return gA, gB


def _lstsq_plan(A, b):
    """(m, n, nrhs, vector_rhs, batch_shape) when the native path covers the
    call, else None. Mirrors the routing in `_linalg_lstsq_forward`."""
    if A.dtype not in _SUPPORTED_DTYPES or A.is_complex() or A.dim() < 2:
        return None
    if b.dim() < 1:
        return None
    m, n = A.shape[-2], A.shape[-1]
    dim_diff = A.dim() - b.dim()
    if dim_diff == 1 and tuple(b.shape) == tuple(A.shape[:-1]):
        vector_rhs = True
    elif dim_diff == 0:
        vector_rhs = False
    else:
        return None
    b2 = b.unsqueeze(-1) if vector_rhs else b
    if b2.shape[-2] != m:
        return None
    try:
        batch_shape = torch.broadcast_shapes(A.shape[:-2], b2.shape[:-2])
    except RuntimeError:
        return None
    return m, n, b2.shape[-1], vector_rhs, batch_shape


def _unbroadcast(grad, shape, matrix_ndim):
    """Sum a broadcast gradient back to `shape` (batch dims only)."""
    if tuple(grad.shape) == tuple(shape):
        return grad
    return sum_to_size(grad, shape)


@libentry()
@triton.jit
def _bwd_residual_grad_kernel(
    RES,
    GRAD,
    OUT,
    PREV,
    COUNT,
    NRHS: tl.constexpr,
    HAS_PREV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < COUNT
    values = tl.load(RES + offsets, mask=mask, other=0.0)
    weights = tl.load(
        GRAD + (offsets // NRHS[0]) * NRHS[1] + offsets % NRHS[1], mask=mask, other=0.0
    )
    contribution = 2.0 * values * weights
    tl.store(OUT + offsets, contribution, mask=mask)
    if HAS_PREV:
        previous = tl.load(PREV + offsets, mask=mask, other=0.0)
        tl.store(PREV + offsets, previous + contribution, mask=mask)


def _bwd_residual_vjp(A, B, X, grad_residuals, grad_A, grad_B):
    """Accumulate the VJP of the least-squares squared residuals."""
    residual = B.clone()
    _bwd_bmm(A, X, out=residual, alpha=-1.0, beta=1.0)
    weights = grad_residuals.reshape(A.shape[0], B.shape[-1]).contiguous()
    residual_grad = torch.empty_like(residual)
    block = 256
    _bwd_residual_grad_kernel[(triton.cdiv(residual.numel(), block),)](
        residual,
        weights,
        residual_grad,
        grad_B if grad_B is not None else residual_grad,
        residual.numel(),
        (B.shape[-2] * B.shape[-1], B.shape[-1]),
        grad_B is not None,
        block,
    )
    grad_A = _bwd_bmm(
        residual_grad,
        X,
        out=grad_A,
        alpha=-1.0,
        beta=1.0 if grad_A is not None else 0.0,
        trans_b=True,
    )
    if grad_B is None:
        grad_B = residual_grad
    return grad_A, grad_B


def linalg_lstsq_backward(
    grad_solution,
    A,
    b,
    solution,
    R=None,
    *,
    needs_input_grad=(True, True),
    grad_residuals=None,
    input_dtype=None,
    _plan=None,
):
    """Return gradients for the original least-squares inputs and their shapes."""
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_LSTSQ_BACKWARD")
    input_dtype = A.dtype if input_dtype is None else input_dtype
    if _plan is None:
        _plan = _lstsq_plan(A, b)
    if _plan is None:
        raise ValueError("Unsupported least-squares backward input shapes or dtype")
    if grad_solution is None and grad_residuals is None:
        return None, None
    m, n, nrhs, vector_rhs, batch_shape = _plan
    if m == 0 or n == 0 or nrhs == 0:
        return (
            torch.zeros_like(A, dtype=input_dtype),
            torch.zeros_like(b, dtype=input_dtype),
        )
    X = solution.unsqueeze(-1) if vector_rhs else solution
    b2 = b.unsqueeze(-1) if vector_rhs else b
    Af = A.expand(*batch_shape, m, n).reshape(-1, m, n).contiguous()
    Bf = b2.expand(*batch_shape, m, nrhs).reshape(-1, m, nrhs).contiguous()
    Xf = X.reshape(-1, n, nrhs).contiguous()
    gA, gB = None, None
    with torch_device_fn.device(A.device):
        if grad_solution is not None:
            G = grad_solution.to(A.dtype)
            G = G.unsqueeze(-1) if vector_rhs else G
            Gf = G.reshape(-1, n, nrhs).contiguous()
            gA, gB = _bwd_lstsq(Af, Bf, Xf, Gf, R)
        if grad_residuals is not None and m > n:
            gA, gB = _bwd_residual_vjp(Af, Bf, Xf, grad_residuals.to(A.dtype), gA, gB)
    if gA is None:
        return (
            torch.zeros_like(A, dtype=input_dtype) if needs_input_grad[0] else None,
            torch.zeros_like(b, dtype=input_dtype) if needs_input_grad[1] else None,
        )
    gA = _unbroadcast(gA.reshape(*batch_shape, m, n), A.shape, 2)
    gB = gB.reshape(*batch_shape, m, nrhs)
    if vector_rhs:
        gB = gB.squeeze(-1)
    gB = _unbroadcast(gB, b.shape, 1 if vector_rhs else 2)
    return (
        gA.to(input_dtype) if needs_input_grad[0] else None,
        gB.to(input_dtype) if needs_input_grad[1] else None,
    )


class _LinalgLstsq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, b, rcond, driver):
        compute_dtype = (
            torch.float64
            if A.dtype == torch.float32 and runtime.device.support_fp64
            else A.dtype
        )
        compute_A = A.to(compute_dtype)
        compute_b = b.to(compute_dtype)
        solution, residuals, rank, singular_values = _linalg_lstsq_forward(
            compute_A, compute_b, rcond, driver
        )
        ctx.set_materialize_grads(False)
        ctx.input_dtype = A.dtype
        ctx.plan = _lstsq_plan(compute_A, compute_b)
        m, n, nrhs, vector_rhs, batch_shape = ctx.plan
        R = torch.empty(0, device=A.device, dtype=compute_dtype)
        if m and n and nrhs:
            af = compute_A.expand(*batch_shape, m, n).reshape(-1, m, n).contiguous()
            scratch = (
                af.clone()
                if m >= n
                else af.mT.clone(memory_format=torch.contiguous_format)
            )
            with torch_device_fn.device(A.device):
                R = _bwd_qr_R(scratch, min(m, n))
        ctx.save_for_backward(compute_A, compute_b, solution, R)
        singular_values = singular_values.to(A.dtype)
        ctx.mark_non_differentiable(rank, singular_values)
        return (
            solution.to(A.dtype),
            residuals.to(A.dtype),
            rank,
            singular_values.to(A.dtype),
        )

    @staticmethod
    def backward(ctx, grad_solution, grad_residuals, grad_rank, grad_singular):
        A, b, solution, R = ctx.saved_tensors
        grad_A, grad_B = linalg_lstsq_backward(
            grad_solution,
            A,
            b,
            solution,
            R,
            needs_input_grad=ctx.needs_input_grad[:2],
            grad_residuals=grad_residuals,
            input_dtype=ctx.input_dtype,
            _plan=ctx.plan,
        )
        return grad_A, grad_B, None, None


def linalg_lstsq(A, b, rcond=None, driver=None):
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_LSTSQ")
    if (
        torch.is_grad_enabled()
        and (A.requires_grad or b.requires_grad)
        and driver in (None, "gels")
        and _lstsq_plan(A, b) is not None
    ):
        return _LinalgLstsq.apply(A, b, rcond, driver)
    return _linalg_lstsq_forward(A, b, rcond, driver)
