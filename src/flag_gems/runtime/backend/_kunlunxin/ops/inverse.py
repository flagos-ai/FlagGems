# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin backend override for ``inverse``.

Implements matrix inversion with a partial-pivoted Gauss-Jordan elimination on
an augmented ``[A | I]`` system, one program per matrix.  The generic kernel
(``flag_gems/ops/inverse.py``) is not used on this backend; this kernel follows
the proven ``linalg_det._det_elim_kernel`` pattern instead:

* the working tile lives in a global-memory workspace (padded to
  ``ROWS x LDA`` lanes), double-buffered across elimination steps so no
  iteration reads the buffer it writes;
* rows/columns are plain 1-D strided vector loads (``row * LDA + col``), never
  ``tl.gather``;
* the pivot search is a masked 1-D ``tl.max``/``tl.min`` over ``LDA`` lanes and
  picks the smallest row attaining the maximum (matching LAPACK
  first-strict-maximum order);
* the inverse accumulator ``X`` is updated by the exact same row operations
  (swap / normalise / eliminate) with the factors taken from ``A``.

For ``n <= 32`` the whole elimination runs in a single launch (``BLK == TOT``,
one tile chunk), with a ``tl.debug_barrier()`` after each step to order the
double-buffered workspace updates.  The per-step divisions are hoisted to one
scalar reciprocal, and singularity is read from the final reduced diagonal
instead of a scalar loop-carried flag (keeping the hot loop free of
scalar-carried state).  Larger matrices keep the host-driven per-column
launches, where the extra launch latency is negligible relative to the tile
work.
"""

import logging

import torch
import triton
import triton.language as tl
from torch.linalg import LinAlgError

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MIN_LDA = 64
_MAX_BLK = 4096
# The single-launch elimination is exact only when the per-iteration tile is at
# least 1024 lanes (smaller tiles get store->load reordered); small n is padded
# up to this many lanes.
_ELIM_MIN_TOT = 1024


def _plan_inv(n):
    rows = triton.next_power_of_2(n)
    if n <= 32:
        if n <= 8:
            # Keep the small-n tile at least 1024 lanes; narrower single-launch
            # tiles are slower.
            lda = max(_MIN_LDA, rows)
            while rows * lda < _ELIM_MIN_TOT:
                lda *= 2
            tot = rows * lda
        else:
            # 9..16 -> 16x32 (512 lanes); 17..32 -> 32x32 (1024 lanes).
            lda = 32
            tot = rows * lda
        return rows, lda, tot, tot, 1
    if n >= 16 and n % 8 == 0 and n * n <= _MAX_BLK:
        lda = n
    else:
        lda = max(_MIN_LDA, rows)
    tot = rows * lda
    while tot < _ELIM_MIN_TOT:
        lda *= 2
        tot = rows * lda
    blk = min(_MAX_BLK, tot)
    return rows, lda, tot, blk, tot // blk


@libentry()
@triton.jit
def _inv_pack_kernel(
    A,
    W,
    X,
    N,
    LDA: tl.constexpr,
    TOT: tl.constexpr,
    BLK: tl.constexpr,
):
    """Scatter contiguous (batch, N, N) into padded (batch, ROWS, LDA) and
    initialise the inverse accumulator to the padded identity."""
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    e = blk * BLK + tl.arange(0, BLK)
    row = e // LDA
    col = e % LDA
    live = (row < N) & (col < N)
    idx = tl.where(live, row * N + col, 0)
    val = tl.load(A + b * N * N + idx)
    tl.store(W + b * TOT + e, tl.where(live, val, 0.0))
    tl.store(X + b * TOT + e, tl.where(live & (row == col), 1.0, 0.0))


@libentry()
@triton.jit
def _inv_unpack_kernel(
    X,
    OUT,
    N,
    LDA: tl.constexpr,
    TOT: tl.constexpr,
    BLK: tl.constexpr,
):
    """Copy the top-left N x N block of the padded inverse back to the
    contiguous output."""
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    e = blk * BLK + tl.arange(0, BLK)
    mask = e < N * N
    row = e // N
    col = e % N
    # Masked-out lanes address past the N x N block (N*N can be far below
    # TOT when small n is padded up to LDA); clamp their source/destination
    # indices to 0 before addressing.
    src_idx = tl.where(mask, row * LDA + col, 0)
    dst_idx = tl.where(mask, e, 0)
    xval = tl.load(X + b * TOT + src_idx, mask=mask, other=0.0)
    tl.store(OUT + b * N * N + dst_idx, xval, mask=mask)


@libentry()
@triton.jit
def _inv_pivot_scan_kernel(
    W,
    PR,
    AP,
    AK,
    SING,
    N,
    K,
    LDA: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Pivot search for one matrix (one program per matrix).

    The pivot row and signed pivot values are written to side buffers so the
    chunked update kernel (launched across ``(batch, nblk)`` programs) can
    share them without recomputing a reduction per chunk.  The reduction runs
    over ``LDA`` lanes (the padded row stride) rather than ``ROWS``, matching
    the proven ``linalg_det._det_step_kernel`` layout.  The smallest row
    attaining ``tl.max`` is used (LAPACK first-strict-maximum order).
    """
    b = tl.program_id(0).to(tl.int64)
    base = b * (ROWS * LDA)
    ridx = tl.arange(0, LDA)
    # LDA exceeds ROWS once small n is padded up; clamp the load's row index so
    # the padding lanes read the last valid row instead of past the ROWS x LDA
    # buffer.
    sidx = tl.minimum(ridx, ROWS - 1)
    col_k_sp = tl.load(W + base + sidx * LDA + K)
    cand = tl.where((ridx >= K) & (ridx < N), tl.abs(col_k_sp), -1.0)
    best = tl.max(cand, axis=0)
    prow = tl.min(tl.where(cand == best, ridx, LDA), axis=0)
    apk = tl.sum(tl.where(ridx == prow, col_k_sp, 0.0), axis=0)
    akk = tl.sum(tl.where(ridx == K, col_k_sp, 0.0), axis=0)
    tl.store(PR + b, prow)
    tl.store(AP + b, apk)
    tl.store(AK + b, akk)
    # A zero pivot at any step means the matrix is singular (apk is the signed
    # pivot value W[prow, K]; it is exactly 0.0 once the column is exhausted).
    # OR it into the per-matrix flag so the host can raise LinAlgError instead
    # of returning an inf/NaN-filled inverse.
    tl.store(SING + b, tl.load(SING + b) | tl.where(apk == 0.0, 1, 0))


@libentry()
@triton.jit
def _inv_elim_step_kernel(
    SW,
    DW,
    SX,
    DX,
    PR,
    AP,
    AK,
    N,
    K,
    LDA: tl.constexpr,
    TOT: tl.constexpr,
    BLK: tl.constexpr,
):
    """One Gauss-Jordan elimination step for a chunk of one matrix.

    The caller launches one program per chunk per step (grid ``(batch, nblk)``)
    and ping-pongs two buffers across steps so a program never reads the buffer
    it writes.  The pivot values arrive through side buffers filled by
    ``_inv_pivot_scan_kernel`` instead of an in-kernel reduction; the swap /
    normalise / eliminate arithmetic is the partial-pivoted Gauss-Jordan
    elimination described in the module docstring.
    """
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    base = b * TOT
    e = blk * BLK + tl.arange(0, BLK)
    row = e // LDA
    col = e % LDA

    prow = tl.load(PR + b)
    apk = tl.load(AP + b)
    akk = tl.load(AK + b)
    safe = tl.where(apk == 0.0, 1.0, apk)

    w = tl.load(SW + base + e)
    row_k = tl.load(SW + base + K * LDA + col)
    row_p = tl.load(SW + base + prow * LDA + col)
    col_k = tl.load(SW + base + row * LDA + K)

    swapped = tl.where(row == K, row_p, tl.where(row == prow, row_k, w))
    lcol = tl.where(row == K, apk, tl.where(row == prow, akk, col_k))
    urow = row_p / safe
    mult = tl.where(row != K, lcol, 0.0)
    a_new = tl.where(row == K, urow, swapped - mult * urow)

    x = tl.load(SX + base + e)
    xrow_k = tl.load(SX + base + K * LDA + col)
    xrow_p = tl.load(SX + base + prow * LDA + col)
    xswapped = tl.where(row == K, xrow_p, tl.where(row == prow, xrow_k, x))
    xurow = xrow_p / safe
    x_new = tl.where(row == K, xurow, xswapped - mult * xurow)

    tl.store(DW + base + e, a_new)
    tl.store(DX + base + e, x_new)


@triton.jit
def _pivot_combine(va, sa, ra, aa, vb, sb, rb, ab):
    """Single-pass pivot reduction: (|v|, signed v, row, aux sum).

    Tie-breaks on the smallest row index (LAPACK first-strict-maximum order)
    and accumulates the ``row == k`` auxiliary value in the same pass.
    """
    take_a = (va > vb) | ((va == vb) & (ra < rb))
    return (
        tl.where(take_a, va, vb),
        tl.where(take_a, sa, sb),
        tl.where(take_a, ra, rb),
        aa + ab,
    )


@libentry()
@triton.jit
def _inv_gj_kernel(
    W0,
    W1,
    X0,
    X1,
    SING,
    N,
    LDA: tl.constexpr,
    ROWS: tl.constexpr,
    TOT: tl.constexpr,
    BLK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    base = b * TOT
    ridx = tl.arange(0, LDA)
    sidx = tl.minimum(ridx, ROWS - 1)
    e = tl.arange(0, BLK)
    row = e // LDA
    col = e % LDA

    for k in range(0, N):
        even = (k % 2) == 0
        src = tl.where(even, W0, W1)
        dst = tl.where(even, W1, W0)
        xsrc = tl.where(even, X0, X1)
        xdst = tl.where(even, X1, X0)

        col_k_sp = tl.load(src + base + sidx * LDA + k)
        elig = (ridx >= k) & (ridx < N)
        va = tl.where(elig, tl.abs(col_k_sp), -1.0)
        sa = tl.where(elig, col_k_sp, 0.0)
        ra = tl.where(elig, ridx, LDA)
        aa = tl.where(ridx == k, col_k_sp, 0.0)
        # One fused reduction yields the max pivot magnitude, its signed value,
        # the pivot row, and the k-th diagonal entry.
        _, apk, prow, akk = tl.reduce((va, sa, ra, aa), 0, _pivot_combine)
        safe = tl.where(apk == 0.0, 1.0, apk)
        inv_safe = 1.0 / safe

        w = tl.load(src + base + e)
        row_k = tl.load(src + base + k * LDA + col)
        row_p = tl.load(src + base + prow * LDA + col)
        col_k = tl.load(src + base + row * LDA + k)

        swapped = tl.where(row == k, row_p, tl.where(row == prow, row_k, w))
        lcol = tl.where(row == k, apk, tl.where(row == prow, akk, col_k))
        urow = row_p * inv_safe
        mult = tl.where(row != k, lcol, 0.0)
        a_new = tl.where(row == k, urow, swapped - mult * urow)

        x = tl.load(xsrc + base + e)
        xrow_k = tl.load(xsrc + base + k * LDA + col)
        xrow_p = tl.load(xsrc + base + prow * LDA + col)
        xswapped = tl.where(row == k, xrow_p, tl.where(row == prow, xrow_k, x))
        xurow = xrow_p * inv_safe
        x_new = tl.where(row == k, xurow, xswapped - mult * xurow)

        tl.store(dst + base + e, a_new)
        tl.store(xdst + base + e, x_new)
        tl.debug_barrier()

    # Detect a zero pivot from the final reduced matrix instead of carrying a
    # scalar flag through the loop; keeping the loop free of scalar-carried
    # state avoids a slowdown on batched inputs.  With partial pivoting, an
    # invertible matrix reduces to I (diagonal 1.0), while a singular step
    # leaves a zero diagonal entry.
    final_w = tl.where((N % 2) == 0, W0, W1)
    dr = tl.minimum(ridx, ROWS - 1)
    wdiag = tl.load(final_w + base + dr * LDA + dr)
    bad = tl.where((ridx < N) & (tl.abs(wdiag - 1.0) > 0.5), 1, 0)
    tl.store(SING + b, tl.max(bad, axis=0))


def _inverse_kernel_impl(A):
    n = A.shape[-1]
    batch = A.numel() // (n * n)

    if batch == 0:
        return torch.empty_like(A)

    # The kernels address each matrix as b * n * n, so a contiguous input can
    # be passed directly without reshaping.
    A_work = A if A.is_contiguous() else A.reshape(batch, n, n).contiguous()
    out_work = torch.empty(A.shape, dtype=A.dtype, device=A.device)

    rows, lda, tot, blk, nblk = _plan_inv(n)
    device = A.device
    if n <= 32:
        # Pack/unpack 512-lane tiles in four 128-lane chunks while the
        # single-launch elimination still uses the full tile.
        pack_blk = 128 if tot in (256, 512) else tot
        pack_nblk = tot // pack_blk
    else:
        pack_blk = blk
        pack_nblk = nblk

    w0 = torch.empty(batch * tot, dtype=A.dtype, device=device)
    w1 = torch.empty(batch * tot, dtype=A.dtype, device=device)
    x0 = torch.empty(batch * tot, dtype=A.dtype, device=device)
    x1 = torch.empty(batch * tot, dtype=A.dtype, device=device)

    with torch_device_fn.device(device):
        _inv_pack_kernel[(batch, pack_nblk)](
            A_work, w0, x0, n, LDA=lda, TOT=tot, BLK=pack_blk, num_warps=4
        )
        if n <= 32:
            # All n <= 32 plans have a single tile chunk (BLK == TOT <= 1024).
            sing = torch.empty(batch, dtype=torch.int32, device=device)
            _inv_gj_kernel[(batch,)](
                w0,
                w1,
                x0,
                x1,
                sing,
                n,
                LDA=lda,
                ROWS=rows,
                TOT=tot,
                BLK=blk,
                num_warps=4,
            )
        else:
            # Larger sizes use one pivot scan + one elimination step per
            # column, ping-ponging the double buffers on the host.
            prow = torch.empty(batch, dtype=torch.int32, device=device)
            apk = torch.empty(batch, dtype=A.dtype, device=device)
            akk = torch.empty(batch, dtype=A.dtype, device=device)
            sing = torch.zeros(batch, dtype=torch.int32, device=device)
            for k in range(n):
                if k % 2 == 0:
                    sw, dw, sx, dx = w0, w1, x0, x1
                else:
                    sw, dw, sx, dx = w1, w0, x1, x0
                _inv_pivot_scan_kernel[(batch,)](
                    sw, prow, apk, akk, sing, n, k, LDA=lda, ROWS=rows, num_warps=1
                )
                _inv_elim_step_kernel[(batch, nblk)](
                    sw,
                    dw,
                    sx,
                    dx,
                    prow,
                    apk,
                    akk,
                    n,
                    k,
                    LDA=lda,
                    TOT=tot,
                    BLK=blk,
                    num_warps=1,
                )
        # After the loop the result lives in the buffer written by the last
        # iteration (k = n - 1).  Even k writes to X1 (xdst = X1 for even k),
        # odd k writes to X0, so the final buffer is X0 when n is even
        # (last k = n - 1 is odd) and X1 when n is odd (last k is even).
        if n % 2 == 0:
            xfinal = x0
        else:
            xfinal = x1
        _inv_unpack_kernel[(batch, pack_nblk)](
            xfinal, out_work, n, LDA=lda, TOT=tot, BLK=pack_blk, num_warps=4
        )
        # A zero pivot at any step means at least one matrix is singular; raise
        # LinAlgError (matching torch.inverse) instead of returning inf/NaN.
        # The check is placed after the unpack launch so the single host sync
        # does not leave an idle gap in the middle of the kernel stream.
        singular = sing.item() if batch == 1 else sing.any().item()
        if singular:
            raise LinAlgError("inverse: the input matrix is singular")

    return out_work


def inverse(A):
    """Invert a square matrix (batched), equivalent to ``torch.inverse``."""
    logger.debug("GEMS_KUNLUNXIN INVERSE")

    assert A.dim() >= 2, "inverse: input must be at least 2D"
    assert A.shape[-1] == A.shape[-2], "inverse: input must be a square matrix"
    # The Kunlunxin kernel only implements the real dtypes; complex inputs are
    # rejected by the dtype assertion rather than claimed as supported.
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"inverse: unsupported dtype {A.dtype}"

    if A.numel() == 0:
        return torch.empty_like(A)

    return _inverse_kernel_impl(A)
