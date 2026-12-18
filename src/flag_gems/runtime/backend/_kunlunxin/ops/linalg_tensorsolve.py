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

"""Kunlunxin backend override for ``linalg_tensorsolve``.

The generic implementation keeps the ``P x P`` system in a register tile and
extracts the pivot column / pivot row with 2-D ``tl.sum`` reductions.  On
XTriton that kernel does not legalise: a vector derived from a 2-D
``tt.reduce`` cannot take part in any later elementwise/compare op (the
``TritonXPULegalize`` pass aborts with a misleading ``arith.cmpi`` type error
located on the load mask), and a 2-D ``axis=0`` reduction is rejected
outright.  Register-level transposes (``tl.trans`` is a no-op) and gathers
(``tt.gather`` is illegal) leave no way to keep this structure on XPU.

This override follows the elimination pattern already proven in this backend
(``linalg_det._det_elim_kernel`` / ``_linalg_solve_ex_gj._gj_elim_kernel``):

* the system is packed into one flat row-major ``ROWS x LDA`` GM tile where
  column ``P`` carries the right-hand side (``[A | b]``) and the padding block
  is the identity, so padded unknowns decouple;
* the pivot column and the pivot row are read back with plain 1-D strided
  loads and the pivot pick uses only 1-D full reductions (``tl.max``,
  ``tl.min`` over the lane index, ``tl.sum``) - the only reduction form that
  legalises here;
* a single program runs the whole partial-pivoted Gauss-Jordan chain with a
  runtime loop over ``k``; the workspace is double buffered so no iteration
  reads the buffer it writes (the documented in-kernel store->load
  reordering cannot surface);
* because rows are swapped physically, after the full reduction the left
  block is the identity and the RHS column already holds the solution in
  natural order - no deferred-pivot bookkeeping is needed.

The elimination runs in the input's own floating-point type (fp64 systems are
factorised in fp64); narrower inputs are widened to fp32, which keeps the
pivot divisions meaningful.  ``LDA``/``TOT`` are padded so every iteration
works on >= 1024 lanes, the measured reproducibility floor of this pattern.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MIN_LDA = 64
_ELIM_MIN_TOT = 1024


def _plan(P):
    """Padded layout of the augmented ``[A | b]`` tile.

    Column ``P`` holds the right-hand side, so the row stride must exceed
    ``P``; ``ROWS x LDA`` is then grown to the 1024-lane reproducibility floor
    of the double-buffered single-launch elimination.  ``OUTN`` is the widened
    output lane count (``tl.arange`` is rounded up to 64 lanes on this
    backend; the store clamps the extra lanes onto output lane ``P - 1``).
    """
    rows = triton.next_power_of_2(P)
    lda = max(_MIN_LDA, triton.next_power_of_2(P + 1), rows)
    while rows * lda < _ELIM_MIN_TOT:
        lda *= 2
    outn = max(64, triton.next_power_of_2(P))
    return rows, lda, rows * lda, outn


@triton.jit
def _ts_pack_kernel(
    A_ptr,  # *f32/*f64  (P rows x P cols, row-major) or strided gather
    B_ptr,  # *f32/*f64  (P,)
    W,  # *ACC       (ROWS x LDA augmented workspace, zero-padded identity)
    ROW_ptr,  # *i32  row offsets (only when STRIDED)
    COL_ptr,  # *i32  col offsets (only when STRIDED)
    P,  # i32        runtime system size
    ROWS: tl.constexpr,
    LDA: tl.constexpr,
    TOT: tl.constexpr,
    STRIDED: tl.constexpr,
):
    e = tl.arange(0, TOT)
    row = e // LDA
    col = e % LDA
    live = (row < P) & (col < P)
    # Clamp before the load: the address is computed before any mask applies,
    # so every lane must stay inside the source buffers.
    rowc = tl.minimum(row, P - 1)
    colc = tl.minimum(col, P - 1)
    if STRIDED:
        ro = tl.load(ROW_ptr + rowc)
        co = tl.load(COL_ptr + colc)
        src = ro + co
    else:
        src = rowc * P + colc
    av = tl.load(A_ptr + src).to(W.dtype.element_ty)
    bv = tl.load(B_ptr + rowc).to(W.dtype.element_ty)
    ident = tl.where(row == col, 1.0, 0.0).to(W.dtype.element_ty)
    val = tl.where(live, av, ident)
    # Column P is the right-hand side; columns above P keep the identity so
    # the padded unknowns decouple.
    val = tl.where(col < P, val, tl.where(col == P, tl.where(row < P, bv, 0.0), ident))
    tl.store(W + e, val)


@triton.jit
def _ts_elim_kernel(
    W0,  # *ACC  workspace, seeded by the pack kernel
    W1,  # *ACC  second buffer (uninitialised)
    WOUT,  # *ACC  whichever of W0/W1 the last iteration writes
    P,  # i32
    ROWS: tl.constexpr,
    LDA: tl.constexpr,
    TOT: tl.constexpr,
):
    e = tl.arange(0, TOT)
    row = e // LDA
    col = e % LDA
    ridx = tl.arange(0, LDA)
    rclamp = tl.minimum(ridx, ROWS - 1)
    for k in range(0, P):
        is_even = (k % 2) == 0
        src = tl.where(is_even, W0, W1)
        dst = tl.where(is_even, W1, W0)
        # --- pivot pick: 1-D strided column load + 1-D full reductions ----
        col_k_sp = tl.load(src + rclamp * LDA + k)
        cand = tl.where((ridx >= k) & (ridx < P), tl.abs(col_k_sp), -1.0)
        best = tl.max(cand, axis=0)
        # Smallest row attaining the maximum (LAPACK first-strict-maximum
        # order; ``tl.argmax`` is unreliable on this backend).
        prow = tl.min(tl.where(cand == best, ridx, LDA), axis=0)
        akk = tl.sum(tl.where(ridx == k, col_k_sp, 0.0), axis=0)
        apk = tl.sum(tl.where(ridx == prow, col_k_sp, 0.0), axis=0)
        safe = tl.where(apk == 0.0, 1.0, apk)
        # --- swap k <-> prow, normalise row k, eliminate column k ----------
        w = tl.load(src + e)
        row_k = tl.load(src + k * LDA + col)
        row_p = tl.load(src + prow * LDA + col)
        col_k = tl.load(src + row * LDA + k)
        swapped = tl.where(row == k, row_p, tl.where(row == prow, row_k, w))
        lcol = tl.where(row == k, apk, tl.where(row == prow, akk, col_k))
        urow = row_p / safe
        mult = tl.where(row != k, lcol, 0.0)
        tl.store(dst + e, tl.where(row == k, urow, swapped - mult * urow))


@triton.jit
def _ts_unpack_kernel(
    WOUT,  # *ACC
    O_ptr,  # output vector (P,)
    P,  # i32
    OUTN: tl.constexpr,
    LDA: tl.constexpr,
):
    # ``tl.arange`` is widened to >= 64 lanes on this backend, so the extra
    # lanes are clamped onto output lane P-1 and rewrite it with the same
    # value: a computed per-lane masked store (one live lane per output row)
    # is silently dropped here, while this clamped unmasked form is honoured.
    oi = tl.arange(0, OUTN)
    oic = tl.minimum(oi, P - 1)
    xv = tl.load(WOUT + oic * LDA + P)
    tl.store(O_ptr + oic, xv.to(O_ptr.dtype.element_ty))


@triton.jit
def _ts_1x1_kernel(
    A_ptr,  # *f32/*f64  (1 x 1)
    B_ptr,  # *f32/*f64  (1,)
    O_ptr,  # *f32/*f64  (1,)
    BLK: tl.constexpr,
):
    # A 1 x 1 system is a single divide; the multi-launch elimination would
    # pay three launch floors for it.  Element (0, 0) is at offset 0 for any
    # stride pattern, so the strided path needs no special addressing.  The
    # masked contiguous vector access (one live lane) is the fast memory path
    # on this backend: scalar or clamped-address loads/stores cost ~+9 us.
    i = tl.arange(0, BLK)
    m = i < 1
    a = tl.load(A_ptr + i, mask=m, other=0.0)
    b = tl.load(B_ptr + i, mask=m, other=0.0)
    tl.store(O_ptr + i, (b / a).to(O_ptr.dtype.element_ty), mask=m)


def linalg_tensorsolve(self, other, dims=None):
    # ``aten::linalg_tensorsolve(Tensor self, Tensor other, int[]? dims=None)``
    logger.debug("GEMS_KUNLUNXIN LINALG_TENSORSOLVE")
    A = self
    B = other
    a = A.dim()
    bn = B.dim()

    # ---- resolve `dims` -------------------------------------------------
    if dims is None:
        perm = list(range(a))
    else:
        if isinstance(dims, torch.Tensor):
            raw = dims.reshape(-1).tolist()
        else:
            raw = list(dims)
        # ``% a`` alone would silently wrap an out-of-range dim onto a valid
        # one and solve a different system; ATen raises instead.  Duplicates
        # are rejected for the same reason: the permutation would drop an axis.
        dl = []
        for d in raw:
            d = int(d)
            if d < -a or d >= a:
                raise IndexError(
                    "Dimension out of range (expected to be in range of "
                    "[%d, %d], but got %d)" % (-a, a - 1, d)
                )
            d = d % a
            if d in dl:
                raise RuntimeError(
                    "linalg.tensorsolve: dims must not contain duplicates, "
                    "but dimension %d appears more than once" % d
                )
            dl.append(d)
        rest = [d for d in range(a) if d not in dl]
        perm = rest + dl

    Ap = A if perm == list(range(a)) else A.permute(perm)

    lead_shape = Ap.shape[:bn]
    tail_shape = Ap.shape[bn:]
    P = 1
    for s in tail_shape:
        P *= int(s)
    nlead = 1
    for s in lead_shape:
        nlead *= int(s)

    out = torch.empty(tuple(tail_shape), dtype=B.dtype, device=A.device)
    if P == 0 or nlead == 0:
        return out
    if P != nlead or P != B.numel():
        raise RuntimeError("linalg_tensorsolve: non square / mismatching system")
    if A.is_complex() or B.is_complex():
        # The register-free elimination has no complex path; ATen raises a
        # backend error for unsupported dtypes as well.
        raise RuntimeError(
            "linalg_tensorsolve: complex inputs are not supported on this backend"
        )

    Bflat = B.reshape(-1)

    if P == 1:
        # Single divide; a dedicated launch keeps this smallest system at the
        # one-launch floor instead of three.
        _ts_1x1_kernel[(1,)](Ap, Bflat, out, BLK=64, num_warps=1)
        return out

    rows, lda, tot, outn = _plan(P)

    # Eliminate in the input's own precision: narrowing an fp64 system to fp32
    # costs ~1e-5 relative error, far past what fp64 tolerance allows. Narrower
    # inputs are widened so the pivot divisions stay meaningful.
    acc = torch.float64 if A.dtype == torch.float64 else torch.float32
    w0 = torch.empty(tot, dtype=acc, device=A.device)
    w1 = torch.empty(tot, dtype=acc, device=A.device)

    if Ap.is_contiguous():
        _ts_pack_kernel[(1,)](
            Ap,
            Bflat,
            w0,
            Bflat,
            Bflat,
            P,
            ROWS=rows,
            LDA=lda,
            TOT=tot,
            STRIDED=False,
            num_warps=1,
        )
    else:
        # Separable addressing: addr(i, j) = row_off[i] + col_off[j]
        lstrides = Ap.stride()

        def _offsets(count, shape, strides):
            # ``count`` enumerates row-major flat indices, where the LAST axis
            # varies fastest, so the mixed-radix decomposition has to consume
            # the axes back to front.  Walking them front to back instead
            # treats the first axis as fastest and silently reads a
            # transposed system whenever the lead or tail spans more than one
            # axis of unequal size.
            out_off = []
            for flat in range(count):
                off = 0
                rem = flat
                for s, st in zip(reversed(shape), reversed(strides)):
                    off += (rem % int(s)) * int(st)
                    rem //= int(s)
                out_off.append(off)
            return out_off

        row = _offsets(nlead, lead_shape, lstrides[:bn])
        col = _offsets(P, tail_shape, lstrides[bn:])
        row_t = torch.tensor(row, dtype=torch.int32, device=A.device)
        col_t = torch.tensor(col, dtype=torch.int32, device=A.device)
        _ts_pack_kernel[(1,)](
            Ap,
            Bflat,
            w0,
            row_t,
            col_t,
            P,
            ROWS=rows,
            LDA=lda,
            TOT=tot,
            STRIDED=True,
            num_warps=1,
        )

    # Iteration k = 0 is even and writes W1, so the last writer of an odd
    # system is W1 and of an even system W0.
    wout = w1 if P % 2 == 1 else w0
    _ts_elim_kernel[(1,)](
        w0,
        w1,
        wout,
        P,
        ROWS=rows,
        LDA=lda,
        TOT=tot,
        num_warps=1,
    )
    _ts_unpack_kernel[(1,)](wout, out, P, OUTN=outn, LDA=lda, num_warps=1)
    return out


__all__ = ["linalg_tensorsolve"]
