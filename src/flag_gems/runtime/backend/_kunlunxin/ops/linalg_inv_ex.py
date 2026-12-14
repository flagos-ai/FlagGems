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

"""Kunlunxin backend override for ``linalg_inv_ex``.

The generic ``_gj_inv_kernel`` keeps a ``BLOCK_N``-by``2*BLOCK_N`` augmented
register tile live across a serial pivot loop; the ``TritonXPULegalize`` MLIR
pipeline crashes on that shape/dependency combination on this backend.

Matrices with ``n <= _FAST_MAX_N`` take a single-launch fast path.
``_inv_ex_kernel`` mirrors the row-register Gauss-Jordan elimination that
``linalg_inv`` uses: the working matrix and the accumulated inverse are kept as
``n`` separate 1-D row registers (a Python tuple of ``n`` vectors of length
``BLOCK_N``) instead of a 2-D tile.  A 2-D tile that is both reduced and
updated in the same kernel miscompiles on this backend, whereas every
reduction here is a full reduce of a 1-D vector that is an elementwise
function of a register vector, which the core-tiling pass accepts.  The pivot
loop is fully unrolled, so the whole inverse costs one launch.  ``info`` is
recorded in-kernel: the first exactly-zero pivot at column ``k`` stores
``k + 1`` (LAPACK ordering), else 0.

The fully unrolled pivot loop exceeds this backend's per-kernel budget from
``n = 16`` on, and larger sizes cannot be placed at all, so the unrolled path
stops at ``_FAST_MAX_N``.  ``_inv_ex_rtloop`` keeps the identical row-register
arithmetic but drives the pivot loop with a runtime bound, so the body is
emitted once instead of ``n`` times; matrices with
``_FAST_MAX_N < n <= _RT_MAX_N`` take that path, still in one launch.

Larger matrices, and the fallback for shapes the fast paths do not cover,
reuse the two pieces that already ship on the backend:

* ``_linalg_lu_factor`` — the ``linalg_lu_factor`` override (pure Triton);
* ``linalg_lu_solve`` — the ``linalg_lu_solve`` override.

``A^-1`` is obtained by solving ``A X = I`` column by column, so no register
tile survives across the pivot loop.  ``info`` is recovered from the U diagonal
of the factors: a zero diagonal element at index ``k`` means the ``k``-th pivot
vanished, and ``info`` stores ``k + 1`` (LAPACK ordering) for the first such
index, else 0.
"""

import logging
from collections import namedtuple

import torch
import triton
import triton.language as tl
from torch.linalg import LinAlgError

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .linalg_lu_factor import _linalg_lu_factor
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)

LinalgInvExResult = namedtuple("LinalgInvExResult", ["inverse", "info"])

_IDENTITY_BLOCK = 1024
# The fully-unrolled row-register kernel exceeds this backend's per-kernel
# budget from n = 16 on (measured for BLOCK_N = 16, 32 and 64; n = 15 is
# exact) and larger sizes cannot be placed at all, so the unrolled path stops
# at 15.  Sizes 16..32 keep the same row-register arithmetic but drive the
# pivot loop with a runtime bound (``_inv_ex_rtloop``); beyond 32 the LU +
# solve path takes over.
_FAST_MAX_N = 15
_RT_MAX_N = 32


@libentry()
@triton.jit
def _inv_ex_kernel(Ap, Op, INFO, n: tl.constexpr, BN: tl.constexpr):
    """Single-launch pivoted Gauss-Jordan inverse of one matrix per program.

    ``Ap`` is a contiguous ``(batch, n, n)`` buffer; ``Op`` receives the
    inverse; ``INFO`` (int32, one element per matrix) receives ``k + 1`` for
    the first exactly-zero pivot at elimination step ``k``, else 0.
    """
    pid = tl.program_id(0)
    c = tl.arange(0, BN)
    cm = c < n
    abase = Ap + pid * (n * n)
    obase = Op + pid * (n * n)

    M = ()
    X = ()
    for i in tl.static_range(0, n):
        M = M + (tl.load(abase + i * n + c, mask=cm, other=0.0),)
        z = M[i] * 0.0
        X = X + (tl.where(c == i, z + 1.0, z),)

    info = None
    for k in tl.static_range(0, n):
        # column k of the working matrix, one scalar per row
        col = ()
        for i in tl.static_range(0, n):
            col = col + (tl.sum(tl.where(c == k, M[i], 0.0), axis=0),)

        # partial pivoting: largest magnitude among rows k..n-1, ties -> lowest
        best = tl.abs(col[k])
        p = float(k) + 0.0 * best
        for i in tl.static_range(k + 1, n):
            a = tl.abs(col[i])
            gt = a > best
            best = tl.where(gt, a, best)
            p = tl.where(gt, float(i), p)

        # pivot row, its inverse image and the pivot value, chosen before the swap
        pivrow = tl.where(p == 0, M[0], M[0] * 0.0)
        pivX = tl.where(p == 0, X[0], X[0] * 0.0)
        piv = tl.where(p == 0, col[0], col[0] * 0.0)
        for i in tl.static_range(1, n):
            pivrow = tl.where(p == i, M[i], pivrow)
            pivX = tl.where(p == i, X[i], pivX)
            piv = tl.where(p == i, col[i], piv)

        # first exactly-zero pivot -> info = k + 1 (LAPACK ordering)
        if info is None:
            info = tl.where(piv == 0.0, k + 1, 0)
        else:
            info = tl.where((piv == 0.0) & (info == 0), k + 1, info)

        # swap rows k and p (a no-op when p == k)
        rowk = M[k]
        rowkX = X[k]
        nM = ()
        nX = ()
        for i in tl.static_range(0, n):
            if i == k:
                nM = nM + (tl.where(p == k, rowk, pivrow),)
                nX = nX + (tl.where(p == k, rowkX, pivX),)
            else:
                nM = nM + (tl.where(p == i, rowk, M[i]),)
                nX = nX + (tl.where(p == i, rowkX, X[i]),)
        M = nM
        X = nX

        # normalise the pivot row; a zero pivot keeps finite values instead of
        # raising or producing non-terminating work on singular input
        rinv = 1.0 / tl.where(piv == 0.0, piv + 1.0, piv)
        rnk = pivrow * rinv
        rnXk = pivX * rinv
        nM = ()
        nX = ()
        for i in tl.static_range(0, n):
            if i == k:
                nM = nM + (rnk,)
                nX = nX + (rnXk,)
            else:
                # post-swap column-k entry of row i, from the pre-swap values
                m = tl.where(p == i, col[k], col[i])
                nM = nM + (M[i] - m * rnk,)
                nX = nX + (X[i] - m * rnXk,)
        M = nM
        X = nX

    for i in tl.static_range(0, n):
        tl.store(obase + i * n + c, X[i], mask=cm)
    tl.store(INFO + pid, info.to(tl.int32))


@libentry()
@triton.jit
def _inv_ex_rtloop(Ap, Op, INFO, nloop, n: tl.constexpr, BN: tl.constexpr):
    """Row-register Gauss-Jordan with a runtime pivot loop.

    The arithmetic is identical to ``_inv_ex_kernel``; only the pivot loop is
    a runtime ``for`` (``nloop`` is a runtime argument, so the compiler cannot
    unroll it), which keeps the emitted body O(n) instead of O(n**2) and lets
    ``n`` reach ``_RT_MAX_N`` inside the backend's kernel-size budget.
    """
    pid = tl.program_id(0)
    c = tl.arange(0, BN)
    cm = c < n
    abase = Ap + pid * (n * n)
    obase = Op + pid * (n * n)

    M = ()
    X = ()
    for i in tl.static_range(0, n):
        M = M + (tl.load(abase + i * n + c, mask=cm, other=0.0),)
        z = M[i] * 0.0
        X = X + (tl.where(c == i, z + 1.0, z),)

    info = 0.0
    for k in range(0, nloop):
        # column k of the working matrix, one scalar per row
        col = ()
        for i in tl.static_range(0, n):
            col = col + (tl.sum(tl.where(c == k, M[i], 0.0), axis=0),)

        # partial pivoting over rows k..n-1, ties -> lowest row
        best = tl.abs(col[0]) * 0.0 - 1.0
        p = k * 1.0
        for i in tl.static_range(0, n):
            a = tl.abs(col[i])
            ge = i >= k
            cand = tl.where(ge, a, -1.0)
            gt = cand > best
            best = tl.where(gt, cand, best)
            p = tl.where(gt & ge, float(i), p)

        # pivot row, its inverse image and the pivot value, chosen before swap
        pivrow = M[0] * 0.0
        pivX = X[0] * 0.0
        piv = col[0] * 0.0
        for i in tl.static_range(0, n):
            pivrow = tl.where(p == i, M[i], pivrow)
            pivX = tl.where(p == i, X[i], pivX)
            piv = tl.where(p == i, col[i], piv)

        # first exactly-zero pivot -> info = k + 1 (LAPACK ordering)
        info = tl.where((piv == 0.0) & (info == 0.0), (k + 1) * 1.0, info)

        # swap rows k and p (a no-op when p == k)
        rowk = M[0] * 0.0
        rowkX = X[0] * 0.0
        for i in tl.static_range(0, n):
            rowk = tl.where(k == i, M[i], rowk)
            rowkX = tl.where(k == i, X[i], rowkX)
        nM = ()
        nX = ()
        for i in tl.static_range(0, n):
            nM = nM + (tl.where(p == i, rowk, tl.where(k == i, pivrow, M[i])),)
            nX = nX + (tl.where(p == i, rowkX, tl.where(k == i, pivX, X[i])),)
        M = nM
        X = nX

        # normalise the pivot row; eliminate every other row
        rinv = 1.0 / tl.where(piv == 0.0, piv + 1.0, piv)
        rnk = pivrow * rinv
        rnXk = pivX * rinv
        colk = col[0] * 0.0
        for i in tl.static_range(0, n):
            colk = tl.where(k == i, col[i], colk)
        nM = ()
        nX = ()
        for i in tl.static_range(0, n):
            m = tl.where(p == i, colk, col[i])
            nM = nM + (tl.where(k == i, rnk, M[i] - m * rnk),)
            nX = nX + (tl.where(k == i, rnXk, X[i] - m * rnXk),)
        M = nM
        X = nX

    for i in tl.static_range(0, n):
        tl.store(obase + i * n + c, X[i], mask=cm)
    tl.store(INFO + pid, info.to(tl.int32))


@libentry()
@triton.jit
def _lu_diag_info_kernel(LU, INFO, n, BLOCK_N: tl.constexpr):
    """Report the first exactly-zero U(k, k) as ``k + 1`` (0 if none)."""
    b = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, BLOCK_N)
    valid = idx < n
    safe = tl.where(valid, idx, 0)
    base = LU + b * (n * n)
    vals = tl.load(base + safe * n + safe)
    diag = tl.where(valid, vals, 1.0)
    zero = valid & (diag == 0.0)
    pos = tl.min(tl.where(zero, idx, BLOCK_N), axis=0)
    info = tl.where(pos < BLOCK_N, pos + 1, 0)
    tl.store(INFO + b, info.to(tl.int32))


@libentry()
@triton.jit
def _lu_info_flag_kernel(INFO, FLAG, B, BLOCK_B: tl.constexpr):
    """Reduce the per-matrix info values to a single 0/1 flag on device."""
    offs = tl.arange(0, BLOCK_B)
    acc = 0
    for base in range(0, B, BLOCK_B):
        idx = base + offs
        valid = idx < B
        safe = tl.where(valid, idx, 0)
        vals = tl.load(INFO + safe)
        vals = tl.where(valid, vals, 0)
        acc = tl.maximum(acc, tl.max(tl.abs(vals), axis=0))
    tl.store(FLAG, (acc != 0).to(tl.int32))


@libentry()
@triton.jit
def _xpu_eye_kernel(RHS, n, total, BLOCK: tl.constexpr):
    """Fill a contiguous ``(batch, n, n)`` buffer with identity matrices."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = (offs // n) % n
    value = tl.where(offs % n == row, 1.0, 0.0)
    tl.store(RHS + offs, value.to(RHS.dtype.element_ty), mask=offs < total)


def _xpu_identity_rhs(n, batch, dtype, device):
    """Contiguous ``(batch, n, n)`` identity built on device.

    The inverse is the solution of ``A X = I``, so the RHS has to be
    materialised.  Building it directly as one contiguous buffer avoids both a
    separate ``torch.eye(...).expand(...)`` creation call and the copy that
    making it contiguous would otherwise cost.
    """
    rhs = torch.empty((batch, n, n), dtype=dtype, device=device)
    total = rhs.numel()
    with torch_device_fn.device(device):
        _xpu_eye_kernel[(triton.cdiv(total, _IDENTITY_BLOCK),)](
            rhs, n, total, BLOCK=_IDENTITY_BLOCK, num_warps=4
        )
    return rhs


def linalg_inv_ex(A, *, check_errors=False):
    logger.debug("GEMS_KUNLUNXIN LINALG_INV_EX")

    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    nn = n * n

    info = torch.empty(batch_shape, dtype=torch.int32, device=A.device)
    if nn == 0 or A.numel() == 0:
        return LinalgInvExResult(
            torch.empty(A.shape, dtype=A.dtype, device=A.device), info
        )
    batch = A.numel() // nn

    A_work = A.reshape(batch, n, n).contiguous()
    info_work = info.reshape(batch)

    if n <= _FAST_MAX_N:
        # one fully unrolled Gauss-Jordan launch for the whole batch
        inv_work = torch.empty((batch, n, n), dtype=A_work.dtype, device=A_work.device)
        bn = 8 if n <= 8 else triton.next_power_of_2(n)
        with torch_device_fn.device(A.device):
            _inv_ex_kernel[(batch,)](A_work, inv_work, info_work, n, bn, num_warps=1)
    elif n <= _RT_MAX_N:
        # same elimination, pivot loop left as a runtime loop
        inv_work = torch.empty((batch, n, n), dtype=A_work.dtype, device=A_work.device)
        bn = 8 if n <= 8 else triton.next_power_of_2(n)
        with torch_device_fn.device(A.device):
            _inv_ex_rtloop[(batch,)](A_work, inv_work, info_work, n, n, bn, num_warps=1)
    else:
        LU_work, piv_work = _linalg_lu_factor(A_work, True)

        # Solve A X = I; each RHS column of X is a column of A^-1.
        rhs = _xpu_identity_rhs(n, batch, A_work.dtype, A_work.device)
        with torch_device_fn.device(A.device):
            inv_work = linalg_lu_solve(LU_work, piv_work, rhs)
            _lu_diag_info_kernel[(batch,)](
                LU_work,
                info_work,
                n,
                BLOCK_N=max(1, triton.next_power_of_2(n)),
                num_warps=1,
            )

    if check_errors:
        flag = torch.empty(1, dtype=torch.int32, device=A.device)
        block_b = max(1, triton.next_power_of_2(min(batch, 1024)))
        with torch_device_fn.device(A.device):
            _lu_info_flag_kernel[(1,)](info_work, flag, batch, block_b)
        if flag.item() != 0:
            raise LinAlgError(
                "torch.linalg.inv_ex: The diagonal element of the LU "
                "decomposition is zero."
            )

    return LinalgInvExResult(inv_work.reshape(A.shape), info)


__all__ = ["linalg_inv_ex"]
