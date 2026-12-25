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

"""Kunlunxin (P800) specialization of ``aten::_spsolve``.

The generic implementation densifies the CSR operand with a Triton scatter
kernel and then calls the generic Triton ``linalg_solve`` kernel.  On this
backend that kernel is not usable: its scalar, data-dependent pivot control
flow is miscompiled, so the solve returns NaN (every accuracy case failed with
``Greatest absolute difference: nan``) and some autotune configurations abort
``TritonXPUUnrollControl`` with ``operand #0 does not dominate this use``.

Every dense-linear-algebra primitive this backend exposes (``linalg_solve``,
``linalg_lu_factor(_ex)``, ``linalg_lu_solve``, ``solve_triangular``) is a host
fallback -- their results are bitwise identical to CPU LAPACK and they emit
``*_fallback_cpu``/``_to_cpu`` dispatcher events -- so delegating the solve to
them would move the matrix and the right-hand side off the device.  This
specialization therefore performs the whole solve with Triton kernels on the
device and never transfers the system to the host:

* the CSR matrix is densified on device into a padded, column-major fp32
  workspace (the fp16/bf16 -> fp32 cast is folded into the scatter store);
* the system is solved by partial-pivoted Gauss-Jordan elimination on the
  augmented matrix ``[A | b]``: the right-hand side occupies one extra
  workspace column, so the same flat kernel transforms it and the matrix
  together.  Each pivot is one straight-line kernel pair: a one-program pivot
  scan followed by a chunked rank-1 update of the double-buffered workspace.
  Splitting the step into two launches is deliberate: on this backend any
  in-kernel loop (``range``, ``tl.static_range``) is compiled into
  pathologically slow code, while a straight-line kernel is cheap.  Column-
  major storage makes the pivot column contiguous; the row broadcasts are
  piecewise constant per column.
* every reduction runs over ``LDA >= 64`` lanes: this backend miscompiles a
  ``tl.max``/``tl.min`` over a small (4..16 lane) tile into an illegal memory
  access, so the padded layout keeps the reduction width at 64 or more.
* after ``n`` steps the matrix block is the identity, so the augmented column
  is the solution.  No backward substitution pass is needed.

The aten contract (CSR layout, square 2-D matrix, ``left=True``, 1-D RHS,
matching sizes and devices, clean ``RuntimeError``s) and the fp16/bf16 -> fp32
working precision are unchanged.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# CSR scatter launch parameters (one program per row).
_CSR_SCATTER_BLOCK = 128
_CSR_SCATTER_WARPS = 4
# Working-tile width of the elimination update kernels.
_UPDATE_BLOCK = 16384
# Minimum row stride: reductions over fewer lanes are miscompiled.
_MIN_LDA = 64


@libentry()
@triton.jit
def _csr_to_dense_cm_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    n_rows,
    n_cols,
    LDA: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter one CSR row into a column-major, pre-zeroed dense buffer.

    ``dense[col * LDA + row]`` is written with the fp32 working dtype cast
    folded into the store.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return

    start = tl.load(crow_ptr + row).to(tl.int64)
    end = tl.load(crow_ptr + row + 1).to(tl.int64)
    row64 = row.to(tl.int64)

    for blk in range(start, end, BLOCK_SIZE):
        offs = blk + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        cols = tl.load(col_ptr + offs, mask=mask, other=0).to(tl.int64)
        vals = tl.load(val_ptr + offs, mask=mask, other=0.0)
        # KLX can drop entry zero with a combined scatter mask. Redirect
        # invalid columns to the allocated RHS slot, overwritten before solve.
        valid = (cols >= 0) & (cols < n_cols)
        safe_cols = tl.where(valid, cols, LDA)
        tl.store(
            dense_ptr + safe_cols * LDA + row64,
            vals.to(dense_ptr.dtype.element_ty),
            mask=mask,
        )


@libentry()
@triton.jit
def _spsolve_pivot_kernel(
    SRC,
    PR,
    AP,
    AK,
    N,
    K,
    LDA: tl.constexpr,
):
    """One pivot scan over column ``K`` of the column-major workspace.

    Returns the first row attaining ``max |A[k:n, k]|`` (LAPACK order) and the
    signed pivot / current diagonal values.  The reduction runs over the full
    padded ``LDA`` lanes (padding rows are zero) to stay on the compiler path
    that is not miscompiled.
    """
    ridx = tl.arange(0, LDA)
    colv = tl.load(SRC + K * LDA + ridx)
    cand = tl.where((ridx >= K) & (ridx < N), tl.abs(colv), -1.0)
    best = tl.max(cand, axis=0)
    prow = tl.min(tl.where(cand == best, ridx, LDA), axis=0)
    apk = tl.sum(tl.where(ridx == prow, colv, 0.0), axis=0)
    akk = tl.sum(tl.where(ridx == K, colv, 0.0), axis=0)
    tl.store(PR, prow)
    tl.store(AP, apk)
    tl.store(AK, akk)


@libentry()
@triton.jit
def _spsolve_update_kernel(
    SRC,
    DST,
    PR,
    AP,
    AK,
    N,
    K,
    LDA: tl.constexpr,
    BLK: tl.constexpr,
    TOT: tl.constexpr,
):
    """One Gauss-Jordan elimination step over a chunk of the workspace.

    Rows K and PR are swapped, row K is normalised by the pivot, and every
    other row is eliminated against it.  The last workspace column is the
    augmented right-hand side, so it receives the same row operations and
    the final column is the solution.  Masked lanes clamp their gather
    addresses: this compiler evaluates addresses before applying the mask.
    """
    pid = tl.program_id(0)
    prow = tl.load(PR)
    apk = tl.load(AP)
    akk = tl.load(AK)
    safe = tl.where(apk == 0.0, 1.0, apk)

    e = pid * BLK + tl.arange(0, BLK)
    inb = e < TOT
    col = tl.where(inb, e // LDA, 0)
    row = e % LDA

    w = tl.load(SRC + e, mask=inb, other=0.0)
    row_k = tl.load(SRC + col * LDA + K, mask=inb, other=0.0)
    row_p = tl.load(SRC + col * LDA + prow, mask=inb, other=0.0)
    col_k = tl.load(SRC + K * LDA + row, mask=inb, other=0.0)

    swapped = tl.where(row == K, row_p, tl.where(row == prow, row_k, w))
    lcol = tl.where(row == K, apk, tl.where(row == prow, akk, col_k))
    # Row K is normalised by the pivot (urow), so the elimination
    # multiplier for the other rows is the already scaled ``lcol``.
    urow = row_p / safe
    mult = tl.where(row != K, lcol, 0.0)
    tl.store(DST + e, tl.where(row == K, urow, swapped - mult * urow), mask=inb)


def _plan(n):
    """Padded column-major layout for an ``n x n`` system.

    ``LDA = max(64, next_pow2(n))`` is the row stride and the width of the
    pivot reduction.  The workspace has ``LDA + 1`` columns: columns
    ``0..n-1`` hold the matrix (the rest is zero padding) and column ``LDA``
    holds the augmented right-hand side, so the elimination applies to both
    with the same flat kernel and no separate RHS vector is needed.
    """
    lda = max(_MIN_LDA, triton.next_power_of_2(n))
    tot = (lda + 1) * lda
    blk = min(_UPDATE_BLOCK, tot)
    nblk = (tot + blk - 1) // blk
    return lda, tot, blk, nblk


def _csr_to_dense_cm(A, lda, tot):
    """Densify a square CSR matrix into a column-major fp32 buffer."""
    n_rows, n_cols = A.shape
    crow = A.crow_indices().contiguous()
    col = A.col_indices().contiguous()
    val = A.values().contiguous()

    dense = torch.zeros((tot,), dtype=torch.float32, device=A.device)
    if n_rows == 0 or val.numel() == 0:
        return dense

    with torch_device_fn.device(A.device):
        _csr_to_dense_cm_kernel[(n_rows,)](
            crow,
            col,
            val,
            dense,
            n_rows,
            n_cols,
            LDA=lda,
            BLOCK_SIZE=_CSR_SCATTER_BLOCK,
            num_warps=_CSR_SCATTER_WARPS,
        )
    return dense


def _solve_device(A, CSR_B, n):
    """Solve ``A @ X = B`` for a CSR ``A`` with device kernels only."""
    lda, tot, blk, nblk = _plan(n)

    w0 = _csr_to_dense_cm(A, lda, tot)
    # Augmented right-hand side: column ``lda`` of the column-major workspace.
    w0.view(lda + 1, lda)[lda, :n].copy_(CSR_B)
    w1 = torch.empty_like(w0)

    pr = torch.empty((1,), dtype=torch.int32, device=CSR_B.device)
    ap = torch.empty((1,), dtype=torch.float32, device=CSR_B.device)
    ak = torch.empty((1,), dtype=torch.float32, device=CSR_B.device)

    src, dst = w0, w1
    with torch_device_fn.device(CSR_B.device):
        for k in range(n):
            _spsolve_pivot_kernel[(1,)](src, pr, ap, ak, n, k, LDA=lda, num_warps=1)
            _spsolve_update_kernel[(nblk,)](
                src,
                dst,
                pr,
                ap,
                ak,
                n,
                k,
                LDA=lda,
                BLK=blk,
                TOT=tot,
                num_warps=4,
            )
            src, dst = dst, src
    # After the final swap ``src`` holds the last written buffer; the solution
    # is the augmented column there.
    return src.view(lda + 1, lda)[lda, :n]


def spsolve(A, B, *, left=True):
    """
    Solve the sparse linear system ``A @ X = B`` for a CSR matrix ``A``.

    Mirrors ``torch.ops.aten._spsolve``: only a 1-D right-hand side and
    ``left=True`` are supported, matching the native Sparse CSR backend's
    contract. The sparse operand is densified on device with a Triton scatter
    kernel and the system is solved on device with partial-pivoted
    Gauss-Jordan Triton kernels.

    Args:
        A: Sparse CSR tensor of shape (n, n).
        B: Dense right-hand side vector of shape (n,).
        left: Must be True; ``X @ A = B`` is not supported.

    Returns:
        The dense solution vector ``X`` of shape (n,).
    """
    logger.debug("GEMS_KUNLUNXIN SPSOLVE")

    if A.layout != torch.sparse_csr:
        raise RuntimeError(
            f"spsolve: expected A to have sparse_csr layout, but got {A.layout}"
        )
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise RuntimeError(
            f"spsolve: expected A to be a square 2-D matrix, but got shape {tuple(A.shape)}"
        )
    if not left:
        raise RuntimeError("spsolve: only left=True is supported")
    if B.dim() != 1:
        raise RuntimeError(
            f"spsolve: expected B to be a 1-D tensor, but got shape {tuple(B.shape)}"
        )
    if B.size(0) != A.size(0):
        raise RuntimeError(
            f"spsolve: linear system size mismatch: A is {tuple(A.shape)}, "
            f"B is {tuple(B.shape)}"
        )
    if B.device != A.device:
        raise RuntimeError(
            f"spsolve: expected A and B to be on the same device, "
            f"but got A on {A.device} and B on {B.device}"
        )

    out_dtype = A.dtype
    n = A.size(0)
    if n == 0:
        return B.contiguous().to(out_dtype)

    # The solve runs in fp32; solving in fp16/bf16 directly is numerically
    # unstable regardless. Cast the result back to the input dtype.
    compute_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )

    with torch.no_grad():
        X = _solve_device(A, B.contiguous().to(compute_dtype), n)
        return X.to(out_dtype)
