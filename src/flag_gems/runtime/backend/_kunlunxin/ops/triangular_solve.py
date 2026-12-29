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

"""XPU override for ``torch.triangular_solve``.

The generic implementation needs ``tl.gather`` to pull one component out of a
live register tile (``_panel_solve_kernel`` / ``_inverse_solve_kernel``), which
this Triton backend cannot lower (``failed to legalize operation 'tt.gather'``).
The solve is therefore re-expressed as a column-resident substitution, the same
structure as the XPU ``linalg_lu_solve`` override:

* one program per ``(batch, RHS column)``;
* the whole RHS column lives in a single ``BLOCK_N`` register vector ``w``;
* step ``i`` extracts its scalar component with a one-hot weight
  ``tl.sum(w * oh, axis=0)`` and applies the rank-1 update in place, so no
  gather is ever needed.

``transpose`` needs no special handling: the shared driver passes ``A.mT`` and
flips ``upper``, and every address here is computed from the matrix shape, so
``tl.trans`` is never used.

Two measured XPU constraints shape the kernel:

* ``tl.load`` masks derived from a scalar computed *inside* the kernel are
  silently dropped (the full column is read), so no load mask is used: rows
  past ``N`` are clamped to row ``N - 1`` and discarded by the store mask,
  which only compares against the ``N`` argument and does work.
* ignored triangle entries may hold ``inf``/``nan`` (the caller is allowed to
  leave them poisoned), and ``0 * inf`` would poison the accumulator. They are
  zeroed in the contiguous working copy of ``A`` with a select (``torch.where``)
  before the launch, so the kernel can read the whole column.

Only the dense solver is replaced: shape/dtype/out/autograd validation, the
broadcast rules, the legacy column-major result layout and both public entry
points come from ``flag_gems.ops.triangular_solve``.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.triangular_solve import _triangular_solve
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.linalg_solve_triangular import (
    linalg_solve_triangular,
)

logger = logging.getLogger(__name__)

# A whole RHS column stays in registers only below this block width; larger
# widths fail to compile with "out of resource: uni_sram" (measured at 512).
_MAX_COLUMN_BLOCK = 128


@triton.jit
def _trsm_column_kernel(
    A,
    B,
    X,
    N,
    K,
    BLOCK_N: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
):
    # A, B are contiguous (batch, ., .) buffers and X is the legacy
    # column-major (k, n) buffer seen as (n, k):
    #   A[b, r, c] -> b * N * N + r * N + c
    #   B[b, r, c] -> b * N * K + r * K + c
    #   X[b, r, c] -> b * N * K + r + c * N
    pid = tl.program_id(0)
    batch = pid // K
    col = pid % K

    r = tl.arange(0, BLOCK_N)
    # Clamped row index: avoids a load mask (unreliable here) while staying
    # inside the allocation. Lanes at or past N never reach the result.
    rc = tl.minimum(r, N - 1)
    in_range = r < N
    a_base = A + batch * N * N
    w = tl.load(B + batch * N * K + rc * K + col)

    # Forward (lower) or backward (upper) substitution.
    for t in range(N):
        if UPPER:
            i = N - 1 - t
        else:
            i = t
        # One-hot weight selecting row i; built arithmetically because this
        # backend miscompiles comparisons kept live across the serial loop.
        df = (r - i).to(tl.float32)
        oh = tl.maximum(1.0 - tl.abs(df), 0.0)
        w_i = tl.sum(w * oh, axis=0)
        if not UNIT:
            w_i = w_i / tl.load(a_base + i * N + i)
        a_col = tl.load(a_base + rc * N + i)
        w = w - a_col * w_i
        w = w + oh * (w_i - w)

    tl.store(X + batch * N * K + r + col * N, w, mask=in_range)


_MASKS = {}


def _triangle_mask(n, upper, strict, device):
    """Cached bool mask that keeps only the triangle the solve reads."""
    key = (n, upper, strict, str(device))
    mask = _MASKS.get(key)
    if mask is None:
        index = torch.arange(n, device=device)
        if upper:
            mask = (
                index[:, None] < index[None, :]
                if strict
                else index[:, None] <= index[None, :]
            )
        else:
            mask = (
                index[:, None] > index[None, :]
                if strict
                else index[:, None] >= index[None, :]
            )
        _MASKS[key] = mask
    return mask


def _solve_dense(A, B, *, upper, unitriangular, out=None):
    n, k = B.shape[-2:]
    batch = tuple(B.shape[:-2])
    batches = math.prod(batch)
    # Legacy BLAS layout: the (k, n) buffer is filled and handed back as its
    # transpose, which is exactly the layout the shared driver expects. When the
    # driver hands over an output with that exact layout, write into it in
    # place; otherwise allocate it.
    result = (
        out
        if out is not None
        else torch.empty((*batch, k, n), dtype=B.dtype, device=B.device).mT
    )
    if B.numel():
        block_n = max(triton.next_power_of_2(n), 16)
        if block_n <= _MAX_COLUMN_BLOCK:
            # A unit-triangular solve never reads the diagonal, so a poisoned
            # diagonal must be dropped as well; otherwise only the ignored
            # (opposite) triangle is dropped.
            mask = _triangle_mask(n, bool(upper), bool(unitriangular), B.device)
            A_work = torch.where(
                mask,
                A.reshape(batches, n, n),
                torch.zeros((), dtype=A.dtype, device=A.device),
            )
            B_work = B.reshape(batches, n, k).contiguous()
            with torch_device_fn.device(B.device):
                _trsm_column_kernel[(batches * k,)](
                    A_work,
                    B_work,
                    result,
                    n,
                    k,
                    BLOCK_N=block_n,
                    UPPER=bool(upper),
                    UNIT=bool(unitriangular),
                    num_warps=1,
                    num_stages=1,
                )
        else:
            # A whole column no longer fits in the register/SRAM budget
            # ("out of resource: uni_sram" for BLOCK_N >= 512), so use this
            # backend's blocked XPU trsm, which streams the solved rows.
            solved = linalg_solve_triangular(
                A,
                B,
                upper=bool(upper),
                left=True,
                unitriangular=bool(unitriangular),
            )
            result.copy_(solved)
    return result


@triton.jit
def _grad_a_mask_kernel(
    M_ptr,
    GC_ptr,
    OUT_ptr,
    n,
    total,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out = tri(-M) + gc, using clamped loads and an arithmetic mask blend."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offs < total
    safe = tl.minimum(offs, total - 1)
    m = tl.load(M_ptr + safe)
    gc = tl.load(GC_ptr + safe)
    col = safe % n
    row = (safe // n) % n
    if UPPER:
        keep = col >= row
    else:
        keep = col <= row
    if UNIT:
        keep = keep & (col != row)
    keep_f = keep.to(m.dtype)
    res = -m * keep_f + gc
    tl.store(OUT_ptr + offs, res, mask=active)


def _reduce_leading_batch(full, target_batch):
    """Sum a full-broadcast-batch tensor down to ``target_batch``."""
    batch = tuple(int(v) for v in full.shape[:-2])
    out_batch = tuple(int(v) for v in target_batch)
    if batch == out_batch:
        return full
    rows, cols = full.shape[-2:]
    padded = (1,) * (len(batch) - len(out_batch)) + out_batch
    axes = []
    for size_in, size_out, axis in zip(batch, padded, range(len(batch))):
        if size_in != size_out:
            if size_out != 1:
                raise RuntimeError(
                    "triangular_solve_backward: cannot reduce a batch axis of "
                    f"size {size_in} onto size {size_out}"
                )
            axes.append(axis)
    out = full
    if axes:
        from .sum import sum_dim

        out = sum_dim(out, dim=axes, keepdim=True)
    return out.reshape(*out_batch, rows, cols)


def _triangular_solve_backward_vendor(
    grad_solution,
    grad_coefficient,
    b_shape,
    A,
    solution,
    upper,
    transpose,
    unitriangular,
):
    """Gradients matching flag_gems.ops.triangular_solve_backward semantics."""
    from .bmm import bmm

    batch = tuple(int(v) for v in solution.shape[:-2])
    n, nrhs = solution.shape[-2], solution.shape[-1]

    # grad_B: op(A)^{-T} grad_solution == solve with transpose flipped.
    grad_b_full = _triangular_solve(
        grad_solution,
        A,
        upper,
        not transpose,
        unitriangular,
        _solve_dense,
        solver_out=True,
    )[0].contiguous()
    grad_b_full = grad_b_full.reshape(*batch, n, nrhs)

    # grad_A core: -tri(op(A)^{-T} gX @ X^T) (or X @ (op(A)^{-T} gX)^T when
    # transposed); add the cloned-coefficient gradient on top.
    if transpose:
        lhs, rhs = solution, grad_b_full
    else:
        lhs, rhs = grad_b_full, solution
    batches = math.prod(batch)
    if batches == 0 or n == 0:
        grad_a_full = torch.zeros(*batch, n, n, dtype=A.dtype, device=A.device)
    else:
        lhs_2d = lhs.reshape(batches, n, nrhs).contiguous()
        rhs_2d = rhs.reshape(batches, n, nrhs).transpose(-1, -2).contiguous()
        m = bmm(lhs_2d, rhs_2d)
        gc = grad_coefficient.expand(*batch, n, n).reshape(batches, n, n).contiguous()
        grad_a_full = torch.empty((batches, n, n), dtype=A.dtype, device=A.device)
        total = batches * n * n
        block = 256
        with torch_device_fn.device(A.device):
            _grad_a_mask_kernel[(triton.cdiv(total, block),)](
                m,
                gc,
                grad_a_full,
                n,
                total,
                UPPER=bool(upper),
                UNIT=bool(unitriangular),
                BLOCK=block,
            )
        grad_a_full = grad_a_full.reshape(*batch, n, n)

    grad_b = _reduce_leading_batch(grad_b_full, tuple(b_shape[:-2]))
    grad_a = _reduce_leading_batch(grad_a_full, tuple(A.shape[:-2]))
    return grad_b, grad_a


class _TriangularSolveFunction(torch.autograd.Function):
    """Autograd node for the registered ``aten::triangular_solve`` path.

    ``aten::triangular_solve`` is CompositeExplicitAutograd and the FlagGems
    registration installs an Autograd fallthrough, so the differentiable
    wrapper must live in the entry function itself (as the generic
    implementation does). The vendor solver replaces only the dense solve and
    the backward uses the vendor kernels (the generic backward kernel fails to
    lower on this backend).
    """

    @staticmethod
    def forward(ctx, B, A, upper, transpose, unitriangular):
        solution, coefficient = _triangular_solve(
            B, A, upper, transpose, unitriangular, _solve_dense, solver_out=True
        )
        ctx.save_for_backward(A, solution)
        ctx.B_shape = B.shape
        ctx.upper = upper
        ctx.transpose = transpose
        ctx.unitriangular = unitriangular
        return solution, coefficient

    @staticmethod
    def backward(ctx, grad_solution, grad_coefficient):
        A, solution = ctx.saved_tensors

        if grad_solution is None:
            grad_solution = torch.zeros_like(solution)
        if grad_coefficient is None:
            grad_coefficient = torch.zeros_like(A)

        grad_b, grad_a = _triangular_solve_backward_vendor(
            grad_solution,
            grad_coefficient,
            ctx.B_shape,
            A,
            solution,
            ctx.upper,
            ctx.transpose,
            ctx.unitriangular,
        )
        needs = ctx.needs_input_grad
        return (
            grad_b if needs[0] else None,
            grad_a if needs[1] else None,
            None,
            None,
            None,
        )


def triangular_solve(B, A, upper=True, transpose=False, unitriangular=False):
    logger.debug("GEMS_KUNLUNXIN TRIANGULAR_SOLVE")
    if torch.is_grad_enabled() and (B.requires_grad or A.requires_grad):
        return _TriangularSolveFunction.apply(B, A, upper, transpose, unitriangular)
    return _triangular_solve(
        B, A, upper, transpose, unitriangular, _solve_dense, solver_out=True
    )


triangular_solve.attaches_autograd = True


def triangular_solve_out(
    B, A, upper=True, transpose=False, unitriangular=False, *, X, M
):
    logger.debug("GEMS TRIANGULAR_SOLVE_OUT")
    return _triangular_solve(
        B, A, upper, transpose, unitriangular, _solve_dense, X, M, solver_out=True
    )
