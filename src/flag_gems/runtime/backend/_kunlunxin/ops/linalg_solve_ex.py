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

"""Kunlunxin vendor override for ``linalg_solve_ex``.

The generic implementation is a single fused Triton kernel (LU +
substitution) whose masked row copies/updates are miscompiled on the XPU
backend (the two per-loop masks collapse into one, so only column 0 of each
row is written and the solution is wrong).  The public profile only returns
``(result, info)`` and is solved with the augmented ``[A|B]`` Gauss-Jordan
kernels in ``_linalg_solve_ex_gj`` (see the HIT experience
``kernel-linalg-solve-ex-kunlunxin``).  The private profile keeps real
LU/pivots outputs for autograd by reusing the validated vendor LU factor and
LU solve primitives, and restores the ``_LinalgSolveExFunction`` autograd
wrapper (the vendor override is registered on the same dispatch key as the
generic function, so without the wrapper the graph node is silently lost).
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops._linalg_solve_ex import (
    _TRITON_DTYPES,
    _check_solve_ex_args,
    _is_vector_rhs,
)
from flag_gems.ops._linalg_solve_ex import _linalg_solve_ex as _generic_linalg_solve_ex
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._linalg_solve_ex_gj import _solve_ex_public
from .linalg_lu_factor import _linalg_lu_factor
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)


@triton.jit
def _lu_first_zero_pivot_kernel(
    lu, info, n, lu_batch_stride, lu_row_stride, BLOCK: tl.constexpr
):
    """info[b] = 1-based index of the first zero diagonal entry of LU[b]."""
    pid = tl.program_id(0)
    base = lu + pid * lu_batch_stride
    first = 0
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n
        # Clamp addresses instead of masking the load: a masked load is
        # unreliable on this backend.
        safe = tl.minimum(offs, n - 1)
        diag = tl.load(base + safe * lu_row_stride + safe).to(tl.float32)
        zero = m & (diag == 0.0)
        cand = tl.min(tl.where(zero, offs + 1, n + 1), axis=0)
        if first == 0:
            if cand <= n:
                first = cand
    tl.store(info + pid, first)


def _lu_zero_pivot_info(lu, n):
    batch_shape = lu.shape[:-2]
    batch = lu.reshape(-1, n, n).shape[0]
    info = torch.empty(batch_shape, dtype=torch.int32, device=lu.device)
    if batch == 0 or n == 0:
        return info
    lu_3d = lu.reshape(batch, n, n)
    block = min(triton.next_power_of_2(n), 1024)
    with torch_device_fn.device(lu.device):
        _lu_first_zero_pivot_kernel[(batch,)](
            lu_3d,
            info.reshape(batch),
            n,
            lu_3d.stride(0),
            lu_3d.stride(1),
            BLOCK=block,
        )
    return info


def _raise_singular(info):
    # Error path only: report the first singular batch element.  The scan runs
    # on the host over the tiny info vector, so the operator result itself is
    # never computed with torch.
    flat = info.reshape(-1).tolist()
    index = next((i for i, value in enumerate(flat) if value != 0), 0)
    raise torch._C._LinAlgError(
        f"torch.linalg.solve_ex: (Batch element {index}): The solver failed "
        "because the input matrix is singular."
    )


def linalg_solve_ex(A, B, *, left=True, check_errors=False):
    logger.debug("GEMS_KUNLUNXIN LINALG_SOLVE_EX")
    return _solve_ex_public(A, B, left=left, check_errors=check_errors)


def _solve_ex_flat(t, batch_shape, trailing):
    batch = math.prod(batch_shape) if batch_shape else 1
    return t.expand(batch_shape + trailing).reshape((batch,) + trailing).contiguous()


def _linalg_solve_ex_impl(A, B, *, left=True, check_errors=False, want_lu_a=False):
    """Solve AX = B (or XA = B with ``left=False``) for float32 inputs.

    Returns ``(result, LU, pivots, info, lu_a, piv_a)``.  ATen exposes the LU
    factorization of ``A^T`` in this private profile (both for left and right
    solves), so the returned LU/pivots come from the vendor LU factor of
    ``A.mT``; the solve itself feeds the vendor LU factor of ``A`` (left) or
    the transposed factor (right) through the vendor linalg_lu_solve kernel.
    ``lu_a``/``piv_a`` are the factorization of ``A`` itself, which the
    autograd backward replays; they are only requested (``want_lu_a``) by the
    autograd wrapper.
    """
    vector_rhs, B_mat = _check_solve_ex_args(A, B, left)
    if A.dtype is not torch.float32:
        result, lu, pivots, info = _generic_linalg_solve_ex(
            A, B, left=left, check_errors=check_errors
        )
        return result, lu, pivots, info, None, None

    n = A.shape[-1]
    a_batch_shape = tuple(A.shape[:-2])
    batch_shape = torch.broadcast_shapes(a_batch_shape, tuple(B_mat.shape[:-2]))
    rows, cols = B_mat.shape[-2:]

    lu_t, pivots = _linalg_lu_factor(A.mT.contiguous(), True)
    info = _lu_zero_pivot_info(lu_t, n)
    if check_errors and bool((info != 0).any()):
        _raise_singular(info)

    if A.numel() == 0 or B_mat.numel() == 0:
        result = B_mat.expand(batch_shape + (rows, cols)).clone()
        if vector_rhs:
            result = result.squeeze(-1)
        return result, lu_t, pivots, info, None, None

    lu_a = piv_a = None
    if left:
        lu_a, piv_a = _linalg_lu_factor(A.contiguous(), True)
        lu_flat = _solve_ex_flat(lu_a, batch_shape, (n, n))
        piv_flat = _solve_ex_flat(piv_a, batch_shape, (n,))
        b_flat = _solve_ex_flat(B_mat, batch_shape, (rows, cols))
        result = linalg_lu_solve(lu_flat, piv_flat, b_flat, left=True, adjoint=False)
        result = result.reshape(batch_shape + (rows, cols))
    else:
        if want_lu_a:
            lu_a, piv_a = _linalg_lu_factor(A.contiguous(), True)
        lu_flat = _solve_ex_flat(lu_t, batch_shape, (n, n))
        piv_flat = _solve_ex_flat(pivots, batch_shape, (n,))
        bt_flat = _solve_ex_flat(B_mat.mT, batch_shape, (n, rows))
        y_flat = linalg_lu_solve(lu_flat, piv_flat, bt_flat, left=True, adjoint=False)
        result = y_flat.reshape(batch_shape + (n, rows)).mT

    if vector_rhs:
        result = result.squeeze(-1)
    return result, lu_t, pivots, info, lu_a, piv_a


@libentry()
@triton.jit
def _solve_ex_grad_a_kernel(
    GB,
    X,
    GA,
    N,
    K,
    GB_B,
    GB_R,
    GB_C,
    X_B,
    X_R,
    X_C,
    GA_B,
    GA_R,
    GA_C,
    BLOCK_N: tl.constexpr,
    LEFT: tl.constexpr,
):
    """Accumulate ``-gB @ X^T`` (LEFT) or ``-X^T @ gB`` one (batch, row) at a time.

    One program owns a single output row ``i`` and a ``BLOCK_N`` tile of the
    column index ``j``; the reduction axis ``c`` is walked serially with a
    scalar load and one 1-D vector update, so no 2-D reduction / masked 2-D
    load is emitted (both are unreliable on this backend).  All gather
    addresses are clamped and out-of-range lanes are zeroed with ``tl.where``.
    """
    b = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1).to(tl.int64)
    jb = tl.program_id(2).to(tl.int64)
    lane = tl.arange(0, BLOCK_N)
    offs_i = jb * BLOCK_N + lane
    jmask = offs_i < N
    jsafe = tl.minimum(offs_i, N - 1).to(tl.int64)
    offs = offs_i.to(tl.int64)
    gb_b = tl.cast(GB_B, tl.int64)
    gb_r = tl.cast(GB_R, tl.int64)
    gb_c = tl.cast(GB_C, tl.int64)
    x_b = tl.cast(X_B, tl.int64)
    x_r = tl.cast(X_R, tl.int64)
    x_c = tl.cast(X_C, tl.int64)
    ga_b = tl.cast(GA_B, tl.int64)
    ga_r = tl.cast(GA_R, tl.int64)
    ga_c = tl.cast(GA_C, tl.int64)
    acc = tl.full([BLOCK_N], 0.0, GA.dtype.element_ty)
    if LEFT:
        # grad_A[i, j] = -sum_c gB[i, c] * X[j, c]
        gb_row = GB + b * gb_b + i * gb_r
        for c in range(0, K):
            cc = tl.cast(c, tl.int64)
            g = tl.load(gb_row + cc * gb_c)
            xc = tl.load(X + b * x_b + jsafe * x_r + cc * x_c)
            xc = tl.where(jmask, xc, 0.0)
            acc -= g * xc
    else:
        # grad_A[i, j] = -sum_c X[c, i] * gB[c, j]
        for c in range(0, K):
            cc = tl.cast(c, tl.int64)
            xv = tl.load(X + b * x_b + cc * x_r + i * x_c)
            gb = tl.load(GB + b * gb_b + cc * gb_r + jsafe * gb_c)
            gb = tl.where(jmask, gb, 0.0)
            acc -= xv * gb
    tl.store(GA + b * ga_b + i * ga_r + offs * ga_c, acc, mask=jmask)


def _solve_ex_grad_a(gb, x, left, n, nrhs):
    """Launch ``_solve_ex_grad_a_kernel`` over the flat batch.

    ``gb``/``x`` are contiguous ``(batch, n, nrhs)`` for ``left=True`` and
    ``(batch, nrhs, n)`` for ``left=False``.
    """
    batch = gb.shape[0]
    ga = torch.empty((batch, n, n), dtype=gb.dtype, device=gb.device)
    block_n = min(128, triton.next_power_of_2(max(n, 1)))
    n_tiles = triton.cdiv(n, block_n)
    with torch_device_fn.device(gb.device):
        _solve_ex_grad_a_kernel[(batch, n, n_tiles)](
            gb,
            x,
            ga,
            n,
            nrhs,
            gb.stride(0),
            gb.stride(1),
            gb.stride(2),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            ga.stride(0),
            ga.stride(1),
            ga.stride(2),
            BLOCK_N=block_n,
            LEFT=left,
            num_warps=1,
        )
    return ga


def _linalg_solve_ex_backward_vendor(
    grad_result, result, A, LU, pivots, left, needs_A, needs_B, vector
):
    """Gradients of the private solve from the saved LU(A) factors.

    The generic fused backward kernel miscompiles on this backend (its 2-D
    masked loads and cross-axis reductions produce wrong or NaN gradients even
    for a diagonal matrix), so the adjoint/right solve reuses the validated
    ``linalg_lu_solve`` primitive and ``grad_A`` is reduced by
    ``_solve_ex_grad_a_kernel``.  Gradients are returned in the joint broadcast
    batch; the autograd engine reduces them onto the smaller input itself.
    """
    if grad_result is None or LU.numel() == 0 or grad_result.numel() == 0:
        grad_A = torch.zeros_like(A) if needs_A else None
        grad_B = torch.zeros_like(result) if needs_B else None
        return grad_A, grad_B

    n = A.shape[-1]
    gX = grad_result.unsqueeze(-1) if vector else grad_result
    X = result.unsqueeze(-1) if vector else result
    ab = A.shape[:-2]
    xb = gX.shape[:-2]
    batch = ab if ab == xb else torch.broadcast_shapes(ab, xb)  # allow-torch-compute
    batch_n = math.prod(batch) if batch else 1
    nrhs = gX.shape[-1] if left else gX.shape[-2]

    lu_flat = LU.expand(batch + (n, n)).reshape(batch_n, n, n).contiguous()
    piv_flat = pivots.expand(batch + (n,)).reshape(batch_n, n).contiguous()
    gx_flat = (
        gX.expand(batch + gX.shape[-2:]).reshape(batch_n, *gX.shape[-2:]).contiguous()
    )
    x_flat = X.expand(batch + X.shape[-2:]).reshape(batch_n, *X.shape[-2:]).contiguous()

    # gB = A^{-H} gX for AX = B, or gX A^{-H} for XA = B.
    gb_flat = linalg_lu_solve(lu_flat, piv_flat, gx_flat, left=left, adjoint=True)

    grad_A = None
    if needs_A:
        ga_flat = _solve_ex_grad_a(gb_flat, x_flat, left, n, nrhs)
        grad_A = ga_flat.reshape(batch + (n, n))

    grad_B = None
    if needs_B:
        grad_B = gb_flat.reshape(batch + gb_flat.shape[-2:])
        if vector:
            grad_B = grad_B.squeeze(-1)
    return grad_A, grad_B


class _LinalgSolveExFunction(torch.autograd.Function):
    """Autograd wrapper pairing the vendor forward with the fused backward.

    Matches the generic ``_LinalgSolveExFunction`` node name and saved state
    contract, but runs the vendor LU-based forward.  The backward kernel only
    works on the gradient of ``result``; ``LU``/``pivots``/``info`` are
    declared non-differentiable and never receive a gradient.
    """

    @staticmethod
    def forward(ctx, A, B, left, check_errors):
        with torch.no_grad():
            result, lu_t, pivots, info, lu_a, piv_a = _linalg_solve_ex_impl(
                A, B, left=left, check_errors=check_errors, want_lu_a=True
            )
        # The backward kernel replays the factorization of A itself; the
        # returned LU output is ATen's A^T factorization.  Non-float32 inputs
        # (generic path) already return LU of A in ``lu_t``.
        saved_lu = lu_a if lu_a is not None else lu_t
        saved_piv = piv_a if piv_a is not None else pivots
        ctx.save_for_backward(A, saved_lu, saved_piv, result)
        ctx.left = left
        ctx.vector_case = _is_vector_rhs(A, B)
        ctx.mark_non_differentiable(lu_t, pivots, info)
        return result, lu_t, pivots, info

    @staticmethod
    def backward(ctx, grad_result, grad_LU, grad_pivots, grad_info):
        A, lu, pivots, result = ctx.saved_tensors
        grad_A, grad_B = _linalg_solve_ex_backward_vendor(
            grad_result,
            result,
            A,
            lu,
            pivots,
            ctx.left,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.vector_case,
        )
        return grad_A, grad_B, None, None


def _linalg_solve_ex(A, B, *, left=True, check_errors=False):
    """Solve AX = B (or XA = B with ``left=False``), returning 4 outputs.

    Returns ``(result, LU, pivots, info)`` where ``LU``/``pivots`` are the LU
    factorization of ``A^T`` (as ATen's private profile exposes it) and
    ``info`` is the 1-based first zero pivot (0 on success).  When grad mode is
    enabled and an input requires grad, the forward runs through
    ``_LinalgSolveExFunction`` so the autograd node is preserved.
    """
    logger.debug("GEMS_KUNLUNXIN _LINALG_SOLVE_EX")
    if (
        A.dtype in _TRITON_DTYPES
        and torch.is_grad_enabled()
        and (A.requires_grad or B.requires_grad)
    ):
        return _LinalgSolveExFunction.apply(A, B, left, check_errors)

    result, lu_t, pivots, info, _lu_a, _piv_a = _linalg_solve_ex_impl(
        A, B, left=left, check_errors=check_errors
    )
    return result, lu_t, pivots, info
