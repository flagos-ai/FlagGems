import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_lu_factor_ex import (
    _LU_BWD_BLOCK,
    _lu_factor_ex_assemble_tall_kernel,
    _lu_factor_ex_assemble_wide_kernel,
    _lu_factor_ex_batched_matmul,
    _lu_factor_ex_combine,
    _lu_factor_ex_permute,
    _lu_factor_ex_unpack_kernel,
)
from flag_gems.ops.linalg_solve_triangular import linalg_solve_triangular
from flag_gems.ops.tril import tril
from flag_gems.ops.triu import triu
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .linalg_lu_factor import _lu_scale_col, linalg_lu_factor, linalg_lu_factor_out

logger = logging.getLogger(__name__)

LinalgLUFactorExResult = namedtuple("LinalgLUFactorExResult", ["LU", "pivots", "info"])

_LU_FACTOR_BLOCK_MAX = (
    32  # simple fused kernel for m,n <= 32 (fast compile, tl.range loop)
)


# ---------------------------------------------------------------------------
# Input validation — adapted from linalg_lu_factor.py (Ascend-specific)
# ---------------------------------------------------------------------------


def _linalg_lu_factor_check(input, pivot):
    if input.dim() < 2:
        raise RuntimeError(
            "torch.linalg.lu_factor: Expected input to have at least 2 dimensions, "
            f"got {input.dim()}"
        )
    if input.dtype != torch.float32:
        raise NotImplementedError(
            "FlagGems linalg_lu_factor_ex currently supports float32 only, "
            f"got {input.dtype}"
        )
    m, n = input.shape[-2], input.shape[-1]
    if m == 0 or n == 0:
        raise NotImplementedError(
            "FlagGems linalg_lu_factor_ex currently does not support empty matrices"
        )
    if pivot not in (True, False):
        raise TypeError(f"pivot must be a bool, got {type(pivot)}")
    if not pivot and input.device.type != "cuda":
        raise NotImplementedError(
            "FlagGems linalg_lu_factor_ex: pivot=False is only supported on CUDA devices, "
            f"got device={input.device.type}"
        )


def _can_use_fast_triton(input):
    """Check if the fused single-kernel Triton path can be used.

    Requires 8 <= m,n <= _LU_FACTOR_BLOCK_MAX. Below 8, the Ascend
    compiler fails with 'strides must not be zero' for tiny block sizes.
    """
    m, n = input.shape[-2], input.shape[-1]
    return 8 <= m <= _LU_FACTOR_BLOCK_MAX and 8 <= n <= _LU_FACTOR_BLOCK_MAX


# ---------------------------------------------------------------------------
# Fused kernel: LU factorization + info in a single launch.
#
# Based on _linalg_lu_factor_kernel (already proven on Ascend), extended with
# a post-loop diagonal scan that computes the LAPACK-style info tensor.
#
# All conditionals on dynamic Triton tensors use tl.where / tl.min rather
# than Python "if", and all logical-OR uses Triton's | rather than Python
# "or", both of which are required for correct compilation on Ascend NPU.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _linalg_lu_factor_ex_kernel(
    A,
    LU,
    PIVOTS,
    INFO,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIVOT: tl.constexpr,
):
    """LU factorization + info tracking in one kernel launch.

    Performs the same factorization as _linalg_lu_factor_kernel, then
    extracts the diagonal of the LU matrix and scans for the first zero
    or NaN pivot using Triton-safe tl.where / tl.min patterns.
    """
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    offsets = pid * M * N + rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    work = tl.load(A + offsets, mask=mask, other=0.0).to(tl.float32)

    # ---- LU factorization loop (identical to _linalg_lu_factor_kernel) ----
    for j_ind in tl.range(0, K):
        if PIVOT:
            col_mask_j = (cols[None, :] == j_ind).to(tl.float32)
            col_j = tl.sum(work * col_mask_j, axis=1)
            abs_col = tl.abs(col_j)
            abs_col = tl.where(rows < j_ind, -1.0, abs_col)
            abs_col = tl.where(rows < M, abs_col, -1.0)
            pivot_val = tl.max(abs_col, axis=0)
            pivot_row = tl.min(tl.where(abs_col == pivot_val, rows, BLOCK_M), axis=0)

            row_mask_j = (rows[:, None] == j_ind).to(tl.float32)
            row_mask_p = (rows[:, None] == pivot_row).to(tl.float32)
            row_j = tl.sum(work * row_mask_j, axis=0)
            row_p = tl.sum(work * row_mask_p, axis=0)
            col_mask = cols[None, :] < N
            work = tl.where((rows[:, None] == j_ind) & col_mask, row_p, work)
            work = tl.where((rows[:, None] == pivot_row) & col_mask, row_j, work)
            tl.store(PIVOTS + pid * K + j_ind, pivot_row + 1)
        else:
            tl.store(PIVOTS + pid * K + j_ind, j_ind + 1)

        pivot_row_mask = (rows[:, None] == j_ind).to(tl.float32)
        pivot_col_mask = (cols[None, :] == j_ind).to(tl.float32)
        pivot_mask = pivot_row_mask * pivot_col_mask
        pivot = tl.sum(work * pivot_mask)

        pivot_row_vals = tl.sum(work * pivot_row_mask, axis=0)
        active_cols = cols > j_ind
        work = tl.where(
            (rows[:, None] == j_ind) & active_cols[None, :], pivot_row_vals, work
        )

        col_vals = tl.sum(work * pivot_col_mask, axis=1)
        multipliers = _lu_scale_col(col_vals, pivot, rows > j_ind)
        work = tl.where(
            (rows[:, None] > j_ind) & (cols[None, :] == j_ind),
            multipliers[:, None],
            work,
        )

        l_col = tl.sum(work * pivot_col_mask, axis=1)
        u_row = tl.sum(work * pivot_row_mask, axis=0)
        update_mask = (rows[:, None] > j_ind) & (cols[None, :] > j_ind)
        work = tl.where(update_mask, work - l_col[:, None] * u_row[None, :], work)

    tl.store(LU + offsets, work, mask=mask)

    # ---- Post-loop: scan diagonal for first zero/NaN pivot (info tensor) ----
    # Build a 1-D vector of diagonal values work[i,i] for 0 <= i < K by
    # constructing a 2-D diagonal mask and reducing along axis=1.  This
    # matches the pivot-extraction pattern already proven in
    # _linalg_lu_factor_kernel (rows[:, None] == scalar / cols[None, :] ==
    # scalar → mask → tl.sum).  The 1-D vector is then processed with the
    # same tl.where / tl.min / sentinel pattern used in the verified
    # _lu_factor_info_kernel.  The entire scan is a constant number of
    # Triton ops — NO tl.range loop, NO conditional SSA assignment — so
    # Ascend's compiler sees purely static control flow.
    sentinel = K + 1

    # 1. Diagonal mask: (BLOCK_M, BLOCK_N) with 1.0 on the diagonal, 0 elsewhere.
    diag_full_mask = (rows[:, None] == cols[None, :]).to(tl.float32)
    # Restrict to rows within the K x K leading submatrix (in-kernel, K <=
    # BLOCK_M and K <= BLOCK_N because BLOCK_M/N are next_power_of_2).
    row_valid = (rows[:, None] < K).to(tl.float32)  # (BLOCK_M, 1)
    diag_full_mask = diag_full_mask * row_valid  # broadcast along cols

    # 2. Extract diagonal into a 1-D vector (BLOCK_M,).
    diag_vals = tl.sum(work * diag_full_mask, axis=1)

    # 3. Apply the same sentinel + tl.where + tl.min pattern as
    #    _lu_factor_info_kernel (proven to compile on Ascend).
    is_bad = (diag_vals == 0.0) | (diag_vals != diag_vals)  # (BLOCK_M,)
    candidates = tl.where(is_bad & (rows < K), rows + 1, sentinel)  # (BLOCK_M,)
    first_bad = tl.min(candidates, axis=0)  # scalar
    info_val = tl.where(first_bad == sentinel, 0, first_bad).to(tl.int32)
    tl.store(INFO + pid, info_val)


# ---------------------------------------------------------------------------
# Diagonal scan kernel — used by the blocked-path fallback.
# Scans the diagonal of the already-computed LU factors.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _lu_factor_info_kernel(
    LU,
    INFO,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Scan the diagonal of LU to find the first zero or NaN pivot position.

    Returns 0 if all diagonal elements are non-zero and finite, otherwise
    returns the 1-indexed position of the first zero/NaN pivot.
    """
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    diag = tl.load(LU + pid * M * N + offsets * (N + 1), mask=mask, other=1.0)

    sentinel = K + 1
    # NOTE: use | (Triton element-wise OR), NOT Python "or" — Ascend compiler
    # rejects Python "or" on Triton tensors.
    is_zero = (diag == 0) | (diag != diag)
    candidates = tl.where(is_zero & mask, offsets + 1, sentinel)
    first_zero = tl.min(candidates, axis=0)
    info = tl.where(first_zero == sentinel, 0, first_zero).to(tl.int32)
    tl.store(INFO + pid, info)


def _lu_factor_info(lu, out=None):
    """Compute the LAPACK-style info tensor by scanning the LU diagonal."""
    k = min(lu.shape[-2], lu.shape[-1])
    batch_shape = lu.shape[:-2]
    batch = lu.numel() // (lu.shape[-2] * lu.shape[-1])
    if out is None:
        info = torch.empty(batch_shape, device=lu.device, dtype=torch.int32)
    else:
        out.resize_(batch_shape)
        info = out

    with torch_device_fn.device(lu.device):
        _lu_factor_info_kernel[(batch,)](
            lu,
            info,
            lu.shape[-2],
            lu.shape[-1],
            k,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return info


# ---------------------------------------------------------------------------
# Internal implementation
#
# Two paths:
# 1) Fast path (m,n <= 32): single fused kernel _linalg_lu_factor_ex_kernel
#    does LU factorization + info in one launch — no second kernel overhead.
# 2) Blocked path: delegates to ascend-optimized linalg_lu_factor, then
#    scans the diagonal with _lu_factor_info_kernel.
# ---------------------------------------------------------------------------


def _linalg_lu_factor_ex_impl(input, *, pivot=True, LU=None, pivots=None, info=None):
    _linalg_lu_factor_check(input, pivot)
    input_contiguous = input.contiguous()

    if _can_use_fast_triton(input_contiguous):
        # Fast path: single fused kernel.
        batch_shape = input_contiguous.shape[:-2]
        m, n = input_contiguous.shape[-2], input_contiguous.shape[-1]
        k = min(m, n)
        batch = input_contiguous.numel() // (m * n)

        if LU is None:
            lu = torch.empty_like(input_contiguous)
        else:
            LU.resize_(input_contiguous.shape)
            lu = LU
        if pivots is None:
            pivots = torch.empty(
                (*batch_shape, k), device=input.device, dtype=torch.int32
            )
        else:
            pivots.resize_((*batch_shape, k))
        if info is None:
            _info = torch.empty(batch_shape, device=input.device, dtype=torch.int32)
        else:
            info.resize_(batch_shape)
            _info = info

        with torch_device_fn.device(input.device):
            _linalg_lu_factor_ex_kernel[(batch,)](
                input_contiguous,
                lu,
                pivots,
                _info,
                m,
                n,
                k,
                triton.next_power_of_2(m),
                triton.next_power_of_2(n),
                pivot,
            )
        return LinalgLUFactorExResult(lu, pivots, _info)
    else:
        # Blocked path: factorization + separate info scan.
        if LU is not None and pivots is not None:
            lu, pivots = linalg_lu_factor_out(input, pivot=pivot, LU=LU, pivots=pivots)
        else:
            lu, pivots = linalg_lu_factor(input, pivot=pivot)
        _info = _lu_factor_info(lu, out=info)
        return LinalgLUFactorExResult(lu, pivots, _info)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def linalg_lu_factor_ex_backward(grad, LU, pivots, *, pivot=True):
    """First-order gradient of compact LU factorization w.r.t. ``A``.

    Mirrors ``FunctionsManual::lu_factor_ex_backward``:
    unpack ``(P, L, U)`` from ``(LU, pivots)``, split the incoming gradient
    into ``L_grad = grad[..., :, :k]`` and ``U_grad = grad[..., :k, :]``, then
    evaluate the square / wide / tall branch of ``linalg_lu_backward``.  All
    matrix products and triangular solves are FlagGems Triton kernels.
    """
    if grad is None:
        return None

    logger.debug("GEMS_ASCEND LINALG_LU_FACTOR_EX_BACKWARD")
    LU = LU.contiguous()
    grad = grad.contiguous()
    *batch_shape, m, n = LU.shape
    k = min(m, n)
    batch = math.prod(batch_shape)
    device = LU.device
    dtype = LU.dtype

    # Explicit L (m, k) and U (k, n) factors.
    L = torch.empty((batch, m, k), dtype=dtype, device=device)
    U = torch.empty((batch, k, n), dtype=dtype, device=device)
    lu_flat = LU.reshape(batch, m, n)
    with torch_device_fn.device(device):
        _lu_factor_ex_unpack_kernel[
            (
                batch,
                triton.cdiv(max(m, k), _LU_BWD_BLOCK),
                triton.cdiv(max(n, k), _LU_BWD_BLOCK),
            )
        ](
            lu_flat,
            L,
            U,
            m,
            n,
            k,
            lu_flat.stride(0),
            lu_flat.stride(1),
            lu_flat.stride(2),
            L.stride(0),
            L.stride(1),
            L.stride(2),
            U.stride(0),
            U.stride(1),
            U.stride(2),
            BLOCK_M=_LU_BWD_BLOCK,
            BLOCK_N=_LU_BWD_BLOCK,
            num_warps=4,
        )

    L = L.reshape(*batch_shape, m, k)
    U = U.reshape(*batch_shape, k, n)
    Lh = L.mT.contiguous()  # (..., k, m)
    Uh = U.mT.contiguous()  # (..., n, k)

    L_grad = grad[..., :, :k]
    U_grad = grad[..., :k, :]

    if m == n:
        # A_grad = P L^{-H} [tril(L^H L_grad, -1) + triu(U_grad U^H)] U^{-H}
        L_grad = L_grad.contiguous()
        U_grad = U_grad.contiguous()
        prod_l = _lu_factor_ex_batched_matmul(Lh, L_grad)
        prod_u = _lu_factor_ex_batched_matmul(U_grad, Uh)
        a_grad = _lu_factor_ex_combine(prod_l, prod_u, 0)
        a_grad = linalg_solve_triangular(Uh, a_grad, upper=False, left=False)
        a_grad = linalg_solve_triangular(
            Lh, a_grad, upper=True, left=True, unitriangular=True
        )
    elif m < n:
        # Wide case: A1 = L^{-H} [U1_grad + (L^H L_grad o 1_L - U_grad U^H o
        # 1_U) U1^{-H}], A2 = L^{-H} U2_grad.
        U1 = U[..., :, :k]
        L_grad = L_grad.contiguous()
        prod_l = _lu_factor_ex_batched_matmul(Lh, L_grad)
        prod_u = _lu_factor_ex_batched_matmul(triu(U_grad), Uh)
        a_grad = linalg_solve_triangular(
            U1.mT.contiguous(),
            _lu_factor_ex_combine(prod_l, prod_u, 1),
            upper=False,
            left=False,
        )
        assembled = torch.empty((batch, m, n), dtype=dtype, device=device)
        grad_flat = grad.reshape(batch, m, n)
        a_flat = a_grad.reshape(batch, m, k)
        with torch_device_fn.device(device):
            _lu_factor_ex_assemble_wide_kernel[
                (
                    batch,
                    triton.cdiv(m, _LU_BWD_BLOCK),
                    triton.cdiv(n, _LU_BWD_BLOCK),
                )
            ](
                a_flat,
                grad_flat,
                assembled,
                m,
                n,
                k,
                a_flat.stride(0),
                a_flat.stride(1),
                a_flat.stride(2),
                grad_flat.stride(0),
                grad_flat.stride(1),
                grad_flat.stride(2),
                assembled.stride(0),
                assembled.stride(1),
                assembled.stride(2),
                BLOCK_M=_LU_BWD_BLOCK,
                BLOCK_N=_LU_BWD_BLOCK,
                num_warps=4,
            )
        a_grad = linalg_solve_triangular(
            Lh,
            assembled.reshape(*batch_shape, m, n),
            upper=True,
            left=True,
            unitriangular=True,
        )
    else:
        # Tall case: A1 = L1^{-1} (U_grad U^H o 1_U - L^H L_grad o 1_L),
        # A2 = L2_grad U^{-H}.
        L1 = L[..., :k, :]
        prod_u = _lu_factor_ex_batched_matmul(U_grad, Uh)
        prod_l = _lu_factor_ex_batched_matmul(Lh, tril(L_grad, -1))
        a_grad = linalg_solve_triangular(
            L1.mT.contiguous(),
            _lu_factor_ex_combine(prod_u, prod_l, 2),
            upper=True,
            left=True,
            unitriangular=True,
        )
        assembled = torch.empty((batch, m, n), dtype=dtype, device=device)
        grad_flat = grad.reshape(batch, m, n)
        a_flat = a_grad.reshape(batch, k, k)
        with torch_device_fn.device(device):
            _lu_factor_ex_assemble_tall_kernel[
                (
                    batch,
                    triton.cdiv(m, _LU_BWD_BLOCK),
                    triton.cdiv(n, _LU_BWD_BLOCK),
                )
            ](
                a_flat,
                grad_flat,
                assembled,
                m,
                n,
                k,
                a_flat.stride(0),
                a_flat.stride(1),
                a_flat.stride(2),
                grad_flat.stride(0),
                grad_flat.stride(1),
                grad_flat.stride(2),
                assembled.stride(0),
                assembled.stride(1),
                assembled.stride(2),
                BLOCK_M=_LU_BWD_BLOCK,
                BLOCK_N=_LU_BWD_BLOCK,
                num_warps=4,
            )
        a_grad = linalg_solve_triangular(
            Uh,
            assembled.reshape(*batch_shape, m, n),
            upper=False,
            left=False,
        )

    if pivot:
        a_grad = _lu_factor_ex_permute(a_grad, pivots, batch, m, n)
    else:
        a_grad = a_grad.contiguous()
    return a_grad.reshape(*batch_shape, m, n)


class _LinalgLUFactorExBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, pivot):
        # Use the Ascend implementation: the generic kernel does not compile
        # on Ascend (BiShengHIR) and its blocked path bypasses the Ascend
        # linalg_lu_factor override.
        res = _linalg_lu_factor_ex_impl(input, pivot=pivot)
        lu, pivots, info = res.LU, res.pivots, res.info
        ctx.save_for_backward(lu, pivots)
        ctx.pivot = pivot
        ctx.mark_non_differentiable(pivots, info)
        return lu, pivots, info

    @staticmethod
    def backward(ctx, grad_lu, grad_pivots, grad_info):
        lu, pivots = ctx.saved_tensors
        return linalg_lu_factor_ex_backward(grad_lu, lu, pivots, pivot=ctx.pivot), None


def _check_lu_factor_errors(info):
    """Raise RuntimeError if any batch element has a zero/NaN pivot."""
    failed = info != 0
    if not torch.any(failed).item():
        return

    info_cpu = info.detach().cpu().reshape(-1)
    first_info = int(info_cpu[info_cpu != 0][0].item())
    raise RuntimeError(
        "torch.linalg.lu_factor_ex: U[{},{}] is zero and using it on lu_solve "
        "would result in a division by zero. If you still want to perform the "
        "factorization, pass check_errors=False.".format(first_info, first_info)
    )


def _check_linalg_lu_factor_ex_args(pivot, check_errors):
    if pivot not in (True, False):
        raise TypeError(f"pivot must be a bool, got {type(pivot)}")
    if check_errors not in (True, False):
        raise TypeError(f"check_errors must be a bool, got {type(check_errors)}")


def linalg_lu_factor_ex(input, *, pivot=True, check_errors=False):
    logger.debug("GEMS_ASCEND LINALG_LU_FACTOR_EX")
    _check_linalg_lu_factor_ex_args(pivot, check_errors)
    if (
        torch.is_grad_enabled()
        and isinstance(input, torch.Tensor)
        and input.requires_grad
    ):
        lu, pivots, info = _LinalgLUFactorExBackward.apply(input, pivot)
        res = LinalgLUFactorExResult(lu, pivots, info)
    else:
        res = _linalg_lu_factor_ex_impl(input, pivot=pivot)

    if check_errors:
        _check_lu_factor_errors(res.info)

    return res


def _resolve_linalg_lu_factor_ex_out_args(LU, pivots, info, out):
    if out is not None:
        if LU is not None or pivots is not None or info is not None:
            raise TypeError(
                "linalg_lu_factor_ex(): out and LU/pivots/info cannot both be set"
            )
        if len(out) != 3:
            raise TypeError(
                "linalg_lu_factor_ex(): out must be a tuple of 3 tensors, "
                f"got {len(out)}"
            )
        return out
    if LU is None or pivots is None or info is None:
        raise TypeError(
            "linalg_lu_factor_ex(): LU, pivots and info must all be provided "
            "for out variant"
        )
    return LU, pivots, info


def linalg_lu_factor_ex_out(
    input,
    *,
    pivot=True,
    check_errors=False,
    LU=None,
    pivots=None,
    info=None,
    out=None,
):
    logger.debug("GEMS_ASCEND LINALG_LU_FACTOR_EX_OUT")
    _check_linalg_lu_factor_ex_args(pivot, check_errors)
    lu_out, pivots_out, info_out = _resolve_linalg_lu_factor_ex_out_args(
        LU, pivots, info, out
    )

    res = _linalg_lu_factor_ex_impl(
        input, pivot=pivot, LU=lu_out, pivots=pivots_out, info=info_out
    )

    if check_errors:
        _check_lu_factor_errors(res.info)

    return res
