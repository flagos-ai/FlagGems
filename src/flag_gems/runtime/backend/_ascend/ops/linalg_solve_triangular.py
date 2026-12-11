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

"""Ascend-specialized linalg.solve_triangular (v0.2).

Design (v0.2, see version log 2026_08_27_linalg_solve_triangular_v0_2_log.md):
  - Block-panel TRSM.  Diagonal blocks are solved by ONE kernel launch each
    (trsm_diag_single_kernel) using tl.debug_barrier() after every row store to
    order the within-kernel read-after-write (validated stable on triton-ascend
    3.2.0; see P1 experiment 1 in the log).

    That ordering only holds while the launch grid fits in the concurrently
    scheduled programs, so the grid is capped at the vector-core count and the
    surplus (column slice, batch) work items are folded into an in-kernel loop.
    Without the cap a large batched or wide-RHS solve ran the row loop against
    a stale X and returned wrong values in a run-dependent pattern; see
    _num_cores for the measurements.
  - GEMM updates use the ascend mm (runtime/backend/_ascend/ops/mm.py) when the
    toolchain can compile it.  On toolchains whose bishengir rejects mm's dot
    hints (CANN 9.2.1), a local hint-free GEMM fused with the subtraction takes
    over for the rest of the process.
  - Contribution guide (docs/contribution/overview.md): no PyTorch computation
    ops in host functions; only data-init functions and FlagGems/Triton ops.
    Forward and backward avoid torch.matmul / torch.linalg.* / torch.triu /
    torch.tril / torch.neg etc.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    from triton.compiler.errors import MLIRCompilationError
except Exception:
    MLIRCompilationError = None

from flag_gems.utils import get_device_properties, libentry

from .mm import mm as _mm

logger = logging.getLogger(__name__)

BLOCK_SIZE: tl.constexpr = 64
SLIDE_SIZE: tl.constexpr = 64

# Set when the ascend mm cannot be compiled on this toolchain: its dot hints
# produce IR the bundled bishengir rejects (CANN 9.2.1). The local GEMM stays
# in use for the rest of the process.
_MM_BROKEN = False
_MM_ERRORS = (
    (MLIRCompilationError,) if MLIRCompilationError is not None else (Exception,)
)

# Fallback for the vector-core count when the device properties are unavailable.
_DEFAULT_CORES = 40


@lru_cache(maxsize=1)
def _num_cores():
    """Vector-core count, the number of programs that run concurrently.

    The diagonal-block kernel below orders its serial row loop with a
    store -> tl.debug_barrier() -> load round trip through global memory.  That
    ordering only holds while every program gets its own core and runs to
    completion; once the grid exceeds the core count the extra programs are
    scheduled in a second wave and a later row's load reads X before the earlier
    row's store has retired, so the solve returns wrong values in a
    run-dependent pattern.  Measured on Ascend910B4 (vector_core_num=40): a grid
    of 40 programs is bit-stable, a grid of 41 is not, for every shape tested.
    """
    try:
        cores = int(getattr(get_device_properties(), "multi_processor_count", 0) or 0)
    except Exception:  # noqa: BLE001
        cores = 0
    return cores if cores > 0 else _DEFAULT_CORES


@libentry()
@triton.jit
def trsm_diag_single_kernel(
    A_ptr,
    X_ptr,
    k,
    row_start,
    row_end,
    stride_batch_a,
    stride_a,
    stride_batch_x,
    stride_x,
    n_col,
    n_batch,
    UNIT: tl.constexpr,
    UPPER: tl.constexpr,
    SLIDE_SIZE: tl.constexpr,
):
    """Solve one triangular diagonal block with a single kernel launch.

    One work item per (column slice, batch).  Rows are solved serially inside
    the kernel; a tl.debug_barrier() after each row store orders the subsequent
    row loads (the plain store->load read-after-write was measured as an
    intermittent race on triton-ascend, the barrier makes it deterministic).

    The work items are independent, so they are flattened onto a 1-D grid and a
    program walks its share of them.  The grid is capped at the core count by
    the caller: past that the barrier stops ordering the row loop (see
    _num_cores), and folding the surplus items into the loop is what keeps the
    launch correct without changing any arithmetic.
    """
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)

    block_rows = row_end - row_start

    for item in range(pid, n_col * n_batch, n_prog):
        pid_col = item % n_col
        pid_batch = item // n_col

        a_b = A_ptr + pid_batch * stride_batch_a
        x_b = X_ptr + pid_batch * stride_batch_x

        col_start = pid_col * SLIDE_SIZE
        col_offs = col_start + tl.arange(0, SLIDE_SIZE)
        col_mask = col_offs < k

        for i_idx in range(block_rows):
            if not UPPER:
                actual_i = row_start + i_idx
            else:
                actual_i = row_end - 1 - i_idx

            x_vals = tl.load(
                x_b + actual_i * stride_x + col_offs, mask=col_mask, other=0.0
            )

            if UPPER:
                for p_idx in range(i_idx):
                    actual_p = row_end - 1 - p_idx
                    a_val = tl.load(a_b + actual_i * stride_a + actual_p)
                    xp_vals = tl.load(
                        x_b + actual_p * stride_x + col_offs,
                        mask=col_mask,
                        other=0.0,
                    )
                    x_vals = x_vals - a_val * xp_vals
            else:
                for p_idx in range(i_idx):
                    actual_p = row_start + p_idx
                    a_val = tl.load(a_b + actual_i * stride_a + actual_p)
                    xp_vals = tl.load(
                        x_b + actual_p * stride_x + col_offs,
                        mask=col_mask,
                        other=0.0,
                    )
                    x_vals = x_vals - a_val * xp_vals

            if not UNIT:
                a_diag = tl.load(a_b + actual_i * stride_a + actual_i)
                x_vals = x_vals / a_diag

            tl.store(x_b + actual_i * stride_x + col_offs, x_vals, mask=col_mask)
            tl.debug_barrier()


GEMM_BLOCK_M: tl.constexpr = 64
GEMM_BLOCK_N: tl.constexpr = 64
GEMM_BLOCK_K: tl.constexpr = 64


@libentry()
@triton.jit
def trsm_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M,
    N,
    K,
    sa_b,
    sa_m,
    sa_k,
    sb_b,
    sb_m,
    sb_k,
    sc_b,
    sc_m,
    sc_n,
    SUBTRACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """C = A @ B, or C -= A @ B when SUBTRACT.

    Plain Triton dot, so the IR stays free of the TLE dot hints that the CANN
    9.2.1 bishengir cannot deserialize (the same bytecode failure that hits the
    ascend mm on that toolchain).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + pid_b * sa_b + offs_m[:, None] * sa_m + offs_k[None, :] * sa_k,
            mask=(offs_m < M)[:, None] & (offs_k < K)[None, :],
            other=0.0,
        )
        b = tl.load(
            B_ptr + pid_b * sb_b + offs_k[:, None] * sb_m + offs_n[None, :] * sb_k,
            mask=(offs_k < K)[:, None] & (offs_n < N)[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    c_offsets = C_ptr + pid_b * sc_b + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n
    c_mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    if SUBTRACT:
        acc = tl.load(c_offsets, mask=c_mask, other=0.0) - acc
    tl.store(c_offsets, acc.to(C_ptr.dtype.element_ty), mask=c_mask)


def _solve_diag_block(A, X, k, row_start, row_end, upper, unitriangular):
    batch = A.shape[0]
    n_col = triton.cdiv(k, SLIDE_SIZE)
    # Cap at the core count: beyond it the in-kernel barrier stops ordering the
    # serial row loop (see _num_cores), so the surplus work items are folded
    # into the kernel's item loop instead of onto the grid.
    grid = (min(n_col * batch, _num_cores()),)
    trsm_diag_single_kernel[grid](
        A,
        X,
        k,
        row_start,
        row_end,
        A.stride(0),
        A.stride(1),
        X.stride(0),
        X.stride(1),
        n_col,
        batch,
        unitriangular,
        upper,
        SLIDE_SIZE=SLIDE_SIZE,
    )


def _gemm(a, b, c, subtract):
    """Launch trsm_gemm_kernel over (M tiles, N tiles, batch)."""
    batch, M, K = a.shape
    N = b.shape[2]
    if M == 0 or N == 0 or K == 0:
        return
    grid = (
        triton.cdiv(M, GEMM_BLOCK_M),
        triton.cdiv(N, GEMM_BLOCK_N),
        batch,
    )
    trsm_gemm_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        SUBTRACT=subtract,
        BLOCK_M=GEMM_BLOCK_M,
        BLOCK_N=GEMM_BLOCK_N,
        BLOCK_K=GEMM_BLOCK_K,
    )


def _sub_view(X_view, update):
    """X_view = X_view - update via flag_gems.sub."""
    # Deferred import: flag_gems.ops is heavy and can be circular at import time.
    from flag_gems.ops import sub

    return sub(X_view, update)


def _update_block(A_view, X1_view, X2_view):
    """X2 -= A_view @ X1_view for every batch item.

    Prefer the tuned ascend mm; when this toolchain cannot compile it, fall back
    to the local hint-free GEMM (fused with the subtraction) for the process.
    """
    global _MM_BROKEN
    if not _MM_BROKEN:
        try:
            for b in range(A_view.shape[0]):
                update = _mm(A_view[b], X1_view[b])
                X2_view[b].copy_(_sub_view(X2_view[b], update))
            return
        except _MM_ERRORS:
            _MM_BROKEN = True
    _gemm(A_view, X1_view, X2_view, True)


def _mm_batched(a, b):
    """(batch, M, K) x (batch, K, N) -> (batch, M, N) in fp32."""
    global _MM_BROKEN
    batch = a.shape[0]
    M = a.shape[1]
    N = b.shape[2]
    out = torch.empty((batch, M, N), device=a.device, dtype=torch.float32)
    if not _MM_BROKEN:
        try:
            for i in range(batch):
                out[i] = _mm(a[i], b[i])
            return out
        except _MM_ERRORS:
            _MM_BROKEN = True
    _gemm(a, b, out, False)
    return out


def _blocked_trsm(A, B, upper, left, unitriangular):
    if not left:
        result = _blocked_trsm(
            A.mT.contiguous(),
            B.mT.contiguous(),
            not upper,
            True,
            unitriangular,
        )
        return result.mT.contiguous()

    A = A.contiguous()
    B = B.contiguous()

    if A.numel() == 0 or B.numel() == 0:
        return B.clone()

    if A.dim() == 2:
        return _blocked_trsm_impl(
            A.unsqueeze(0), B.unsqueeze(0), upper, unitriangular
        ).squeeze(0)

    return _blocked_trsm_impl(A, B, upper, unitriangular)


def _blocked_trsm_impl(A, B, upper, unitriangular):
    """A: (..., n, n), B: (..., n, k).  Returns X with A X = B."""
    n = A.shape[-1]
    k = B.shape[-1]
    batch_shape = A.shape[:-2]
    batch = 1
    for s in batch_shape:
        batch *= s

    A = A.reshape(batch, n, n)
    B = B.reshape(batch, n, k)

    X = B.clone().contiguous()
    A = A.contiguous()

    if n == 0 or k == 0:
        return X.reshape(*batch_shape, n, k)

    if upper:
        blocks = [(i, min(i + BLOCK_SIZE, n)) for i in range(0, n, BLOCK_SIZE)]
        for i_start, i_end in reversed(blocks):
            _solve_diag_block(A, X, k, i_start, i_end, True, unitriangular)
            if i_start > 0:
                _update_block(
                    A[:, :i_start, i_start:i_end],
                    X[:, i_start:i_end, :],
                    X[:, :i_start, :],
                )
    else:
        for i in range(0, n, BLOCK_SIZE):
            i_end = min(i + BLOCK_SIZE, n)

            _solve_diag_block(A, X, k, i, i_end, False, unitriangular)

            if i_end < n:
                _update_block(
                    A[:, i_end:, i:i_end],
                    X[:, i:i_end, :],
                    X[:, i_end:, :],
                )

    return X.reshape(*batch_shape, n, k)


class SolveTriangularFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, upper, left, unitriangular):
        logger.debug("GEMS_ASCEND LINALG_SOLVE_TRIANGULAR_FORWARD")
        ctx.upper = upper
        ctx.left = left
        ctx.unitriangular = unitriangular

        X = _blocked_trsm(A, B, upper, left, unitriangular)
        ctx.save_for_backward(A, X)
        return X

    @staticmethod
    def backward(ctx, grad_X):
        logger.debug("GEMS_ASCEND LINALG_SOLVE_TRIANGULAR_BACKWARD")
        # deferred imports: flag_gems.ops is heavy and may cause circular import
        from flag_gems.ops import neg, tril, triu

        A, X = ctx.saved_tensors
        upper = ctx.upper
        left = ctx.left
        unitriangular = ctx.unitriangular

        grad_A = None
        grad_B = None

        if ctx.needs_input_grad[0]:
            if left:
                C = _mm_batched(grad_X, X.mT.contiguous())
            else:
                C = _mm_batched(X.mT.contiguous(), grad_X)

            if unitriangular:
                d = -1 if not upper else 1
            else:
                d = 0
            if upper:
                grad_A = neg(triu(C, diagonal=d))
            else:
                grad_A = neg(tril(C, diagonal=d))

        if ctx.needs_input_grad[1]:
            if left:
                grad_B = _blocked_trsm(
                    A.mT.contiguous(), grad_X, not upper, True, False
                )
            else:
                grad_B = _blocked_trsm(A.mT.contiguous(), grad_X, upper, False, False)

        return grad_A, grad_B, None, None, None


def linalg_solve_triangular(A, B, *, upper=False, left=True, unitriangular=False):
    logger.debug("GEMS_ASCEND LINALG_SOLVE_TRIANGULAR")
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), "linalg_solve_triangular only supports float32 and float64"
    assert A.shape[-1] == A.shape[-2], "A must be square in its last two dimensions"

    return SolveTriangularFunction.apply(A, B, upper, left, unitriangular)


def linalg_solve_triangular_out(
    A, B, *, upper=False, left=True, unitriangular=False, out=None
):
    logger.debug("GEMS_ASCEND LINALG_SOLVE_TRIANGULAR_OUT")
    if out is None:
        return linalg_solve_triangular(
            A, B, upper=upper, left=left, unitriangular=unitriangular
        )

    result = SolveTriangularFunction.apply(A, B, upper, left, unitriangular)
    out.copy_(result)
    return out
