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
#
"""linalg_householder_product - single-pass reflector sweep in Triton.

Q = H(0) H(1) ... H(k-1) E, where E is the m-by-n identity embedding and
H(i) = I - tau[i] * v[i] v[i]^T.  One program owns (batch element, block of
BLOCK_N output columns); the tile stays in registers for the whole descending
reflector sweep, so each output element is written to global memory exactly
once.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_gems

logger = logging.getLogger(__name__)

# Launch parameters are chosen on the host: triton.autotune runs its own
# triton.testing.do_bench, whose cache-clearing path compiles a flag_gems
# zeros kernel with ENABLE_I64 and aborts on this backend
# ("<Pass-Options-Parser>: no such option enable_i64"), so autotune must not be
# used here at all.
_BLOCK_N_MAX = 32
_NUM_WARPS = 1


def _pick_block_n(n):
    bn = 1
    while bn < n and bn < _BLOCK_N_MAX:
        bn <<= 1
    return bn


@triton.jit
def _householder_product_kernel(
    A_ptr,
    tau_ptr,
    Q_ptr,
    M,
    N,
    K,
    a_batch_stride,
    q_batch_stride,
    tau_batch_stride,
    a_row_stride,
    a_col_stride,
    q_row_stride,
    q_col_stride,
    tau_elem_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Q = H(0) H(1) ... H(k-1) E, E = m-by-n identity embedding.

    One program owns (batch element, block of BLOCK_N output columns).  The
    tile lives in registers for the whole descending reflector sweep, so every
    output element is written to global memory exactly once.
    """
    pid = tl.program_id(0)
    num_col_blocks = tl.cdiv(N, BLOCK_N)
    pid_b = pid // num_col_blocks
    pid_c = pid % num_col_blocks

    c0 = pid_c * BLOCK_N
    cols = c0 + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    col_mask = cols < N
    x_mask = row_mask[:, None] & col_mask[None, :]

    # Identity embedding for this column block (1 where row == column).
    x = tl.where(rows[:, None] == cols[None, :], 1.0, 0.0)

    a_base = A_ptr + pid_b * a_batch_stride
    tau_base = tau_ptr + pid_b * tau_batch_stride

    # Column c depends only on reflectors 0..c, so the highest reflector that
    # can touch this column block is min(c0 + BLOCK_N - 1, K - 1).
    i_end = tl.minimum(c0 + BLOCK_N, K) - 1
    for i in range(i_end, -1, -1):
        tau_i = tl.load(tau_base + i * tau_elem_stride).to(tl.float32)
        a_col = tl.load(
            a_base + rows * a_row_stride + i * a_col_stride,
            mask=row_mask,
            other=0.0,
        )
        a_col = a_col.to(tl.float32)
        # v has exact zeros above i, a unit at i, A[r, i] below i.
        v = tl.where(rows > i, a_col, tl.where(rows == i, 1.0, 0.0))
        w = tl.sum(v[:, None] * x, axis=0)
        x = x - tau_i * (v[:, None] * w[None, :])

    q_ptrs = (
        Q_ptr
        + pid_b * q_batch_stride
        + rows[:, None] * q_row_stride
        + cols[None, :] * q_col_stride
    )
    tl.store(q_ptrs, x, mask=x_mask)


def run(A, tau):
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"linalg_householder_product only supports float32 and float64, got {A.dtype}"
    if A.dim() < 2:
        raise ValueError("A must be at least 2D")

    m = A.shape[-2]
    n = A.shape[-1]
    k = tau.shape[-1]

    if A.numel() == 0:
        return torch.empty(A.shape, dtype=A.dtype, device=A.device)
    if k == 0:
        # The empty product leaves the first n columns of the identity.
        identity = flag_gems.eye_m(m, n, dtype=torch.float32, device=A.device)
        identity = _cast_back(identity, A)
        if A.dim() == 2:
            return identity
        return identity.expand(A.shape).clone()

    out32 = torch.empty(A.shape, dtype=torch.float32, device=A.device)
    # GCU kernels have no 64-bit data-type support; the fp64 contract is served
    # by fp32 arithmetic (tolerance is atol=1e-4) with fp64 storage.
    A_w = A if A.dtype == torch.float32 else A.float()
    tau_w = tau if tau.dtype == torch.float32 else tau.float()
    if A.dim() > 2:
        # Flattening the batch dims below assumes they are dense; normalize
        # transposed/permuted batch layouts so the single batch stride is valid.
        A_w = A_w.contiguous()
        tau_w = tau_w.contiguous()

    if A.dim() == 2:
        batch = 1
        a_bs = 0
        tau_bs = 0
        q_bs = 0
    else:
        batch = 1
        for d in A.shape[:-2]:
            batch *= d
        a_bs = A_w.stride(-3)
        q_bs = out32.stride(-3)
        tau_bs = tau_w.stride(-2) if tau_w.dim() >= 2 else 0

    block_m = triton.next_power_of_2(max(m, 1))
    block_n = _pick_block_n(n)
    grid = (batch * triton.cdiv(n, block_n),)

    _householder_product_kernel[grid](
        A_w,
        tau_w,
        out32,
        m,
        n,
        k,
        a_bs,
        q_bs,
        tau_bs,
        A_w.stride(-2),
        A_w.stride(-1),
        out32.stride(-2),
        out32.stride(-1),
        tau_w.stride(-1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=_NUM_WARPS,
    )

    if A.dtype == torch.float32:
        return out32
    return out32.to(A.dtype)


# ---------------------------------------------------------------------------
# Backward
#
# With Q = H_0 H_1 ... H_{k-1} E (H_i = I - tau_i v_i v_i^T) the sensitivity of
# a scalar loss to reflector i is P_i = L_i^T G R_i^T, where G is the upstream
# gradient, L_i = H_0 ... H_{i-1} and R_i = H_{i+1} ... H_{k-1} E.  Then
#
#     grad_v_i   = -tau_i (P_i + P_i^T) v_i
#     grad_tau_i = -(v_i^T P_i v_i)
#
# Instead of materialising the m-by-m matrix P_i (a register tile quadratic in
# the row count), each program owns one reflector and evaluates the two
# matrix-vector products through the reflector products:
#
#     P_i v_i   = L_i^T (G (E^T R_i^T v_i))
#     P_i^T v_i = R_i (G^T (L_i v_i))
#
# Both are compositions of Householder applications to vectors, so a program
# only holds O(m) + O(m n) values.  The per-reflector gradients are
# independent, hence the grid is (batch, k).
# ---------------------------------------------------------------------------


@triton.jit
def _below_diagonal(rows, col):
    # The direct rows > program_id comparison produced an upper-triangular
    # gradient on Enflame S60. Use the positive part of the signed distance
    # for both the reflector and its gradient.
    return tl.maximum(rows - col, 0) != 0


@triton.jit
def _load_reflector(a_base, rows, row_mask, idx, a_row_stride, a_col_stride):
    """Column ``idx`` of the geqrf output as an implicit Householder vector.

    ``v[idx] = 1`` (the unit diagonal is not stored in ``A``), entries above
    the diagonal are zero and entries below it are ``A[rows > idx, idx]``.
    """
    col = tl.load(
        a_base + rows * a_row_stride + idx * a_col_stride,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)
    return tl.where(_below_diagonal(rows, idx), col, tl.where(rows == idx, 1.0, 0.0))


@triton.jit
def _apply_reflector(
    x,
    a_base,
    tau_base,
    rows,
    row_mask,
    idx,
    a_row_stride,
    a_col_stride,
    tau_elem_stride,
):
    """``x <- (I - tau_idx v_idx v_idx^T) x`` in fp32."""
    v = _load_reflector(a_base, rows, row_mask, idx, a_row_stride, a_col_stride)
    t = tl.load(tau_base + idx * tau_elem_stride).to(tl.float32)
    return x - t * tl.sum(v * x) * v


@triton.jit
def _householder_product_backward_kernel(
    A_ptr,
    tau_ptr,
    grad_ptr,
    grad_A_ptr,
    grad_tau_ptr,
    M,
    N,
    K,
    a_batch_stride,
    tau_batch_stride,
    grad_batch_stride,
    grad_A_batch_stride,
    grad_tau_batch_stride,
    a_row_stride,
    a_col_stride,
    grad_row_stride,
    grad_col_stride,
    grad_A_row_stride,
    grad_A_col_stride,
    tau_elem_stride,
    grad_tau_elem_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    j = tl.program_id(1)

    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    diag = rows[:, None] == cols[None, :]

    a_base = A_ptr + pid_b * a_batch_stride
    tau_base = tau_ptr + pid_b * tau_batch_stride
    grad_base = grad_ptr + pid_b * grad_batch_stride

    # One tile of the upstream gradient; both matrix-vector products below are
    # reductions of this tile along one of its two axes.
    grad_tile = tl.load(
        grad_base + rows[:, None] * grad_row_stride + cols[None, :] * grad_col_stride,
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    v_j = _load_reflector(a_base, rows, row_mask, j, a_row_stride, a_col_stride)
    tau_j = tl.load(tau_base + j * tau_elem_stride).to(tl.float32)

    # w = L_j v_j = H_0 H_1 ... H_{j-1} v_j (H_{j-1} acts first).
    w = v_j
    for t in range(0, j):
        w = _apply_reflector(
            w,
            a_base,
            tau_base,
            rows,
            row_mask,
            j - 1 - t,
            a_row_stride,
            a_col_stride,
            tau_elem_stride,
        )

    # b = G^T w; embed it into the row space as E b before applying R_j.
    b = tl.sum(grad_tile * w[:, None], axis=0)
    eb = tl.sum(tl.where(diag, b[None, :], 0.0), axis=1)

    n_right = K - 1 - j

    # P_j^T v_j = R_j b = H_{j+1} ... H_{k-1} (E b) (H_{k-1} acts first).
    ptv = eb
    for t in range(0, n_right):
        ptv = _apply_reflector(
            ptv,
            a_base,
            tau_base,
            rows,
            row_mask,
            K - 1 - t,
            a_row_stride,
            a_col_stride,
            tau_elem_stride,
        )

    # y = R_j^T v_j = H_{k-1} ... H_{j+1} v_j (H_{j+1} acts first).
    y = v_j
    for t in range(0, n_right):
        y = _apply_reflector(
            y,
            a_base,
            tau_base,
            rows,
            row_mask,
            j + 1 + t,
            a_row_stride,
            a_col_stride,
            tau_elem_stride,
        )

    # a = E^T y, the n-vector R_j^T v_j restricted to the active columns.
    a = tl.sum(tl.where(diag, y[:, None], 0.0), axis=0)

    # P_j v_j = L_j^T (G a) = H_{j-1} ... H_0 (G a) (H_0 acts first).
    u = tl.sum(grad_tile * a[None, :], axis=1)
    for t in range(0, j):
        u = _apply_reflector(
            u,
            a_base,
            tau_base,
            rows,
            row_mask,
            t,
            a_row_stride,
            a_col_stride,
            tau_elem_stride,
        )

    grad_v = -tau_j * (u + ptv)
    grad_t = -tl.sum(v_j * u)

    grad_A_ptrs = (
        grad_A_ptr
        + pid_b * grad_A_batch_stride
        + rows * grad_A_row_stride
        + j * grad_A_col_stride
    )
    # Only the strictly-lower part of column j is an input of the forward; the
    # diagonal is the implicit unit entry and the entries above it are unused.
    grad_col = tl.where(_below_diagonal(rows, j), grad_v, 0.0)
    tl.store(grad_A_ptrs, grad_col, mask=row_mask)
    tl.store(
        grad_tau_ptr + pid_b * grad_tau_batch_stride + j * grad_tau_elem_stride,
        grad_t,
    )


def _backward_num_warps(block_m, block_n):
    elems = block_m * block_n
    if elems >= 8192:
        return 8
    if elems >= 2048:
        return 4
    if elems >= 512:
        return 2
    return 1


def _cast_back(out, ref):
    if ref.dtype == torch.float32:
        return out
    return out.to(ref.dtype)


def linalg_householder_product_backward(grad, A, tau):
    """First-order gradients of ``linalg_householder_product(A, tau)``.

    Args:
        grad: upstream gradient with the shape of ``Q``, (..., m, n).
        A: (..., m, n) geqrf output holding the Householder vectors.
        tau: (..., k) Householder scalars, ``k <= n <= m``.

    Returns:
        ``(grad_A, grad_tau)`` with the shapes and dtypes of ``A`` and ``tau``.
        Only the strictly-lower part of ``grad_A`` and the first ``k`` columns
        of it are non-zero, matching the inputs the forward actually reads.
    """
    logger.debug("GEMS_ENFLAME LINALG_HOUSEHOLDER_PRODUCT_BACKWARD")
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"linalg_householder_product only supports float32 and float64, got {A.dtype}"
    if A.dim() < 2:
        raise ValueError("A must be at least 2D")

    m = A.shape[-2]
    n = A.shape[-1]
    k = tau.shape[-1]

    grad_A = torch.zeros(A.shape, dtype=torch.float32, device=A.device)
    grad_tau = torch.zeros(tau.shape, dtype=torch.float32, device=A.device)
    if A.numel() == 0 or tau.numel() == 0 or m == 0 or n == 0 or k == 0:
        return _cast_back(grad_A, A), _cast_back(grad_tau, tau)

    # Match the forward's fp64 contract: compute in fp32, store in the input
    # dtype.  The casts also make strided inputs contiguous, so the strides
    # below describe the tensors the kernel actually reads.
    A_w = A if A.dtype == torch.float32 else A.float()
    tau_w = tau if tau.dtype == torch.float32 else tau.float()
    grad_w = grad if grad.dtype == torch.float32 else grad.float()
    if A.dim() > 2:
        # Flattening the batch dims assumes dense batch strides; materialize
        # transposed/permuted batch layouts so one batch stride is valid.
        A_w = A_w.contiguous()
        tau_w = tau_w.contiguous()
        grad_w = grad_w.contiguous()

    if A.dim() == 2:
        batch = 1
        a_bs = tau_bs = g_bs = ga_bs = gt_bs = 0
        a_rs, a_cs = A_w.stride(-2), A_w.stride(-1)
    else:
        batch = 1
        for d in A.shape[:-2]:
            batch *= d
        a_bs = A_w.stride(-3)
        tau_bs = tau_w.stride(-2) if tau_w.dim() >= 2 else 0
        g_bs = grad_w.stride(-3)
        ga_bs = grad_A.stride(-3)
        gt_bs = grad_tau.stride(-2) if grad_tau.dim() >= 2 else 0
        a_rs, a_cs = A_w.stride(-2), A_w.stride(-1)

    block_m = triton.next_power_of_2(max(m, 1))
    block_n = triton.next_power_of_2(max(n, 1))
    grid = (batch, k)

    _householder_product_backward_kernel[grid](
        A_w,
        tau_w,
        grad_w,
        grad_A,
        grad_tau,
        m,
        n,
        k,
        a_bs,
        tau_bs,
        g_bs,
        ga_bs,
        gt_bs,
        a_rs,
        a_cs,
        grad_w.stride(-2),
        grad_w.stride(-1),
        grad_A.stride(-2),
        grad_A.stride(-1),
        tau_w.stride(-1),
        grad_tau.stride(-1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=_backward_num_warps(block_m, block_n),
    )

    return _cast_back(grad_A, A), _cast_back(grad_tau, tau)


class _HouseholderProductFunction(torch.autograd.Function):
    """Autograd node for ``linalg_householder_product``.

    ATen registers no ``linalg_householder_product_backward`` schema: native
    PyTorch differentiates the forward with the engine-generated
    ``HouseholderProductBackward0`` node.  Because FlagGems serves the forward
    from a device-key kernel, that formula has to be supplied here explicitly;
    the gradient itself is computed by the Triton kernel above.
    """

    @staticmethod
    def forward(ctx, A, tau):
        # Autograd runs forward with grad mode disabled, so re-entering
        # ``run`` here cannot recurse into ``apply``.
        ctx.save_for_backward(A, tau)
        return run(A, tau)

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None
        A, tau = ctx.saved_tensors
        grad_A, grad_tau = linalg_householder_product_backward(grad, A, tau)
        needs_A, needs_tau = ctx.needs_input_grad
        return (
            grad_A if needs_A else None,
            grad_tau if needs_tau else None,
        )


def linalg_householder_product(A, tau):
    """Computes the product of Householder matrices (orgqr).

    Given the output of torch.geqrf (Householder vectors A and scalars tau),
    computes Q = H(0) * H(1) * ... * H(k-1), where
    H(i) = I - tau[i] * v[i] * v[i]^T.

    Args:
        A: Input matrix of shape (..., m, n) containing Householder vectors.
        tau: Vector of shape (..., k) where k <= n.

    Returns:
        Q: Orthogonal matrix of shape (..., m, n).
    """
    logger.debug("GEMS_ENFLAME_GCU400 LINALG_HOUSEHOLDER_PRODUCT")
    if torch.is_grad_enabled() and (A.requires_grad or tau.requires_grad):
        return _HouseholderProductFunction.apply(A, tau)
    return run(A, tau)


__all__ = ["linalg_householder_product", "linalg_householder_product_backward", "run"]
