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

"""XPU override for ``torch.linalg.eigh`` / ``aten::_linalg_eigh``.

The generic round-robin Jacobi kernels refine the vector row mask with a
scalar validity predicate (``(rows < N) & valid``).  On this XPU Triton
backend a mask built from a vector comparison and a scalar predicate is
miscompiled: the masked stores ignore the predicate for replicated / tail
lanes and write past the end of the WORK and V buffers (corrupting the
adjacent CS buffer), and small masks store duplicated lanes.  Together with
the generic ``tl.load(..., mask=...)`` issuing tail addresses on XPU, every
matrix order except N == 64 produced wrong eigenpairs.

The override keeps the generic driver, the 2x2 / trivial paths, the complex
real-embedding kernels and the autograd backward, and replaces the real
Jacobi kernels so that:

* masks only ever compare a vector against ``N``;
* loads clamp their index and stay unmasked;
* for odd ``N`` the dummy round-robin pair is mapped to the one real index
  that is idle in that step, applying the identity rotation to an untouched
  row/column instead of racing against a live one.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_eigh import (
    _complex_eigh_pick_kernel,
    _complex_to_real_embedding_kernel,
    _eig_2x2_kernel,
    _eigh_backward_launch,
    _symmetrise_by_uplo,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _jacobi_eigh_global_init_kernel(
    A,
    WORK,
    V,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_V: tl.constexpr,
):
    """Copy A into the working buffer and initialise V to the identity."""
    batch = tl.program_id(0)
    r = tl.arange(0, BLOCK_N)
    c = tl.arange(0, BLOCK_N)
    rr = r[:, None]
    cc = c[None, :]
    mask = (rr < N) & (cc < N)
    a_base = A + batch * N * N
    w_base = WORK + batch * N * N
    v_base = V + batch * N * N
    rr_safe = tl.minimum(rr, N - 1)
    cc_safe = tl.minimum(cc, N - 1)
    val = tl.load(a_base + rr_safe * N + cc_safe)
    tl.store(w_base + rr * N + cc, val, mask=mask)
    if COMPUTE_V:
        ident = tl.where(rr == cc, 1.0, 0.0)
        tl.store(v_base + rr * N + cc, ident, mask=mask)


@libentry()
@triton.jit
def _jacobi_eigh_global_cs_kernel(
    WORK,
    CS,
    N,
    STEP,
    ROUND: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Read the rotation parameters (c, s) for one round-robin pair."""
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    ring = ROUND - 1
    pos_p = pair
    pos_q = ROUND - 1 - pair
    p = tl.where(pos_p == 0, 0, ((pos_p + ring - STEP - 1) % ring) + 1)
    q = tl.where(pos_q == 0, 0, ((pos_q + ring - STEP - 1) % ring) + 1)
    valid = (p < N) & (q < N)
    swap = p > q
    p2 = tl.where(swap, q, p)
    q2 = tl.where(swap, p, q)
    idle = tl.where(p < N, p, q)
    p2 = tl.where(valid, p2, idle)
    q2 = tl.where(valid, q2, idle)

    w_base = WORK + batch * N * N
    diag_p = tl.load(w_base + p2 * N + p2)
    diag_q = tl.load(w_base + q2 * N + q2)
    off = tl.load(w_base + p2 * N + q2)
    abs_off = tl.abs(off)
    eps = 1.0e-20
    threshold = 1.0e-7 * tl.sqrt(tl.abs(diag_p * diag_q) + eps)
    active = (abs_off > threshold) & valid

    safe_off = tl.where(active, off, 1.0)
    tau = (diag_q - diag_p) / (2.0 * safe_off)
    sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
    t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    crot = tl.rsqrt(1.0 + t * t)
    srot = t * crot
    crot = tl.where(active, crot, 1.0)
    srot = tl.where(active, srot, 0.0)

    cs_base = CS + batch * (ROUND // 2) * 2
    tl.store(cs_base + pair * 2 + 0, crot)
    tl.store(cs_base + pair * 2 + 1, srot)


@libentry()
@triton.jit
def _jacobi_eigh_global_col_kernel(
    WORK,
    V,
    CS,
    N,
    STEP,
    ROUND: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_V: tl.constexpr,
):
    """Apply the right rotation A := A J and accumulate V := V J."""
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    rows = tl.arange(0, BLOCK_N)
    ring = ROUND - 1
    pos_p = pair
    pos_q = ROUND - 1 - pair
    p = tl.where(pos_p == 0, 0, ((pos_p + ring - STEP - 1) % ring) + 1)
    q = tl.where(pos_q == 0, 0, ((pos_q + ring - STEP - 1) % ring) + 1)
    valid = (p < N) & (q < N)
    swap = p > q
    p2 = tl.where(swap, q, p)
    q2 = tl.where(swap, p, q)
    idle = tl.where(p < N, p, q)
    p2 = tl.where(valid, p2, idle)
    q2 = tl.where(valid, q2, idle)

    cs_base = CS + batch * (ROUND // 2) * 2
    crot = tl.load(cs_base + pair * 2 + 0)
    srot = tl.load(cs_base + pair * 2 + 1)

    row_mask = rows < N
    row_safe = tl.minimum(rows, N - 1)
    w_base = WORK + batch * N * N
    v_base = V + batch * N * N
    col_p = tl.load(w_base + row_safe * N + p2)
    col_q = tl.load(w_base + row_safe * N + q2)
    new_col_p = crot * col_p - srot * col_q
    new_col_q = srot * col_p + crot * col_q
    tl.store(w_base + rows * N + p2, new_col_p, mask=row_mask)
    tl.store(w_base + rows * N + q2, new_col_q, mask=row_mask)

    if COMPUTE_V:
        vp = tl.load(v_base + row_safe * N + p2)
        vq = tl.load(v_base + row_safe * N + q2)
        tl.store(v_base + rows * N + p2, crot * vp - srot * vq, mask=row_mask)
        tl.store(v_base + rows * N + q2, srot * vp + crot * vq, mask=row_mask)


@libentry()
@triton.jit
def _jacobi_eigh_global_row_kernel(
    WORK,
    CS,
    N,
    STEP,
    ROUND: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Apply the left rotation A := J^T A to complete one similarity step."""
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    cols = tl.arange(0, BLOCK_N)
    ring = ROUND - 1
    pos_p = pair
    pos_q = ROUND - 1 - pair
    p = tl.where(pos_p == 0, 0, ((pos_p + ring - STEP - 1) % ring) + 1)
    q = tl.where(pos_q == 0, 0, ((pos_q + ring - STEP - 1) % ring) + 1)
    valid = (p < N) & (q < N)
    swap = p > q
    p2 = tl.where(swap, q, p)
    q2 = tl.where(swap, p, q)
    idle = tl.where(p < N, p, q)
    p2 = tl.where(valid, p2, idle)
    q2 = tl.where(valid, q2, idle)

    cs_base = CS + batch * (ROUND // 2) * 2
    crot = tl.load(cs_base + pair * 2 + 0)
    srot = tl.load(cs_base + pair * 2 + 1)

    col_mask = cols < N
    col_safe = tl.minimum(cols, N - 1)
    w_base = WORK + batch * N * N
    row_p = tl.load(w_base + p2 * N + col_safe)
    row_q = tl.load(w_base + q2 * N + col_safe)
    new_row_p = crot * row_p - srot * row_q
    new_row_q = srot * row_p + crot * row_q
    tl.store(w_base + p2 * N + cols, new_row_p, mask=col_mask)
    tl.store(w_base + q2 * N + cols, new_row_q, mask=col_mask)


@libentry()
@triton.jit
def _jacobi_eigh_extract_diag_kernel(
    WORK,
    W,
    N,
    BLOCK_N: tl.constexpr,
):
    """Copy the diagonal of the converged working matrix into the eigenvalues."""
    batch = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    rows_safe = tl.minimum(rows, N - 1)
    val = tl.load(WORK + batch * N * N + rows_safe * N + rows_safe)
    tl.store(W + batch * N + rows, val, mask=mask)


@libentry()
@triton.jit
def _jacobi_eigh_sort_kernel(
    W_IN,
    V_IN,
    W_OUT,
    V_OUT,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sort eigenvalues ascending and permute eigenvector columns to match."""
    batch = tl.program_id(0)
    col = tl.program_id(1)
    rows = tl.arange(0, BLOCK_N)
    row_mask = rows < N
    rows_safe = tl.minimum(rows, N - 1)

    eval_col = tl.load(W_IN + batch * N + col)
    rank = tl.full((), 0, dtype=tl.int32)
    for other in tl.static_range(0, BLOCK_N):
        other_safe = tl.minimum(other, N - 1)
        val = tl.load(W_IN + batch * N + other_safe)
        eval_other = tl.where(other < N, val, 1.0e38)
        rank += (
            (eval_other < eval_col) | ((eval_other == eval_col) & (other < col))
        ).to(tl.int32)

    vec = tl.load(V_IN + batch * N * N + rows_safe * N + col)
    tl.store(W_OUT + batch * N + rank, eval_col)
    tl.store(V_OUT + batch * N * N + rows * N + rank, vec, mask=row_mask)


def _jacobi_eigh_real(A, n, compute_v=True):
    """Real symmetric eigendecomposition via the round-robin Jacobi path."""
    batch = A.shape[0]
    block_n = triton.next_power_of_2(n)
    sweeps = 14 if n <= 17 else 12

    W = torch.empty((batch, n), dtype=torch.float32, device=A.device)
    if compute_v:
        V = torch.empty((batch, n, n), dtype=torch.float32, device=A.device)
    else:
        V = torch.empty((1,), dtype=torch.float32, device=A.device)

    round_n = n if n % 2 == 0 else n + 1
    half = round_n // 2
    work = torch.empty((batch, n, n), dtype=torch.float32, device=A.device)
    cs = torch.empty((batch, half, 2), dtype=torch.float32, device=A.device)
    with torch_device_fn.device(A.device):
        _jacobi_eigh_global_init_kernel[(batch,)](
            A, work, V, N=n, BLOCK_N=block_n, COMPUTE_V=compute_v, num_warps=4
        )
        for _ in range(sweeps):
            for step in range(round_n - 1):
                _jacobi_eigh_global_cs_kernel[(batch, half)](
                    work,
                    cs,
                    n,
                    step,
                    ROUND=round_n,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
                _jacobi_eigh_global_col_kernel[(batch, half)](
                    work,
                    V,
                    cs,
                    n,
                    step,
                    ROUND=round_n,
                    BLOCK_N=block_n,
                    COMPUTE_V=compute_v,
                    num_warps=4,
                )
                _jacobi_eigh_global_row_kernel[(batch, half)](
                    work,
                    cs,
                    n,
                    step,
                    ROUND=round_n,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
        _jacobi_eigh_extract_diag_kernel[(batch,)](
            work, W, n, BLOCK_N=block_n, num_warps=4
        )
    Ws = W

    W_sorted = torch.empty_like(Ws)
    if compute_v:
        V_sorted = torch.empty_like(V)
        with torch_device_fn.device(A.device):
            _jacobi_eigh_sort_kernel[(batch, n)](
                Ws, V, W_sorted, V_sorted, N=n, BLOCK_N=block_n, num_warps=1
            )
        return W_sorted, V_sorted
    else:
        W_sorted, _ = Ws.sort(dim=-1)
        V_dummy = torch.empty((0,), dtype=torch.float32, device=A.device)
        return W_sorted, V_dummy


def _jacobi_eigh_complex(A, n, compute_v=True):
    """Complex Hermitian eigendecomposition via real embedding."""
    batch = A.shape[0]
    a_ri = torch.view_as_real(A.contiguous()).reshape(batch, n, n, 2)
    real_n = 2 * n
    R = torch.empty((batch, real_n, real_n), dtype=torch.float32, device=A.device)
    block_embed = triton.next_power_of_2(4 * n * n)
    with torch_device_fn.device(A.device):
        _complex_to_real_embedding_kernel[(batch,)](
            a_ri, R, M=n, N=n, BLOCK_SIZE=block_embed, num_warps=1
        )

    W_real, V_real = _jacobi_eigh_real(R, real_n, compute_v=compute_v)

    w_idx = torch.arange(0, n, device=A.device) * 2
    W = W_real[..., w_idx]

    if not compute_v:
        V_dummy = torch.empty((0,), dtype=A.dtype, device=A.device)
        return W, V_dummy

    V_f32 = torch.empty((batch, n, n), dtype=torch.complex64, device=A.device)
    v_ri = torch.view_as_real(V_f32.contiguous()).reshape(batch, n, n, 2)
    block_n = triton.next_power_of_2(n)
    with torch_device_fn.device(A.device):
        _complex_eigh_pick_kernel[(batch,)](
            W_real,
            V_real,
            W,
            v_ri,
            N=n,
            REAL_N=real_n,
            BLOCK_N=block_n,
            num_warps=1,
        )
    V = V_f32.to(A.dtype)
    return W, V


class _EighBackward(torch.autograd.Function):
    """Autograd entry that gives ``linalg_eigh`` its first-order gradient."""

    @staticmethod
    def forward(ctx, A, UPLO, compute_v):
        eigenvalues, eigenvectors = linalg_eigh(A, UPLO=UPLO, compute_v=compute_v)
        ctx.save_for_backward(eigenvalues, eigenvectors)
        ctx.compute_v = compute_v
        return eigenvalues, eigenvectors

    @staticmethod
    def backward(ctx, grad_w, grad_v):
        w, v = ctx.saved_tensors
        if not ctx.compute_v:
            raise NotImplementedError(
                "linalg_eigh backward requires compute_v=True: the eigenvalue "
                "gradient is V diag(grad_w) V^H and the forward returned no V."
            )
        if w.is_complex() or v.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented: the "
                "eigenvectors are defined only up to a complex phase, so a "
                "general eigenvector gradient is ill-defined (native ATen raises "
                "the same contract error)."
            )
        if grad_v is not None and grad_v.numel() == 0:
            grad_v = None
        if grad_w is None and grad_v is None:
            return None, None, None
        return (
            _eigh_backward_launch(grad_w, grad_v, w, v),
            None,
            None,
        )


def linalg_eigh(A, UPLO="L", compute_v=True):
    """Eigenvalue decomposition of symmetric/Hermitian matrices on device."""
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGH")

    if (
        torch.is_grad_enabled()
        and A.requires_grad
        and (A.is_floating_point() or A.is_complex())
    ):
        if A.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented: the "
                "eigenvectors are defined only up to a complex phase, so a "
                "general eigenvector gradient is ill-defined (native ATen raises "
                "the same contract error at backward time)."
            )
        return _EighBackward.apply(A, UPLO, compute_v)

    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input matrix must be square, got shape {A.shape}")

    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    out_dtype = A.dtype
    is_complex = A.is_complex()

    empty_v = lambda: torch.empty((0,), dtype=out_dtype, device=A.device)

    if n < 2:
        diag = A.diagonal(dim1=-2, dim2=-1).clone()
        if is_complex:
            w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
            eigenvalues = diag.real.to(w_dtype)
        else:
            eigenvalues = diag.to(out_dtype)
        if not compute_v:
            return eigenvalues, empty_v()
        eye = torch.zeros((n, n), dtype=torch.float32, device=A.device)
        if n:
            eye[0, 0] = 1.0
        eye_shape = (*batch_shape, n, n)
        eigenvectors = eye.expand(eye_shape).contiguous().to(out_dtype)
        return eigenvalues, eigenvectors

    A_sym = _symmetrise_by_uplo(A, UPLO)

    if not is_complex and out_dtype in (torch.float16, torch.bfloat16):
        A_sym = A_sym.to(torch.float32)

    if n == 2 and not is_complex:
        A_flat = A_sym.reshape(-1, 2, 2)
        eigenvalues = torch.zeros(
            A_flat.shape[0], 2, dtype=A_flat.dtype, device=A_flat.device
        )
        eigenvectors = torch.zeros_like(A_flat)
        grid = (A_flat.shape[0],)
        with torch_device_fn.device(A_sym.device):
            _eig_2x2_kernel[grid](
                A_flat,
                eigenvalues,
                eigenvectors,
                A_flat.shape[0],
                A_flat.stride(0),
                eigenvalues.stride(0),
                eigenvectors.stride(0),
            )

        eigenvalues = eigenvalues.reshape(*batch_shape, 2)
        if not compute_v:
            return eigenvalues.to(out_dtype), empty_v()

        eigenvectors = eigenvectors.reshape(*batch_shape, 2, 2)
    else:
        A_flat = A_sym.reshape(-1, n, n)
        if is_complex:
            W, V = _jacobi_eigh_complex(A_flat, n, compute_v=compute_v)
        else:
            W, V = _jacobi_eigh_real(A_flat, n, compute_v=compute_v)
        eigenvalues = W.reshape(*batch_shape, n)
        if compute_v:
            eigenvectors = V.reshape(*batch_shape, n, n)
        else:
            eigenvectors = empty_v()

    if is_complex:
        w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
        eigenvalues = eigenvalues.to(w_dtype)
    else:
        eigenvalues = eigenvalues.to(out_dtype)
        if compute_v:
            eigenvectors = eigenvectors.to(out_dtype)

    return eigenvalues, eigenvectors


def _linalg_eigh(inp, UPLO="L", compute_v=True):
    """Eigenvalue decomposition entry that honours ``compute_v``."""
    logger.debug("GEMS_KUNLUNXIN _LINALG_EIGH")
    w, v = linalg_eigh(inp, UPLO=UPLO, compute_v=compute_v)
    return w, v
