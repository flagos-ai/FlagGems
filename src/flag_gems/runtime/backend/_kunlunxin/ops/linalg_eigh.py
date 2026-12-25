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

"""Kunlunxin specialization of linalg_eigh and its first-order backward.

The XPU Triton compiler bound on kunlunxin limits the pipeline events a kernel
may schedule (``pipeline event id 64 exceeds the limit 64 for xpu_arch 3``).
Every ``tl.dot`` consumes that budget, so the generic backward kernels (two or
three dots) cannot compile.  This module launches a plan of one-dot kernels.

The same backend miscompiles the generic global-memory Jacobi update kernels
(their column / V-accumulation / row passes write wrong values even when the
identical kernel is recompiled in isolation), so the forward uses a flat
double-buffered Jacobi that reads and writes whole matrices element-by-element.
In addition, the flat Jacobi update handles odd orders safely: the dummy pair
of a round-robin step is masked out before any load.

Shared with :mod:`flag_gems.ops.linalg_eigh` are the shape checks, triangle
symmetrisation, 2x2 kernel, trivial orders, complex real embedding and the
tiled backward matmul.  The complex recovery, sorting, and V / grad_v padding
also have backend-specific implementations here for the limits above.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_eigh import (
    _EIGH_BWD_FUSED_MAX_N as _COMMON_EIGH_BWD_FUSED_MAX_N,
)
from flag_gems.ops.linalg_eigh import (
    _EIGH_BWD_TILE,
    _as_2d,
    _as_3d,
    _complex_to_real_embedding_kernel,
    _eigh_bwd_mm_kernel,
    _jacobi_eigh_extract_diag_kernel,
)
from flag_gems.ops.linalg_eigh import _symmetrise_by_uplo as _common_symmetrise_by_uplo
from flag_gems.ops.linalg_eigh import linalg_eigh as _common_linalg_eigh
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Re-exported for test introspection; the one-dot plan is independent of the
# generic fused/tiled cutoff.
_EIGH_BWD_FUSED_MAX_N = _COMMON_EIGH_BWD_FUSED_MAX_N

# Element block of the flat (one-dimensional) inner-matrix pass.  The padded
# order is a multiple of 16, so ``order * order`` is a multiple of 256 and this
# block divides it exactly (no mask is needed).
_EIGH_BWD_ELEMS = 256


def _symmetrise_by_uplo(A, UPLO):
    """Build the full symmetric/Hermitian matrix from the chosen triangle.

    Real inputs use the generic helper unchanged.  For complex inputs the
    kunlunxin eager wrapper rejects bool -> complex casts when multiplying by
    the triangle mask, so multiply by an equivalent real 0/1 mask instead.
    """
    if not A.is_complex():
        return _common_symmetrise_by_uplo(A, UPLO)

    n = A.shape[-1]
    idx = torch.arange(n, device=A.device)
    if UPLO == "U":
        tri_mask = idx[None, :] >= idx[:, None]
    else:
        tri_mask = idx[None, :] <= idx[:, None]
    tri = A * tri_mask.to(A.real.dtype)
    sym = tri + tri.mH
    # The diagonal was mirrored (doubled); restore it from the triangle value.
    sym = sym.clone()
    sym.diagonal(dim1=-2, dim2=-1).copy_(tri.diagonal(dim1=-2, dim2=-1))
    return sym


# ---------------------------------------------------------------------------
# kunlunxin flat Jacobi.
#
# The generic global-memory Jacobi corrupts data on the kunlunxin XPU backend:
# its column / V-accumulation / row update kernels write wrong values even when
# the identical kernel is recompiled as a fresh function in a standalone probe
# (verified against a CPU replica; the rotation-parameter kernel itself is
# correct).  The flat variant applies the same round-robin rotations but reads
# and writes whole matrices element-by-element from global memory (double
# buffered), a pattern the backend lowers correctly.
#
# Per step the host stores, for every index x, coefficients (a_x, b_x, ref_x)
# such that one similarity step is
#
#     out[i, j] = a_j * (a_i * W[i, j] + b_i * W[ref_i, j])
#               + b_j * (a_i * W[i, ref_j] + b_i * W[ref_i, ref_j])
#     V'[i, j]  = a_j * V[i, j] + b_j * V[i, ref_j]
#
# For the first index p of a rotation: (a, b, ref) = (c, -s, q); for q:
# (c, +s, p); for an unpaired index: (1, 0, x).
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _eigh_flat_init_kernel(
    A,
    W,
    V,
    NN: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    m = o < NN
    a = tl.load(A + b * NN + o, mask=m, other=0.0).to(tl.float32)
    tl.store(W + b * NN + o, a, mask=m)
    # identity in row-major n x n: the diagonal is o = i * (N + 1)
    v = tl.where(o % (N + 1) == 0, 1.0, 0.0)
    tl.store(V + b * NN + o, v, mask=m)


@libentry()
@triton.jit
def _eigh_flat_prep_kernel(
    PA,
    PB,
    PREF,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.arange(0, BLOCK_N)
    tl.store(PA + b * BLOCK_N + r, tl.full((BLOCK_N,), 1.0, dtype=tl.float32))
    tl.store(PB + b * BLOCK_N + r, tl.zeros((BLOCK_N,), dtype=tl.float32))
    tl.store(PREF + b * BLOCK_N + r, r)


@libentry()
@triton.jit
def _eigh_flat_cs_kernel(
    W,
    PA,
    PB,
    PREF,
    N,
    STEP,
    ROUND: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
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
    # Odd orders add a dummy index equal to N, which the round-robin pairs with
    # one real index.  Every index (including N, which fits in BLOCK_N because
    # an odd order is never a power of two) is written by exactly one pair per
    # step, so the dummy pair stores identity coefficients for its real index
    # and the unused slot N.  (Masked scalar loads/stores are unreliable on
    # this backend.)
    p_w = tl.where(p2 < N, p2, 0)
    q_w = tl.where(q2 < N, q2, 0)
    p_idx = tl.where(p2 < N, p2, N)
    q_idx = tl.where(q2 < N, q2, N)

    w_base = W + b * N * N
    diag_p_raw = tl.load(w_base + p_w * N + p_w)
    diag_q_raw = tl.load(w_base + q_w * N + q_w)
    off_raw = tl.load(w_base + p_w * N + q_w)
    diag_p = tl.where(valid, diag_p_raw, 1.0)
    diag_q = tl.where(valid, diag_q_raw, 1.0)
    off = tl.where(valid, off_raw, 0.0)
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

    p_ref = tl.where(valid, q_idx, p_idx)
    q_ref = tl.where(valid, p_idx, q_idx)
    pa_base = PA + b * BLOCK_N
    pb_base = PB + b * BLOCK_N
    pref_base = PREF + b * BLOCK_N
    tl.store(pa_base + p_idx, crot)
    tl.store(pb_base + p_idx, -srot)
    tl.store(pref_base + p_idx, p_ref)
    tl.store(pa_base + q_idx, crot)
    tl.store(pb_base + q_idx, srot)
    tl.store(pref_base + q_idx, q_ref)


@libentry()
@triton.jit
def _eigh_flat_rotate_kernel(
    WIN,
    VIN,
    WOUT,
    VOUT,
    PA,
    PB,
    PREF,
    NN: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    m = o < NN
    i = o // N
    j = o % N
    pa = PA + b * BLOCK_N
    pb = PB + b * BLOCK_N
    pref = PREF + b * BLOCK_N
    ai = tl.load(pa + i, mask=m, other=1.0)
    bi = tl.load(pb + i, mask=m, other=0.0)
    ri = tl.load(pref + i, mask=m, other=0)
    aj = tl.load(pa + j, mask=m, other=1.0)
    bj = tl.load(pb + j, mask=m, other=0.0)
    rj = tl.load(pref + j, mask=m, other=0)
    base = b * NN
    g00 = tl.load(WIN + base + o, mask=m, other=0.0)
    g10 = tl.load(WIN + base + ri * N + j, mask=m, other=0.0)
    g01 = tl.load(WIN + base + i * N + rj, mask=m, other=0.0)
    g11 = tl.load(WIN + base + ri * N + rj, mask=m, other=0.0)
    w = aj * (ai * g00 + bi * g10) + bj * (ai * g01 + bi * g11)
    tl.store(WOUT + base + o, w, mask=m)


@libentry()
@triton.jit
def _eigh_flat_vrot_kernel(
    VIN,
    VOUT,
    PA,
    PB,
    PREF,
    NN: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    m = o < NN
    i = o // N
    j = o % N
    aj = tl.load(PA + b * BLOCK_N + j, mask=m, other=1.0)
    bj = tl.load(PB + b * BLOCK_N + j, mask=m, other=0.0)
    rj = tl.load(PREF + b * BLOCK_N + j, mask=m, other=0)
    base = b * NN
    v0 = tl.load(VIN + base + o, mask=m, other=0.0)
    v1 = tl.load(VIN + base + i * N + rj, mask=m, other=0.0)
    tl.store(VOUT + base + o, aj * v0 + bj * v1, mask=m)


@libentry()
@triton.jit
def _eigh_flat_sort_kernel(
    W_IN,
    V_IN,
    W_OUT,
    V_OUT,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sort eigenvalues ascending and permute eigenvector columns to match.

    Same rank permutation as the generic sort kernel, but the rank loop is a
    runtime loop: fully unrolling BLOCK_N=128 scalar loads spills the ELF
    stack past the backend limit on large (n=128) orders.
    """
    batch = tl.program_id(0)
    col = tl.program_id(1)
    rows = tl.arange(0, BLOCK_N)
    row_mask = rows < N

    eval_col = tl.load(W_IN + batch * N + col)
    rank = tl.full((), 0, dtype=tl.int32)
    for other in range(BLOCK_N):
        eval_other = tl.where(other < N, tl.load(W_IN + batch * N + other), 1.0e38)
        rank += (
            (eval_other < eval_col) | ((eval_other == eval_col) & (other < col))
        ).to(tl.int32)

    vec = tl.load(
        V_IN + batch * N * N + rows * N + col,
        mask=row_mask,
        other=0.0,
    )
    tl.store(W_OUT + batch * N + rank, eval_col)
    tl.store(V_OUT + batch * N * N + rows * N + rank, vec, mask=row_mask)


def _jacobi_eigh_real_flat(A, n, compute_v=True):
    batch = A.shape[0]
    block_n = triton.next_power_of_2(n)
    sweeps = 14 if n <= 17 else 12
    nn = n * n
    elems = 256
    f32 = torch.float32
    W0 = torch.empty((batch, n, n), dtype=f32, device=A.device)
    W1 = torch.empty_like(W0)
    V0 = torch.empty((batch, n, n), dtype=f32, device=A.device)
    V1 = torch.empty_like(V0)
    pa = torch.empty((batch, block_n), dtype=f32, device=A.device)
    pb = torch.empty_like(pa)
    pref = torch.empty((batch, block_n), dtype=torch.int32, device=A.device)
    W_out = torch.empty((batch, n), dtype=f32, device=A.device)

    round_n = n if n % 2 == 0 else n + 1
    half = round_n // 2
    init_grid = (batch, triton.cdiv(nn, elems))
    rot_grid = (batch, triton.cdiv(nn, elems))
    with torch_device_fn.device(A.device):
        _eigh_flat_init_kernel[init_grid](A, W0, V0, NN=nn, N=n, BLOCK=elems)
        cur_w, nxt_w, cur_v, nxt_v = W0, W1, V0, V1
        for _ in range(sweeps):
            for step in range(round_n - 1):
                _eigh_flat_prep_kernel[(batch,)](pa, pb, pref, BLOCK_N=block_n)
                _eigh_flat_cs_kernel[(batch, half)](
                    cur_w, pa, pb, pref, n, step, ROUND=round_n, BLOCK_N=block_n
                )
                _eigh_flat_rotate_kernel[rot_grid](
                    cur_w,
                    cur_v,
                    nxt_w,
                    nxt_v,
                    pa,
                    pb,
                    pref,
                    NN=nn,
                    N=n,
                    BLOCK_N=block_n,
                    BLOCK=elems,
                )
                _eigh_flat_vrot_kernel[rot_grid](
                    cur_v,
                    nxt_v,
                    pa,
                    pb,
                    pref,
                    NN=nn,
                    N=n,
                    BLOCK_N=block_n,
                    BLOCK=elems,
                )
                cur_w, nxt_w = nxt_w, cur_w
                cur_v, nxt_v = nxt_v, cur_v
        _jacobi_eigh_extract_diag_kernel[(batch,)](
            cur_w, W_out, n, BLOCK_N=block_n, num_warps=2
        )

    if compute_v:
        # The accumulated rotations leave the eigenvector matrix slightly
        # non-orthogonal (~7e-6 over long sweeps), which perturbs the Rayleigh
        # quotient and the eigenvalues by ~5e-5.  One Newton-Schulz step
        # restores orthogonality to ~4e-7 and the Rayleigh quotient recovers
        # the eigenvalues to ~3e-6.  The matmuls use the one-dot backward
        # kernel on 16-padded copies because the generic torch matmul is not
        # allowed as an op fallback here.
        block = _EIGH_BWD_TILE[f32]
        dim = n if n % block == 0 else triton.cdiv(n, block) * block
        if dim == n:
            v_mat = cur_v
            a_mat = A if A.dtype == f32 else A.to(f32)
        else:
            v_mat = torch.zeros((batch, dim, dim), dtype=f32, device=A.device)
            v_mat[:, :n, :n] = cur_v
            a_mat = torch.zeros((batch, dim, dim), dtype=f32, device=A.device)
            a_mat[:, :n, :n] = A if A.dtype == f32 else A.to(f32)
        grid = (batch, dim // block, dim // block)
        gram = torch.empty((batch, dim, dim), dtype=f32, device=A.device)
        vg = torch.empty_like(gram)
        av = torch.empty_like(gram)
        with torch_device_fn.device(A.device):
            _eigh_bwd_mm_kernel[grid](
                v_mat,
                v_mat,
                gram,
                dim,
                TRANS_A=True,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            _eigh_bwd_mm_kernel[grid](
                v_mat,
                gram,
                vg,
                dim,
                TRANS_A=False,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            v_ortho = 1.5 * v_mat - 0.5 * vg
            _eigh_bwd_mm_kernel[grid](
                a_mat,
                v_ortho,
                av,
                dim,
                TRANS_A=False,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
        W_ray = (v_ortho * av).sum(dim=-2)
        if dim != n:
            cur_v = v_ortho[:, :n, :n].contiguous()
            W_out = W_ray[:, :n].contiguous()
        else:
            cur_v = v_ortho
            W_out = W_ray
        V_sorted = torch.empty_like(cur_v)
        W_sorted = torch.empty_like(W_out)
        with torch_device_fn.device(A.device):
            _eigh_flat_sort_kernel[(batch, n)](
                W_out, cur_v, W_sorted, V_sorted, N=n, BLOCK_N=block_n, num_warps=1
            )
        return W_sorted, V_sorted
    W_sorted, _ = W_out.sort(dim=-1)
    return W_sorted, torch.empty((0,), dtype=f32, device=A.device)


def _jacobi_eigh_complex(A, n, compute_v=True):
    """Complex Hermitian eigendecomposition via real embedding.

    A -> real symmetric R (2n x 2n) -> real Jacobi eigh -> recover complex (W, V).
    Computed in float32; complex128 is widened only at the return cast. When
    compute_v is False the pick kernel is skipped (eigenvalues come from the
    real path alone).
    """
    batch = A.shape[0]
    a_ri = torch.view_as_real(A.contiguous()).reshape(batch, n, n, 2)
    real_n = 2 * n
    R = torch.empty((batch, real_n, real_n), dtype=torch.float32, device=A.device)
    block_embed = triton.next_power_of_2(4 * n * n)
    with torch_device_fn.device(A.device):
        _complex_to_real_embedding_kernel[(batch,)](
            a_ri, R, M=n, N=n, BLOCK_SIZE=block_embed, num_warps=1
        )

    W_real, V_real = _jacobi_eigh_real_flat(R, real_n, compute_v=compute_v)

    # The embedding doubles each eigenvalue; take the even-indexed entries.
    w_idx = torch.arange(0, n, device=A.device) * 2
    W = W_real[..., w_idx]

    if not compute_v:
        V_dummy = torch.empty((0,), dtype=A.dtype, device=A.device)
        return W, V_dummy

    # Pick writes float32 real/imag; recover the complex eigenvectors from the
    # real embedding's columns 0, 2, ..., 2n-2 with real float32 tensor ops.
    # The shared pick Triton kernel does not compile on this backend (2-D
    # masked tile + reductions inside a while loop fails core tiling with a
    # 0/0 uni_sram resource), and complex matmul is unsupported by the eager
    # wrapper, so re-orthonormalise the picked columns in real arithmetic.
    V = _recover_complex_eigenvectors(V_real, n).to(A.dtype)
    return W, V


def _recover_complex_eigenvectors(V_real, n):
    """Map the real embedding's eigenvectors to complex (x + i y) columns.

    The real symmetric embedding has every eigenvalue twice; columns
    0, 2, ..., 2n-2 give one eigenvector each and its top/bottom halves are
    the real/imaginary parts. Re-orthonormalise those columns with complex
    Gram-Schmidt expressed through real float32 operations.
    """
    even = V_real[:, :, 0::2]  # (batch, 2n, n)
    x = even[:, :n, :].contiguous()
    y = even[:, n:, :].contiguous()
    vx = torch.empty((V_real.shape[0], n, n), dtype=torch.float32, device=V_real.device)
    vy = torch.empty_like(vx)
    for c in range(n):
        v = x[:, :, c]
        w = y[:, :, c]
        if c:
            px = vx[:, :, :c]
            py = vy[:, :, :c]
            # <u_p, z> = (px . v + py . w) + i (px . w - py . v)
            coeff_r = (px * v.unsqueeze(-1)).sum(dim=1) + (py * w.unsqueeze(-1)).sum(
                dim=1
            )
            coeff_i = (px * w.unsqueeze(-1)).sum(dim=1) - (py * v.unsqueeze(-1)).sum(
                dim=1
            )
            v = v - (px * coeff_r.unsqueeze(1) - py * coeff_i.unsqueeze(1)).sum(dim=-1)
            w = w - (px * coeff_i.unsqueeze(1) + py * coeff_r.unsqueeze(1)).sum(dim=-1)
        norm_sq = (v * v + w * w).sum(dim=1, keepdim=True)
        inv_norm = norm_sq.clamp(min=1e-20).rsqrt()
        vx[:, :, c].copy_(v * inv_norm)
        vy[:, :, c].copy_(w * inv_norm)
    complex_ri = torch.empty(
        (V_real.shape[0], n, n, 2), dtype=torch.float32, device=V_real.device
    )
    complex_ri[..., 0].copy_(vx)
    complex_ri[..., 1].copy_(vy)
    return torch.view_as_complex(complex_ri)


# Y = diag(grad_w) + F * (X - X^T) / 2, where X = V^T grad_v is precomputed by a
# one-dot matmul, so this kernel is a pure elementwise pass.
#
# It is written one-dimensionally -- a flat block of BLOCK_ELEMS elements at a
# time, deriving (i, j) with integer div/mod -- because the kunlunxin XPU backend
# miscompiles the 2-D-broadcast tile form: when a row and column index vector
# coincide it corrupts part of the tile, and a computed elementwise operand fed
# straight into tl.dot is mis-broadcast along its columns.  Loads/stores here are
# contiguous or simple gathered 1-D vectors.
#
# BLOCK_ELEMS divides N * N exactly (N is the padded order, a multiple of 16, so
# N * N is a multiple of 256), hence there is no mask.
#
# No docstring in the body: on this toolchain a multi-line docstring in a
# @triton.jit function changes the generated code and corrupts the indexing
# (verified: identical body with and without the docstring produces correct and
# garbage output respectively).  Keep the explanation in this comment.
@libentry()
@triton.jit
def _eigh_bwd_y_kernel(
    X,
    W,
    GW,
    Y,
    N: tl.constexpr,
    REAL_N: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    IS_F64: tl.constexpr,
    HAS_GV: tl.constexpr,
    HAS_GW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_e = tl.program_id(1)
    o = pid_e * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    acc = tl.float64 if IS_F64 else tl.float32
    base = pid_b * N * N
    i = o // N
    j = o % N
    # The order is padded up to a whole tile; the padded band is written as
    # zero so that it is inert in the following products.  W / grad_w stay
    # unpadded, so their row index is clamped before loading.
    valid = (i < REAL_N) & (j < REAL_N)
    i_w = tl.where(valid, i, 0)
    j_w = tl.where(valid, j, 0)
    y = tl.zeros((BLOCK_ELEMS,), dtype=acc)
    if HAS_GV:
        x_ij = tl.load(X + base + o).to(acc)
        x_ji = tl.load(X + base + j * N + i).to(acc)
        w_i = tl.load(W + pid_b * REAL_N + i_w).to(acc)
        w_j = tl.load(W + pid_b * REAL_N + j_w).to(acc)
        # The diagonal has no partner; guard the reciprocal before forming it.
        guard = valid & (i != j)
        gap = w_j - w_i
        f = tl.where(guard, 1.0 / tl.where(guard, gap, 1.0), 0.0)
        y = tl.where(valid, 0.5 * f * (x_ij - x_ji), 0.0)
    if HAS_GW:
        gw = tl.load(GW + pid_b * REAL_N + i_w).to(acc)
        y += tl.where((i == j) & valid, gw, 0.0)
    tl.store(Y + base + o, y)


@libentry()
@triton.jit
def _eigh_bwd_pad2d_kernel(
    SV,
    SGV,
    DST,
    N: tl.constexpr,
    ORDER: tl.constexpr,
    REAL_N: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    lim = ORDER * ORDER
    i = o // ORDER
    j = o % ORDER
    ok = (i < REAL_N) & (j < REAL_N)
    si = tl.where(ok, i, 0)
    sj = tl.where(ok, j, 0)
    src = b * REAL_N * REAL_N + si * REAL_N + sj
    f = tl.where(ok, 1.0, 0.0)
    v = tl.load(SV + src) * f
    gv = tl.load(SGV + src) * f
    dst = b * lim + o
    tl.store(DST + dst, v)
    tl.store(DST + BATCH * lim + dst, gv)


# V / grad_v are zero-padded to the padded order with torch tensor ops (the
# Triton pad kernels dropped lanes on this backend); the padding band is inert
# in the products below.  W / grad_w need no padding: the Y kernel clamps its
# row index.
def _eigh_backward_launch(grad_w, grad_v, w, v):
    """Launch the one-dot backward kernels and return ``grad_A`` in ``v``'s dtype.

    X = V^T grad_v, then Y (elementwise, from X), then T = V Y, then
    grad_A = T V^T.  Y is materialised rather than fed straight into ``tl.dot``:
    the backend mis-broadcasts a computed dot operand along its column axis.

    The device guard matters for autograd: backward runs on the autograd engine
    thread, whose current KLX device/stream context is unset; allocating and
    launching there without it hangs the kernels.
    """
    with torch_device_fn.device(v.device):
        return _eigh_backward_launch_impl(grad_w, grad_v, w, v)


def _eigh_backward_launch_impl(grad_w, grad_v, w, v):
    n = v.shape[-1]
    out_dtype = v.dtype
    if n == 0:
        return torch.empty_like(v)
    batch = v.numel() // (n * n)
    work = torch.float64 if out_dtype == torch.float64 else torch.float32
    is_f64 = work == torch.float64
    # Every normalisation below is guarded: on a CUDA tensor an unguarded
    # ``contiguous()``/``to()``/``reshape()`` is a full dispatcher round trip
    # (measured ~1.1us for reshape, ~0.4us for a same-dtype to()), and for the
    # measured workloads all four inputs are already in their final layout.  A
    # guard costs ~0.15us, so the guards pay for themselves at these sizes.
    flat_v = v.reshape(batch, n, n) if v.shape != (batch, n, n) else v
    flat_w = w.reshape(batch, n) if w.shape != (batch, n) else w
    if not flat_v.is_contiguous():
        flat_v = flat_v.contiguous()
    if not flat_w.is_contiguous():
        flat_w = flat_w.contiguous()

    # Pad the order up to a whole number of tiles so no tile is partial: masked
    # 2-D tiles silently drop their mask on this toolchain, so padding is a
    # correctness requirement.  Pad by at most ``block - 1`` rows, which keeps
    # the wasted work under one tile instead of doubling the problem.
    block = _EIGH_BWD_TILE[work]
    order = triton.cdiv(n, block) * block
    # ``grad_w``/``grad_v`` may be expanded or strided views (an invariant loss
    # hands out expand()ed eigenvalue gradients); the kernels index raw
    # pointers, so materialize contiguous working-dtype buffers first.
    work_v = flat_v if out_dtype == work else flat_v.to(work)
    work_w = flat_w if out_dtype == work else flat_w.to(work)
    grad_w_use = _as_2d(grad_w, batch, n) if grad_w is not None else None
    grad_v_use = _as_3d(grad_v, batch, n) if grad_v is not None else None
    if grad_w_use is not None and grad_w_use.dtype != work:
        grad_w_use = grad_w_use.to(work)
    if grad_v_use is not None and grad_v_use.dtype != work:
        grad_v_use = grad_v_use.to(work)
    if order != n:
        # Zero-padded copies of V / grad_v.  The padded band is inert: V and
        # grad_v are zero there, and the Y kernel writes zeros outside the real
        # block, so no pad eigenvalue enters the reciprocal.
        src_v = work_v
        nn = order * order
        buf = torch.empty((2 * batch * nn,), dtype=work, device=v.device)
        with torch_device_fn.device(v.device):
            _eigh_bwd_pad2d_kernel[(batch, (nn + 255) // 256)](
                src_v,
                grad_v_use if grad_v_use is not None else src_v,
                buf,
                N=n,
                ORDER=order,
                REAL_N=n,
                BATCH=batch,
                BLOCK=256,
            )
        work_v = buf[: batch * nn].view(batch, order, order)
        if grad_v_use is not None:
            grad_v_use = buf[batch * nn :].view(batch, order, order)

    tiles = order // block
    grid = (batch, tiles, tiles)
    mid = torch.empty((batch, order, order), dtype=work, device=v.device)
    # One tl.dot per kernel: X = V^T grad_v, then Y (elementwise, from X),
    # then T = V Y, then grad_A = T V^T.
    x = None
    inner = torch.empty_like(mid)
    grad_a = torch.empty_like(mid)
    with torch_device_fn.device(v.device):
        if grad_v_use is not None:
            x = torch.empty_like(mid)
            _eigh_bwd_mm_kernel[grid](
                work_v,
                grad_v_use,
                x,
                order,
                TRANS_A=True,
                TRANS_B=False,
                IS_F64=is_f64,
                BLOCK=block,
            )
        elems = _EIGH_BWD_ELEMS
        _eigh_bwd_y_kernel[(batch, (order * order) // elems)](
            x if x is not None else inner,
            work_w,
            grad_w_use if grad_w_use is not None else work_w,
            inner,
            N=order,
            REAL_N=n,
            BLOCK_ELEMS=elems,
            IS_F64=is_f64,
            HAS_GV=grad_v_use is not None,
            HAS_GW=grad_w_use is not None,
        )
        _eigh_bwd_mm_kernel[grid](
            work_v,
            inner,
            mid,
            order,
            TRANS_A=False,
            TRANS_B=False,
            IS_F64=is_f64,
            BLOCK=block,
        )
        _eigh_bwd_mm_kernel[grid](
            mid,
            work_v,
            grad_a,
            order,
            TRANS_A=False,
            TRANS_B=True,
            IS_F64=is_f64,
            BLOCK=block,
        )
    if order != n:
        grad_a = grad_a[:, :n, :n]
    return grad_a.reshape(v.shape).to(out_dtype)


class _EighBackward(torch.autograd.Function):
    """Autograd entry that gives ``linalg_eigh`` its first-order gradient.

    ``forward`` is the registered forward itself.  Re-entering ``linalg_eigh``
    from here is safe: ``autograd.Function.forward`` runs with grad mode
    disabled, so the guard in ``linalg_eigh`` falls through to the kernels.
    """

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
            # Without eigenvectors there is no basis in which to express
            # V diag(grad_w) V^H; native ATen fails on this path too.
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


def linalg_eigh_backward(grad_w, grad_v, w, v):
    """Return the first-order matrix gradient from real eigenvalues and eigenvectors."""
    if any(t is not None and t.is_complex() for t in (w, v, grad_w, grad_v)):
        raise NotImplementedError("linalg_eigh_backward only supports real tensors")
    if grad_v is not None and grad_v.numel() == 0:
        grad_v = None
    if grad_w is None and grad_v is None:
        return None
    return _eigh_backward_launch(grad_w, grad_v, w.contiguous(), v.contiguous())


def linalg_eigh(A, UPLO="L", compute_v=True):
    """Eigenvalue decomposition of symmetric/Hermitian matrices on kunlunxin.

    Small orders and the 2x2 kernel share the generic implementation; orders
    >= 3 use the flat double-buffered Jacobi (see the module docstring).
    """
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGH")

    # First-order autograd: wrap the real forward so the engine can reach the
    # Triton backward below.  autograd.Function.forward runs with grad mode off,
    # so the recursive call inside _EighBackward.forward does not re-enter this
    # branch.  Complex inputs keep the plain forward: their eigenvector gradient
    # is only defined up to a phase, which the explicit contract check reports.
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
    is_complex = A.is_complex()
    if n < 2 or (n == 2 and not is_complex):
        return _common_linalg_eigh(A, UPLO=UPLO, compute_v=compute_v)

    batch_shape = A.shape[:-2]
    out_dtype = A.dtype
    empty_v = lambda: torch.empty((0,), dtype=out_dtype, device=A.device)

    # eigh uses only one triangle; build the full symmetric/Hermitian matrix.
    A_sym = _symmetrise_by_uplo(A, UPLO)

    # fp16/bf16 (real) are widened to fp32 for the Triton kernels.
    if not is_complex and out_dtype in (torch.float16, torch.bfloat16):
        A_sym = A_sym.to(torch.float32)

    A_flat = A_sym.reshape(-1, n, n)
    if is_complex:
        W, V = _jacobi_eigh_complex(A_flat, n, compute_v=compute_v)
    else:
        W, V = _jacobi_eigh_real_flat(A_flat, n, compute_v=compute_v)
    eigenvalues = W.reshape(*batch_shape, n)
    if compute_v:
        eigenvectors = V.reshape(*batch_shape, n, n)
    else:
        eigenvectors = empty_v()

    # Eigenvalues are always real; eigenvectors match the input dtype. For
    # complex input, complex64 -> float32 eigenvalues, complex128 -> float64.
    # For real input, eigenvalues/eigenvectors both return the input dtype
    # (fp16/bf16 results cast back from the fp32 computation above).
    if is_complex:
        w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
        eigenvalues = eigenvalues.to(w_dtype)
    else:
        eigenvalues = eigenvalues.to(out_dtype)
        if compute_v:
            eigenvectors = eigenvectors.to(out_dtype)

    return eigenvalues, eigenvectors
