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
"""Kunlunxin (XPU) implementation of ``torch.linalg.eigh``.

The generic implementation drives a cyclic Jacobi sweep through a pair of
column/row kernels.  Two XPU-specific limitations make that path unusable
here:

* a scalar produced by ``tl.where`` (or any value derived from one) that is
  then used in a vector *address* is miscompiled -- the generated address
  ignores the scalar.  The generic kernels compute ``p``/``q`` that way.
* the XPU Triton backend does not legalize ``tt.reduce`` inside a runtime
  loop, so a whole-sweep single-program kernel cannot use masked reductions
  to extract the pivot block.

This module precomputes the rotation schedule on the host and runs one small
launch per round-robin step.  Each program rotates one disjoint ``(p, q)``
pair.  The pivot entries are extracted from the already-loaded columns with a
top-level ``tl.sum`` (reductions are legal outside loops), and ``p``/``q``
come from an int32 schedule through ``tl.load`` -- the scalar-index form that
does compile correctly.

The global-memory round-robin schedule visits every pair exactly once per
sweep; each step rotates ``n // 2`` disjoint pairs in parallel.

The backward is evaluated on-device with one ``tl.dot`` per kernel (the XPU
backend rejects kernels containing two or more dots and does not lower
``tl.trans``), so every product is materialized through a transposed-index
matmul kernel and the gap-scaled middle term is assembled by a flat 1-D pass.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .eye import eye

logger = logging.getLogger(__name__)


def _sweeps_for(n):
    """Cyclic Jacobi sweeps; off-diagonals shrink faster for small orders."""
    if n <= 8:
        return 8
    if n <= 16:
        return 9
    return 10


# Rotation schedules are constants of (n, sweeps); cache the device tensors so
# repeated calls (e.g. the benchmark loop) do not rebuild them.
_SCHEDULE_CACHE = {}


def _schedule(n, sweeps, device):
    key = (n, sweeps, device)
    cached = _SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached
    ring = (n if n % 2 == 0 else n + 1) - 1
    steps = n if n % 2 else n - 1
    half = (n + 1) // 2
    ps = []
    qs = []
    for _ in range(sweeps):
        for step in range(steps):
            for pair in range(half):
                pos_p = pair
                pos_q = (n, n + 1)[n % 2] - 1 - pair
                p = 0 if pos_p == 0 else ((pos_p + ring - step - 1) % ring) + 1
                q = 0 if pos_q == 0 else ((pos_q + ring - step - 1) % ring) + 1
                if p < n and q < n and p != q:
                    if p > q:
                        p, q = q, p
                    ps.append(p)
                    qs.append(q)
    P = torch.tensor(ps, dtype=torch.int32, device=device)
    Q = torch.tensor(qs, dtype=torch.int32, device=device)
    _SCHEDULE_CACHE[key] = (P, Q)
    return P, Q


@triton.jit
def _eigh_2x2_kernel(A, W, V, UPLO_L: tl.constexpr, VEC: tl.constexpr):
    """Closed-form eigenpairs of batched 2x2 symmetric matrices.

    ``A`` is a contiguous ``(B, 2, 2)`` buffer.  The off-diagonal is read from
    the triangle selected by ``UPLO_L`` so no host-side symmetrisation is
    needed.  ``VEC`` selects vector stores (one per output tensor).  The XPU
    backend charges a large fixed cost per ``tl.store`` and miscompiles a
    program-id-dependent scalar used in a vector address, so the vector form
    is only used when the grid is a single program; batched calls use scalar
    stores.
    """
    pid = tl.program_id(0)
    base = A + pid * 4
    a = tl.load(base + 0)
    b = tl.load(base + 3)
    if UPLO_L:
        d = tl.load(base + 2)
    else:
        d = tl.load(base + 1)

    tr = (a + b) / 2.0
    df = (a - b) / 2.0
    disc = tl.sqrt(df * df + d * d)
    wmin = tr - disc
    wmax = tr + disc

    aoff = tl.abs(d)
    actf = (aoff > 0.0).to(tl.float32)
    safe = actf * d + (1.0 - actf)
    tau = (b - a) / (2.0 * safe)
    sgn = (tau >= 0.0).to(tl.float32) * 2.0 - 1.0
    tt = sgn / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    c = tl.rsqrt(1.0 + tt * tt)
    s = tt * c
    c = actf * c + (1.0 - actf)
    s = actf * s

    # J = [[c, s], [-s, c]]; A J has diagonal (ap, bp) and eigenvectors are
    # J's columns.  Reorder them so column k pairs with the k-th eigenvalue.
    ap = c * c * a - 2.0 * c * s * d + s * s * b
    bp = s * s * a + 2.0 * c * s * d + c * c * b
    w = (ap <= bp).to(tl.float32)
    c0 = w * c + (1.0 - w) * s
    c1 = w * s + (1.0 - w) * c
    y0 = w * (-s) + (1.0 - w) * c
    y1 = w * c + (1.0 - w) * (-s)

    if VEC:
        wi = tl.arange(0, 2)
        tl.store(W + pid * 2 + wi, tl.where(wi == 0, wmin, wmax))
        vi = tl.arange(0, 4)
        vvec = (
            (vi == 0).to(tl.float32) * c0
            + (vi == 1).to(tl.float32) * c1
            + (vi == 2).to(tl.float32) * y0
            + (vi == 3).to(tl.float32) * y1
        )
        tl.store(V + pid * 4 + vi, vvec)
    else:
        tl.store(W + pid * 2, wmin)
        tl.store(W + pid * 2 + 1, wmax)
        vb = V + pid * 4
        tl.store(vb + 0, c0)
        tl.store(vb + 1, c1)
        tl.store(vb + 2, y0)
        tl.store(vb + 3, y1)


@triton.jit
def _eigh_init_kernel(
    A,
    WORK,
    V,
    N: tl.constexpr,
    BN: tl.constexpr,
    UPLO_L: tl.constexpr,
    CV: tl.constexpr,
):
    """Mirror the selected triangle of ``A`` into a full matrix; set V = I."""
    pid = tl.program_id(0)
    b = pid // N
    q = pid - b * N
    rows = tl.arange(0, BN)
    m = rows < N
    ab = A + b * N * N
    wb = WORK + b * N * N
    col = tl.load(ab + rows * N + q, mask=m, other=0.0)
    row = tl.load(ab + q * N + rows, mask=m, other=0.0)
    if UPLO_L:
        keep = (rows >= q).to(tl.float32)
    else:
        keep = (rows <= q).to(tl.float32)
    sym = keep * col + (1.0 - keep) * row
    tl.store(wb + rows * N + q, sym, mask=m)
    if CV:
        tl.store(V + b * N * N + rows * N + q, (rows == q).to(tl.float32), mask=m)


@triton.jit
def _eigh_col_kernel(
    WORK,
    V,
    CS,
    P,
    Q,
    off,
    N: tl.constexpr,
    BN: tl.constexpr,
    HALF: tl.constexpr,
    CV: tl.constexpr,
):
    """Compute one pair's rotation and rotate columns p, q.

    The pivot entries come from the loaded columns through a top-level
    reduction (legal outside loops).  Each program owns a disjoint pair, so
    the column writes cannot race; ``c, s`` are stored for the row pass.
    """
    pid = tl.program_id(0)
    b = pid // HALF
    pair = pid - b * HALF
    p = tl.load(P + off + pair)
    q = tl.load(Q + off + pair)
    rows = tl.arange(0, BN)
    m = rows < N
    wb = WORK + b * N * N
    cp = tl.load(wb + rows * N + p, mask=m, other=0.0)
    cq = tl.load(wb + rows * N + q, mask=m, other=0.0)
    mp = (rows == p).to(tl.float32)
    mq = (rows == q).to(tl.float32)
    dp = tl.sum(cp * mp)
    dq = tl.sum(cq * mq)
    o = tl.sum(cq * mp)
    aoff = tl.abs(o)
    thr = 1.0e-7 * tl.sqrt(tl.abs(dp * dq) + 1.0e-20)
    actf = (aoff > thr).to(tl.float32)
    safe = actf * o + (1.0 - actf)
    tau = (dq - dp) / (2.0 * safe)
    sgn = (tau >= 0.0).to(tl.float32) * 2.0 - 1.0
    tt = sgn / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    c0 = tl.rsqrt(1.0 + tt * tt)
    s0 = tt * c0
    c = actf * c0 + (1.0 - actf)
    s = actf * s0
    csb = CS + b * HALF * 2
    tl.store(csb + pair * 2, c)
    tl.store(csb + pair * 2 + 1, s)
    tl.store(wb + rows * N + p, c * cp - s * cq, mask=m)
    tl.store(wb + rows * N + q, s * cp + c * cq, mask=m)
    if CV:
        vb = V + b * N * N
        vp = tl.load(vb + rows * N + p, mask=m, other=0.0)
        vq = tl.load(vb + rows * N + q, mask=m, other=0.0)
        tl.store(vb + rows * N + p, c * vp - s * vq, mask=m)
        tl.store(vb + rows * N + q, s * vp + c * vq, mask=m)


@triton.jit
def _eigh_row_kernel(
    WORK,
    CS,
    P,
    Q,
    off,
    N: tl.constexpr,
    BN: tl.constexpr,
    HALF: tl.constexpr,
):
    """Apply the stored rotation to rows p, q (completes ``J^T A J``)."""
    pid = tl.program_id(0)
    b = pid // HALF
    pair = pid - b * HALF
    p = tl.load(P + off + pair)
    q = tl.load(Q + off + pair)
    csb = CS + b * HALF * 2
    c = tl.load(csb + pair * 2)
    s = tl.load(csb + pair * 2 + 1)
    rows = tl.arange(0, BN)
    m = rows < N
    wb = WORK + b * N * N
    rp = tl.load(wb + p * N + rows, mask=m, other=0.0)
    rq = tl.load(wb + q * N + rows, mask=m, other=0.0)
    tl.store(wb + p * N + rows, c * rp - s * rq, mask=m)
    tl.store(wb + q * N + rows, s * rp + c * rq, mask=m)


@triton.jit
def _eigh_rank_kernel(
    WS,
    W_OUT,
    PERM,
    N: tl.constexpr,
    BN: tl.constexpr,
):
    """Stable ascending rank of each eigenvalue; scatter values and indices.

    ``PERM[rank] = source_column`` lets the gather kernel permute V with a
    scalar *loaded* source index (the one scalar-index form that compiles).
    """
    pid = tl.program_id(0)
    b = pid // N
    c = pid - b * N
    rows = tl.arange(0, BN)
    m = rows < N
    wv = tl.load(WS + b * N + rows, mask=m, other=1.0e38)
    wc = tl.load(WS + b * N + c)
    lt = (wv < wc) | ((wv == wc) & (rows < c))
    rank = tl.sum(lt.to(tl.int32))
    tl.store(W_OUT + b * N + rank, wc)
    tl.store(PERM + b * N + rank, c)


@triton.jit
def _eigh_gather_kernel(V_IN, PERM, V_OUT, N: tl.constexpr, BN: tl.constexpr):
    """V_OUT[:, k] = V_IN[:, PERM[k]]."""
    pid = tl.program_id(0)
    b = pid // N
    k = pid - b * N
    src = tl.load(PERM + b * N + k)
    rows = tl.arange(0, BN)
    m = rows < N
    v = tl.load(V_IN + b * N * N + rows * N + src, mask=m, other=0.0)
    tl.store(V_OUT + b * N * N + rows * N + k, v, mask=m)


@triton.jit
def _eigh_embed_kernel(
    A_RI,
    R,
    N: tl.constexpr,
    RN: tl.constexpr,
    BN: tl.constexpr,
    UPLO_L: tl.constexpr,
):
    """Real symmetric embedding ``R = [[Re A, -Im A], [Im A, Re A]]``.

    Built from the selected triangle of the Hermitian input; the mirror uses
    the conjugated transposed entry.  One program per (batch, column).
    """
    pid = tl.program_id(0)
    b = pid // RN
    q = pid - b * RN
    right = (q >= N).to(tl.int32)
    src = q - right * N
    rows = tl.arange(0, BN)
    m = rows < N
    ab = A_RI + b * N * N * 2
    rb = R + b * RN * RN
    cre = tl.load(ab + (rows * N + src) * 2, mask=m, other=0.0)
    cim = tl.load(ab + (rows * N + src) * 2 + 1, mask=m, other=0.0)
    rre = tl.load(ab + (src * N + rows) * 2, mask=m, other=0.0)
    rim = tl.load(ab + (src * N + rows) * 2 + 1, mask=m, other=0.0)
    if UPLO_L:
        keep = (rows >= src).to(tl.float32)
    else:
        keep = (rows <= src).to(tl.float32)
    re = keep * cre + (1.0 - keep) * rre
    im = keep * cim + (1.0 - keep) * (-rim)
    rf = right.to(tl.float32)
    top = (1.0 - rf) * re + rf * (-im)
    bottom = (1.0 - rf) * im + rf * re
    tl.store(rb + rows * RN + q, top, mask=m)
    tl.store(rb + (N + rows) * RN + q, bottom, mask=m)


@triton.jit
def _eigh_pick_kernel(
    V_REAL,
    V_RI,
    N: tl.constexpr,
    RN: tl.constexpr,
    BN: tl.constexpr,
):
    """Map real-embedding eigenvector ``[x; y]`` to complex ``x + i y``.

    Only the first column of each (repeated) eigenvalue pair is used; those
    columns are orthonormal, so no Gram-Schmidt step is needed here.
    """
    pid = tl.program_id(0)
    b = pid // N
    c = pid - b * N
    rows = tl.arange(0, BN)
    m = rows < N
    src = 2 * c
    rb = V_REAL + b * RN * RN
    x = tl.load(rb + rows * RN + src, mask=m, other=0.0)
    y = tl.load(rb + (N + rows) * RN + src, mask=m, other=0.0)
    ob = V_RI + b * N * N * 2
    tl.store(ob + (rows * N + c) * 2, x, mask=m)
    tl.store(ob + (rows * N + c) * 2 + 1, y, mask=m)


def _trivial_eigh(A, compute_v):
    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    out_dtype = A.dtype
    is_complex = A.is_complex()
    diag = A.diagonal(dim1=-2, dim2=-1)
    if is_complex:
        w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
        eigenvalues = diag.real.to(w_dtype)
    else:
        eigenvalues = diag.clone().to(out_dtype)
    if not compute_v:
        return eigenvalues, torch.empty((0,), dtype=out_dtype, device=A.device)
    identity = eye(n, dtype=torch.float32, device=A.device)
    eigenvectors = identity.expand(*batch_shape, n, n).contiguous().to(out_dtype)
    return eigenvalues, eigenvectors


def _real_jacobi(Af, n, cv, uplo_l=True):
    """Batched real symmetric Jacobi on a contiguous ``(B, n, n)`` fp32 buffer."""
    B = Af.shape[0]
    BN = triton.next_power_of_2(n)
    cnt = n // 2
    P, Q = _schedule(n, _sweeps_for(n), Af.device)
    work = torch.empty((B, n, n), dtype=torch.float32, device=Af.device)
    V = torch.empty((B, n, n), dtype=torch.float32, device=Af.device)
    CS = torch.empty((B, cnt, 2), dtype=torch.float32, device=Af.device)
    with torch_device_fn.device(Af.device):
        _eigh_init_kernel[(B * n,)](Af, work, V, N=n, BN=BN, UPLO_L=uplo_l, CV=cv)
        total = P.numel()
        for off in range(0, total, cnt):
            _eigh_col_kernel[(B * cnt,)](
                work,
                V,
                CS,
                P,
                Q,
                off,
                N=n,
                BN=BN,
                HALF=cnt,
                CV=cv,
            )
            _eigh_row_kernel[(B * cnt,)](
                work,
                CS,
                P,
                Q,
                off,
                N=n,
                BN=BN,
                HALF=cnt,
            )
        # One Newton-Schulz step reorthonormalizes V and a Rayleigh diagonal
        # of the rotated eigenbasis removes the fp32 accumulation drift of the
        # sequential rotations, keeping gradients accurate at small entries.
        V_use = V
        if cv and n >= 2:
            block = 16
            order = triton.cdiv(n, block) * block
            total_elem = B * n * n
            grid_pad = (triton.cdiv(total_elem, 256),)
            v_pad = torch.zeros(
                (B, order, order), dtype=torch.float32, device=Af.device
            )
            a_pad = torch.zeros_like(v_pad)
            _eigh_bwd_pad_kernel[grid_pad](V, v_pad, n, order, total_elem, BLOCK=256)
            _eigh_bwd_pad_kernel[grid_pad](work, a_pad, n, order, total_elem, BLOCK=256)
            tiles = order // block
            grid3 = (B, tiles, tiles)
            gram = torch.empty_like(v_pad)
            _eigh_bwd_mm_kernel[grid3](
                v_pad,
                v_pad,
                gram,
                N=order,
                TRANS_A=True,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            q_mat = torch.empty_like(v_pad)
            total_pad = B * order * order
            _eigh_refine_q_kernel[(triton.cdiv(total_pad, 256),)](
                gram, q_mat, order, total_pad, BLOCK=256
            )
            v_new_pad = torch.empty_like(v_pad)
            _eigh_bwd_mm_kernel[grid3](
                v_pad,
                q_mat,
                v_new_pad,
                N=order,
                TRANS_A=False,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            m_mat = torch.empty_like(v_pad)
            _eigh_bwd_mm_kernel[grid3](
                a_pad,
                q_mat,
                m_mat,
                N=order,
                TRANS_A=False,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            r_mat = torch.empty_like(v_pad)
            _eigh_bwd_mm_kernel[grid3](
                q_mat,
                m_mat,
                r_mat,
                N=order,
                TRANS_A=True,
                TRANS_B=False,
                IS_F64=False,
                BLOCK=block,
            )
            V_use = torch.empty((B, n, n), dtype=torch.float32, device=Af.device)
            _eigh_bwd_crop_kernel[grid_pad](
                v_new_pad, V_use, n, order, total_elem, BLOCK=256
            )
            WS = torch.empty((B, n), dtype=torch.float32, device=Af.device)
            _eigh_diag_kernel[(triton.cdiv(B * n, 256),)](
                r_mat, WS, n, order, B * n, BLOCK=256
            )
        else:
            WS = torch.diagonal(work, dim1=-2, dim2=-1).contiguous()
        W_OUT = torch.empty_like(WS)
        PERM = torch.empty((B, n), dtype=torch.int32, device=Af.device)
        _eigh_rank_kernel[(B * n,)](WS, W_OUT, PERM, N=n, BN=BN)
        if cv:
            V_OUT = torch.empty_like(V)
            _eigh_gather_kernel[(B * n,)](V_use, PERM, V_OUT, N=n, BN=BN)
            return W_OUT, V_OUT
        return W_OUT, torch.empty((0,), dtype=torch.float32, device=Af.device)


def _complex_eigh(Af, n, cv, uplo_l=True):
    """Hermitian eigendecomposition via the real symmetric embedding."""
    B = Af.shape[0]
    RN = 2 * n
    a_ri = torch.view_as_real(Af).reshape(B, n, n, 2)
    R = torch.empty((B, RN, RN), dtype=torch.float32, device=Af.device)
    BN = triton.next_power_of_2(n)
    with torch_device_fn.device(Af.device):
        _eigh_embed_kernel[(B * RN,)](
            a_ri,
            R,
            N=n,
            RN=RN,
            BN=BN,
            UPLO_L=uplo_l,
        )
    W_real, V_real = _real_jacobi(R, RN, cv)
    # The embedding doubles every eigenvalue, so the sorted spectrum is
    # lambda_1, lambda_1, lambda_2, lambda_2, ...; take the even indices.
    eigenvalues = W_real[..., ::2].contiguous()
    if not cv:
        return eigenvalues, None
    V_ri = torch.empty((B, n, n, 2), dtype=torch.float32, device=Af.device)
    with torch_device_fn.device(Af.device):
        _eigh_pick_kernel[(B * n,)](V_real, V_ri, N=n, RN=RN, BN=BN)
    return eigenvalues, V_ri


def _eigh_forward(A, UPLO, compute_v):
    out_dtype = A.dtype
    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    B = 1
    for s in batch_shape:
        B *= s
    is_complex = A.is_complex()

    if n < 2:
        return _trivial_eigh(A, compute_v)

    A2 = A.reshape(B, n, n)
    if not A2.is_contiguous():
        A2 = A2.contiguous()

    empty_v = lambda: torch.empty((0,), dtype=out_dtype, device=A.device)

    if n == 2 and not is_complex:
        inp = A2 if out_dtype == torch.float32 else A2.to(torch.float32)
        W = torch.empty((B, 2), dtype=torch.float32, device=A.device)
        V = torch.empty((B, 2, 2), dtype=torch.float32, device=A.device)
        with torch_device_fn.device(A.device):
            _eigh_2x2_kernel[(B,)](inp, W, V, UPLO_L=(UPLO == "L"), VEC=(B == 1))
        eigenvalues = W.reshape(*batch_shape, 2).to(out_dtype)
        if not compute_v:
            return eigenvalues, empty_v()
        return eigenvalues, V.reshape(*batch_shape, 2, 2).to(out_dtype)

    if is_complex:
        W, V_ri = _complex_eigh(A2, n, compute_v, uplo_l=(UPLO == "L"))
        w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
        eigenvalues = W.reshape(*batch_shape, n).to(w_dtype)
        if not compute_v:
            return eigenvalues, empty_v()
        eigenvectors = torch.view_as_complex(V_ri.contiguous()).to(out_dtype)
        return eigenvalues, eigenvectors.reshape(*batch_shape, n, n)

    inp = A2 if out_dtype == torch.float32 else A2.to(torch.float32)
    W, V = _real_jacobi(inp, n, compute_v, uplo_l=(UPLO == "L"))
    eigenvalues = W.reshape(*batch_shape, n).to(out_dtype)
    if not compute_v:
        return eigenvalues, empty_v()
    return eigenvalues, V.reshape(*batch_shape, n, n).to(out_dtype)


@triton.jit
def _eigh_refine_q_kernel(GRAM, Q, order: tl.constexpr, size, BLOCK: tl.constexpr):
    # Q = 3/2 I - 1/2 V^T V: one Newton-Schulz reorthonormalization factor.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < size
    plane = order * order
    b = off // plane
    rem = off - b * plane
    i = rem // order
    j = rem - i * order
    g = tl.load(GRAM + off, mask=valid, other=0.0)
    q = tl.where(i == j, 1.5, 0.0) - 0.5 * g
    tl.store(Q + off, q, mask=valid)


@triton.jit
def _eigh_diag_kernel(
    MAT, OUT, n: tl.constexpr, order: tl.constexpr, size, BLOCK: tl.constexpr
):
    # Write the diagonal of each padded (order, order) plane to (batch, n).
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < size
    b = off // n
    i = off - b * n
    val = tl.load(MAT + b * order * order + i * order + i, mask=valid, other=0.0)
    tl.store(OUT + off, val, mask=valid)


@triton.jit
def _eigh_bwd_pad_kernel(
    src, dst, n: tl.constexpr, order: tl.constexpr, size, BLOCK: tl.constexpr
):
    # Copy the leading n x n block of each (n, n) plane into a zero-padded
    # (order, order) plane.  Flat 1-D indexing keeps every address affine.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < size
    plane = n * n
    b = off // plane
    rem = off - b * plane
    i = rem // n
    j = rem - i * n
    val = tl.load(src + off, mask=valid, other=0.0)
    tl.store(dst + b * order * order + i * order + j, val, mask=valid)


@triton.jit
def _eigh_bwd_mm_kernel(
    A,
    B,
    C,
    N: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Single-dot blocked C = op(A) op(B) on padded (N, N) planes.  No masks:
    # N is a whole multiple of BLOCK and the buffers are zero-padded.
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    ri = pid_i * BLOCK + tl.arange(0, BLOCK)
    rj = pid_j * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float64 if IS_F64 else tl.float32)
    base = pid_b * N * N
    for k0 in range(0, N, BLOCK):
        kk = k0 + rk
        if TRANS_A:
            a = tl.load(A + base + kk[None, :] * N + ri[:, None])
        else:
            a = tl.load(A + base + ri[:, None] * N + kk[None, :])
        if TRANS_B:
            b = tl.load(B + base + rj[None, :] * N + rk[:, None] + k0)
        else:
            b = tl.load(B + base + (rk[:, None] + k0) * N + rj[None, :])
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(C + base + ri[:, None] * N + rj[None, :], acc)


@triton.jit
def _eigh_bwd_y_kernel(
    X,
    W,
    GW,
    Y,
    n: tl.constexpr,
    order: tl.constexpr,
    size,
    HAS_X: tl.constexpr,
    HAS_W: tl.constexpr,
    IS_F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Flat elementwise Y = diag(grad_w) + F * (X - X^T) / 2 where
    # X = V^T grad_v and F[i, j] = 1 / (w[j] - w[i]) off the diagonal.
    # Entries outside the leading n x n block stay zero.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < size
    plane = order * order
    b = off // plane
    rem = off - b * plane
    i = rem // order
    j = rem - i * order
    real = valid & (i < n) & (j < n)
    ilog = tl.minimum(i, n - 1)
    jlog = tl.minimum(j, n - 1)
    acc_ty = tl.float64 if IS_F64 else tl.float32
    value = tl.zeros((BLOCK,), dtype=acc_ty)
    if HAS_X:
        x_ij = tl.load(X + off, mask=valid, other=0.0).to(acc_ty)
        x_ji = tl.load(X + b * plane + j * order + i, mask=valid, other=0.0).to(acc_ty)
        wi = tl.load(W + b * n + ilog, mask=valid, other=0.0).to(acc_ty)
        wj = tl.load(W + b * n + jlog, mask=valid, other=0.0).to(acc_ty)
        offdiag = real & (i != j)
        gap = tl.where(offdiag, wj - wi, 1.0)
        value = tl.where(offdiag, 0.5 * (x_ij - x_ji) / gap, value)
    if HAS_W:
        gw = tl.load(GW + b * n + ilog, mask=valid, other=0.0).to(acc_ty)
        value = tl.where(real & (i == j), gw, value)
    tl.store(Y + off, value, mask=valid)


@triton.jit
def _eigh_bwd_crop_kernel(
    src, dst, n: tl.constexpr, order: tl.constexpr, size, BLOCK: tl.constexpr
):
    # Copy the leading n x n block of each padded (order, order) plane into a
    # contiguous (n, n) output plane.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = off < size
    plane = n * n
    b = off // plane
    rem = off - b * plane
    i = rem // n
    j = rem - i * n
    val = tl.load(src + b * order * order + i * order + j, mask=valid, other=0.0)
    tl.store(dst + off, val, mask=valid)


def _eigh_device_gradient(grad_w, grad_v, w, v):
    """Evaluate ``grad_A = V Y V^T`` with one-dot kernels.

    The XPU Triton compiler rejects kernels containing two or more ``tl.dot``
    ops and does not lower ``tl.trans``, so ``Y = diag(grad_w) + F *
    (V^T grad_v - grad_v^T V) / 2`` is staged through separate matmuls and one
    flat elementwise kernel.  Matrices are zero-padded to a 16-wide tile so no
    2-D masked tile is needed; the padded band is inert in ``Y``.
    """
    n = v.shape[-1]
    if v.numel() == 0:
        return torch.empty_like(v)
    out_dtype = v.dtype
    work = torch.float64 if out_dtype == torch.float64 else torch.float32
    is_f64 = work == torch.float64
    batch = v.numel() // (n * n)

    def _flat_3d(t):
        t = t.reshape(batch, n, n) if t.shape != (batch, n, n) else t
        if t.dtype != work:
            t = t.to(work)
        return t if t.is_contiguous() else t.contiguous()

    def _flat_2d(t):
        t = t.reshape(batch, n) if t.shape != (batch, n) else t
        if t.dtype != work:
            t = t.to(work)
        return t if t.is_contiguous() else t.contiguous()

    flat_v = _flat_3d(v)
    flat_w = _flat_2d(w)
    flat_gv = _flat_3d(grad_v) if grad_v is not None else None
    flat_gw = _flat_2d(grad_w) if grad_w is not None else None

    block = 16
    order = triton.cdiv(n, block) * block
    if order != n:
        total = batch * n * n
        grid_pad = (triton.cdiv(total, 256),)
        v_pad = torch.zeros((batch, order, order), dtype=work, device=v.device)
        _eigh_bwd_pad_kernel[grid_pad](flat_v, v_pad, n, order, total, BLOCK=256)
        if flat_gv is not None:
            gv_pad = torch.zeros_like(v_pad)
            _eigh_bwd_pad_kernel[grid_pad](flat_gv, gv_pad, n, order, total, BLOCK=256)
        else:
            gv_pad = None
    else:
        v_pad = flat_v
        gv_pad = flat_gv

    tiles = order // block
    grid = (batch, tiles, tiles)
    if gv_pad is not None:
        x_mat = torch.empty((batch, order, order), dtype=work, device=v.device)
        _eigh_bwd_mm_kernel[grid](
            v_pad,
            gv_pad,
            x_mat,
            N=order,
            TRANS_A=True,
            TRANS_B=False,
            IS_F64=is_f64,
            BLOCK=block,
        )
    else:
        x_mat = v_pad

    y_mat = torch.empty((batch, order, order), dtype=work, device=v.device)
    total_y = batch * order * order
    _eigh_bwd_y_kernel[(triton.cdiv(total_y, 256),)](
        x_mat,
        flat_w,
        flat_gw if flat_gw is not None else flat_w,
        y_mat,
        n,
        order,
        total_y,
        HAS_X=gv_pad is not None,
        HAS_W=flat_gw is not None,
        IS_F64=is_f64,
        BLOCK=256,
    )

    t_mat = torch.empty_like(y_mat)
    _eigh_bwd_mm_kernel[grid](
        v_pad,
        y_mat,
        t_mat,
        N=order,
        TRANS_A=False,
        TRANS_B=False,
        IS_F64=is_f64,
        BLOCK=block,
    )
    c_mat = torch.empty_like(y_mat)
    _eigh_bwd_mm_kernel[grid](
        t_mat,
        v_pad,
        c_mat,
        N=order,
        TRANS_A=False,
        TRANS_B=True,
        IS_F64=is_f64,
        BLOCK=block,
    )

    total_out = batch * n * n
    grad_a = torch.empty((batch, n, n), dtype=out_dtype, device=v.device)
    _eigh_bwd_crop_kernel[(triton.cdiv(total_out, 256),)](
        c_mat, grad_a, n, order, total_out, BLOCK=256
    )
    return grad_a.reshape(v.shape)


class _EighBackward(torch.autograd.Function):
    """Autograd wrapper keeping the forward on this backend's kernels.

    The backward is evaluated on-device with ``_eigh_device_gradient``: the
    shared launch helper's multi-dot kernels and ``tl.trans`` are rejected by
    the XPU backend, so the products are staged through one-dot kernels and a
    flat elementwise pass.
    """

    @staticmethod
    def forward(ctx, A, UPLO, compute_v):
        w, v = _eigh_forward(A, UPLO, compute_v)
        ctx.save_for_backward(w, v)
        ctx.compute_v = compute_v
        return w, v

    @staticmethod
    def backward(ctx, grad_w, grad_v):
        w, v = ctx.saved_tensors
        if not ctx.compute_v:
            raise NotImplementedError("linalg_eigh backward requires compute_v=True")
        if w.is_complex() or v.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented"
            )
        if grad_v is not None and grad_v.numel() == 0:
            grad_v = None
        if grad_w is None and grad_v is None:
            return None, None, None
        grad_a = _eigh_device_gradient(grad_w, grad_v, w, v)
        return grad_a, None, None


def _eigh_2x2_fast(A, UPLO, compute_v):
    """Lean n == 2 path: one launch, no reshape/cast round trips."""
    inp = A if A.is_contiguous() else A.contiguous()
    shape = A.shape
    B = A.numel() // 4
    W = torch.empty(shape[:-1], dtype=torch.float32, device=A.device)
    V = torch.empty(shape, dtype=torch.float32, device=A.device)
    _eigh_2x2_kernel[(B,)](inp, W, V, UPLO_L=(UPLO == "L"), VEC=(B == 1))
    if not compute_v:
        return W, torch.empty((0,), dtype=A.dtype, device=A.device)
    return W, V


def linalg_eigh(A, UPLO="L", compute_v=True):
    """Eigen-decomposition of symmetric/Hermitian matrices on kunlunxin XPU."""
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGH")

    if isinstance(UPLO, str):
        UPLO = UPLO.upper()
    if UPLO not in ("L", "U"):
        raise RuntimeError(
            "Expected UPLO argument to be 'L' or 'U', but got " + str(UPLO)
        )

    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input matrix must be square, got shape {A.shape}")

    if (
        torch.is_grad_enabled()
        and A.requires_grad
        and (A.is_floating_point() or A.is_complex())
    ):
        if A.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented: the "
                "eigenvectors are defined only up to a complex phase"
            )
        return _EighBackward.apply(A, UPLO, compute_v)

    if A.shape[-1] == 2 and A.dtype == torch.float32 and not A.is_complex():
        return _eigh_2x2_fast(A, UPLO, compute_v)

    return _eigh_forward(A, UPLO, compute_v)


def _linalg_eigh(inp, UPLO="L", compute_v=True):
    """aten::_linalg_eigh entry point (thin dispatch, honours compute_v)."""
    logger.debug("GEMS_KUNLUNXIN _LINALG_EIGH")
    return linalg_eigh(inp, UPLO=UPLO, compute_v=compute_v)
