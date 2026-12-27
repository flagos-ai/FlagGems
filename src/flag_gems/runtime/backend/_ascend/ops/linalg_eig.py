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
"""Ascend private implementation of ``torch.linalg.eig``.

Same algorithm family as the generic single-program kernel (Householder
Hessenberg reduction -> Francis double-shift QR -> eigenvalues / eigenvectors
by complex back-substitution -> ``V = Q @ V_T``), split into short kernels and
written against the patterns the Ascend 910B vector backend compiles
correctly:

* no vector ``tl.where`` with data operands -- masks are arithmetic
  (``mask.to(float32) * value``).  The adapter lowers ``tl.where`` with a
  dynamic index mask into a dynamic slice insert whose bufferization aliases
  other tensors in a large kernel (the generic kernel's n=2 eigenvectors came
  out as ``[1, 1] / sqrt(2)``).
* ``BLOCK >= 8``: a 2-D fp32 tile row is then at least 32 bytes, the UB
  alignment the vector unit requires; with ``BLOCK == 2/4`` the compiler
  allocated tight rows and generated ``VMUL.f32`` on UB addresses such as
  ``8610`` (vector core exception, 507035).
* no 2-D tile is carried across a label-changing loop or used in a masked
  reduction after a load: the Ascend layout-inference pass transposes the tile
  in those kernels (``H`` read back as ``H.T``).  The Hessenberg reduction is
  the one loop whose 2-D ``H``/``Q`` tile is carried and it compiles
  correctly; the QR iteration and the eigenvector sweeps keep the matrix in
  global memory and carry only scalars.
* the Francis QR step keeps the matrix in global memory and applies each
  Householder reflector with 1-D column/row vectors, one chase step at a
  time; only scalars and 1-D vectors are carried across the QR loops, so no
  2-D register tile, 2-D mask or statically unrolled 2-D body is involved
  (CANN 9.1.1's plan-memory pass aborts on the stride-aligned 2-D buffers it
  produced).  The back-substitution sweep is statically unrolled over
  ``BLOCK``.
* the Householder reflectors produced by the QR kernel are stored and applied
  to ``Q`` afterwards by a 1-D row kernel (a 2-D ``Q`` tile updated from a
  loaded tile applied the reflectors on the transposed side in this backend).

Matrices up to ``_MAX_N`` (float32, real) are supported; larger sizes raise
``NotImplementedError`` because the statically unrolled kernels scale with the
tile size.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_TINY = tl.constexpr(1e-30)
_EPS = tl.constexpr(1e-6)

# Largest side supported by the statically unrolled Ascend kernels.
_MAX_N = 16


@triton.jit
def _house_apply(H, Q, v):
    # H <- (I - 2 v v^T) H (I - 2 v v^T);  Q <- Q (I - 2 v v^T)
    w = tl.sum(v[:, None] * H, axis=0)
    H = H - 2.0 * v[:, None] * w[None, :]
    u = tl.sum(H * v[None, :], axis=1)
    H = H - 2.0 * u[:, None] * v[None, :]
    qv = tl.sum(Q * v[None, :], axis=1)
    Q = Q - 2.0 * qv[:, None] * v[None, :]
    return H, Q


@triton.jit
def _house_apply_t(T, base, v, N, idx):
    # T <- (I - 2 v v^T) T (I - 2 v v^T) on the N x N matrix in global memory,
    # one column then one row at a time with 1-D vectors.
    j = 0
    while j < N:
        col = tl.load(T + base + idx * N + j, mask=idx < N, other=0.0)
        w = tl.sum(v * col)
        col = col - 2.0 * w * v
        tl.store(T + base + idx * N + j, col, mask=idx < N)
        j += 1
    i = 0
    while i < N:
        row = tl.load(T + base + i * N + idx, mask=idx < N, other=0.0)
        u = tl.sum(row * v)
        row = row - 2.0 * u * v
        tl.store(T + base + i * N + idx, row, mask=idx < N)
        i += 1


@triton.jit
def _cdiv(ar, ai, br, bi):
    d = br * br + bi * bi
    d = tl.where(d > _TINY, d, _TINY)
    return (ar * br + ai * bi) / d, (ai * br - ar * bi) / d


# ---------------------------------------------------------------------------
# 1. Householder reduction to upper Hessenberg form, accumulating Q.
# ---------------------------------------------------------------------------
@triton.jit
def _hess_kernel(A, HOUT, QOUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * N
    idx = tl.arange(0, BLOCK)
    rr = idx[:, None]
    cc = idx[None, :]
    in_mask = (rr < N) & (cc < N)
    H = tl.load(A + base + rr * N + cc, mask=in_mask, other=0.0).to(tl.float32)
    Q = (rr == cc).to(tl.float32)
    k = 0
    while k < N - 2:
        colk = tl.sum((cc == k).to(tl.float32) * H, axis=1)
        support = (idx >= k + 1) & (idx < N)
        xv = colk * support.to(tl.float32)
        nrm = tl.sqrt(tl.sum(xv * xv))
        xp = tl.sum((idx == k + 1).to(tl.float32) * xv)
        alpha = -tl.where(xp >= 0.0, 1.0, -1.0) * nrm
        v = xv - (idx == k + 1).to(tl.float32) * alpha
        vn = tl.sqrt(tl.sum(v * v))
        v = tl.where(nrm > _TINY, v / tl.where(vn > _TINY, vn, 1.0), 0.0)
        H, Q = _house_apply(H, Q, v)
        k += 1
    tl.store(HOUT + base + rr * N + cc, H, mask=in_mask)
    tl.store(QOUT + base + rr * N + cc, Q, mask=in_mask)


# ---------------------------------------------------------------------------
# 2. Francis double-shift QR to real Schur form T (reflectors saved to VREF).
#    The matrix stays in global memory (HOUT) and is updated with 1-D
#    column/row vectors; every loop carries only scalars and 1-D vectors.
# ---------------------------------------------------------------------------
@triton.jit
def _qr_kernel(HIN, HOUT, VREF, CNT, N, MAXIT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * N
    idx = tl.arange(0, BLOCK)
    r = 0
    while r < N:
        row = tl.load(HIN + base + r * N + idx, mask=idx < N, other=0.0)
        tl.store(HOUT + base + r * N + idx, row, mask=idx < N)
        r += 1
    p = N
    it = 0
    cnt = 0
    while (p > 2) and (it < MAXIT):
        it += 1
        # deflate tiny subdiagonals in the active block [0, p)
        i = 1
        while i < p:
            sub = tl.load(HOUT + base + i * N + i - 1)
            dp = tl.load(HOUT + base + (i - 1) * N + i - 1)
            dc = tl.load(HOUT + base + i * N + i)
            small = tl.abs(sub) <= _EPS * (tl.abs(dp) + tl.abs(dc) + _TINY)
            tl.store(HOUT + base + i * N + i - 1, tl.where(small, 0.0, sub))
            i += 1

        # l = start of the trailing unreduced block ending at p-1
        ll = p - 1
        running = True
        step = 1
        while step < p:
            li_scan = p - step
            nz = tl.abs(tl.load(HOUT + base + li_scan * N + li_scan - 1)) > 0.0
            ll = tl.where(running & nz, li_scan - 1, ll)
            running = running & nz
            step += 1

        is_deflate = ll >= p - 2
        m = p - 1
        if ~is_deflate:
            hmm = tl.load(HOUT + base + m * N + m)
            hm1m1 = tl.load(HOUT + base + (m - 1) * N + m - 1)
            hm1m = tl.load(HOUT + base + (m - 1) * N + m)
            hmm1 = tl.load(HOUT + base + m * N + m - 1)
            s = hm1m1 + hmm
            t = hm1m1 * hmm - hm1m * hmm1
            hll = tl.load(HOUT + base + ll * N + ll)
            hll1 = tl.load(HOUT + base + ll * N + ll + 1)
            hl1l = tl.load(HOUT + base + (ll + 1) * N + ll)
            hl1l1 = tl.load(HOUT + base + (ll + 1) * N + ll + 1)
            hl2l1 = tl.load(HOUT + base + (ll + 2) * N + ll + 1)
            x = hll * hll + hll1 * hl1l - s * hll + t
            y = hl1l * (hll + hl1l1 - s)
            z = hl1l * hl2l1

            # bulge chase, one dynamic step at a time
            kk = ll
            while kk < m - 1:
                xv = (
                    (idx == kk).to(tl.float32) * x
                    + (idx == kk + 1).to(tl.float32) * y
                    + (idx == kk + 2).to(tl.float32) * z
                )
                nrm = tl.sqrt(tl.sum(xv * xv))
                xp = tl.sum((idx == kk).to(tl.float32) * xv)
                alpha = -tl.where(xp >= 0.0, 1.0, -1.0) * nrm
                v = xv - (idx == kk).to(tl.float32) * alpha
                vn = tl.sqrt(tl.sum(v * v))
                v = tl.where(nrm > _TINY, v / tl.where(vn > _TINY, vn, 1.0), 0.0)
                tl.store(VREF + (pid * MAXIT * BLOCK + cnt) * BLOCK + idx, v)
                cnt += 1
                _house_apply_t(HOUT, base, v, N, idx)
                x = tl.load(HOUT + base + (kk + 1) * N + kk)
                y = tl.load(HOUT + base + (kk + 2) * N + kk)
                z = tl.where(
                    kk + 3 <= m,
                    tl.load(HOUT + base + tl.minimum(kk + 3, N - 1) * N + kk),
                    0.0,
                )
                kk += 1

            # trailing 2x2 Givens on (x, y)
            xy = (idx == m - 1).to(tl.float32) * x + (idx == m).to(tl.float32) * y
            nrm = tl.sqrt(tl.sum(xy * xy))
            xp = tl.sum((idx == m - 1).to(tl.float32) * xy)
            alpha = -tl.where(xp >= 0.0, 1.0, -1.0) * nrm
            v = xy - (idx == m - 1).to(tl.float32) * alpha
            vn = tl.sqrt(tl.sum(v * v))
            v = tl.where(nrm > _TINY, v / tl.where(vn > _TINY, vn, 1.0), 0.0)
            tl.store(VREF + (pid * MAXIT * BLOCK + cnt) * BLOCK + idx, v)
            cnt += 1
            _house_apply_t(HOUT, base, v, N, idx)
        p = tl.where(is_deflate, ll, p)
    tl.store(CNT + pid, cnt)


# ---------------------------------------------------------------------------
# 3. Q <- Q * P_1 * ... * P_k, one reflector per loop step, row by row.
# ---------------------------------------------------------------------------
@triton.jit
def _qaccum_kernel(QGM, VREF, CNT, N, MAXIT, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * N
    idx = tl.arange(0, BLOCK)
    cnt = tl.load(CNT + pid)
    k = 0
    while k < cnt:
        v = tl.load(
            VREF + (pid * MAXIT * BLOCK + k) * BLOCK + idx, mask=idx < N, other=0.0
        )
        for r in tl.static_range(0, BLOCK):
            rmask = (idx < N) & (r < N)
            row = tl.load(QGM + base + r * N + idx, mask=rmask, other=0.0)
            d = tl.sum(row * v)
            row = row - 2.0 * d * v
            tl.store(QGM + base + r * N + idx, row, mask=rmask)
        k += 1


# ---------------------------------------------------------------------------
# 4. Eigenvalues and 1x1 / 2x2 block markers from the Schur form T.
#    Scalar loads only; the loop carries just the scalar index j.
# ---------------------------------------------------------------------------
@triton.jit
def _eigval_kernel(H, LR, LI, BLK, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * N
    lbase = pid * BLOCK
    j = 0
    while j < N:
        dj = tl.load(H + base + j * N + j)
        last = j < N - 1
        jc = tl.minimum(j + 1, N - 1)
        dj1 = tl.where(last, tl.load(H + base + jc * N + jc), 0.0)
        sub = tl.where(last, tl.load(H + base + jc * N + j), 0.0)
        is2 = last & (tl.abs(sub) > _EPS * (tl.abs(dj) + tl.abs(dj1) + _TINY))
        if is2:
            a = dj
            b = tl.load(H + base + j * N + jc)
            c = sub
            d = dj1
            tr = a + d
            det = a * d - b * c
            disc = tr * tr - 4.0 * det
            sq = tl.sqrt(tl.abs(disc))
            re = tr * 0.5
            pos = disc >= 0.0
            r0 = tl.where(pos, (tr + sq) * 0.5, re)
            r1 = tl.where(pos, (tr - sq) * 0.5, re)
            im0 = tl.where(pos, 0.0, sq * 0.5)
            tl.store(LR + lbase + j, r0)
            tl.store(LI + lbase + j, im0)
            tl.store(LR + lbase + j + 1, r1)
            tl.store(LI + lbase + j + 1, -im0)
            tl.store(BLK + lbase + j, 1)
            tl.store(BLK + lbase + j + 1, 0)
            j += 2
        else:
            tl.store(LR + lbase + j, dj)
            tl.store(LI + lbase + j, 0.0)
            tl.store(BLK + lbase + j, 0)
            j += 1


# ---------------------------------------------------------------------------
# 5. Eigenvectors of T by complex back-substitution (statically unrolled over
#    the rows, descending) and V = Q @ v, written row by row.
# ---------------------------------------------------------------------------
@triton.jit
def _eigvec_kernel(H, Q, LR, LI, BLK, VR, VI, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * N
    lbase = pid * BLOCK
    idx = tl.arange(0, BLOCK)
    j = 0
    while j < N:
        L_r = tl.load(LR + lbase + j)
        L_i = tl.load(LI + lbase + j)
        bprev = tl.where(j > 0, tl.load(BLK + lbase + tl.maximum(j - 1, 0)), 0)
        bthis = tl.load(BLK + lbase + j)
        p1 = bprev == 1
        p2 = (~p1) & (bthis == 1)
        p3 = (~p1) & (~p2)
        f1 = p1.to(tl.float32)
        f2 = p2.to(tl.float32)
        f3 = p3.to(tl.float32)
        bb0 = tl.maximum(j - 1, 0)
        bc = tl.minimum(bb0 + 1, N - 1)
        tbb1 = tl.load(H + base + bb0 * N + bc)
        tbb = tl.load(H + base + bb0 * N + bb0)
        jc = tl.minimum(j + 1, N - 1)
        tjj1 = tl.load(H + base + j * N + jc)
        tjj = tl.load(H + base + j * N + j)
        xr = (
            (idx == bb0).to(tl.float32) * (f1 * tbb1)
            + (idx == bb0 + 1).to(tl.float32) * (f1 * (L_r - tbb))
            + (idx == j).to(tl.float32) * (f2 * tjj1 + f3)
            + (idx == j + 1).to(tl.float32) * (f2 * (L_r - tjj))
        )
        xi = (idx == bb0 + 1).to(tl.float32) * (f1 * L_i) + (idx == j + 1).to(
            tl.float32
        ) * (f2 * L_i)
        top = tl.where(p1, j - 2, j - 1)

        for ii in tl.static_range(BLOCK - 1, -1, -1):
            cur_b = tl.load(BLK + lbase + ii)
            prev_b = 0
            if ii > 0:
                prev_b = tl.load(BLK + lbase + ii - 1)
            ic = tl.minimum(ii, N - 1)
            ic1 = tl.minimum(ii + 1, N - 1)
            row_ii = tl.load(H + base + ic * N + idx, mask=idx < N, other=0.0)
            hii = tl.load(H + base + ic * N + ic)
            # 1x1 block at ii
            act1 = (ii <= top) & (prev_b == 0) & (cur_b == 0)
            cm1 = (idx > ii).to(tl.float32)
            r_r = -tl.sum(cm1 * row_ii * xr)
            r_i = -tl.sum(cm1 * row_ii * xi)
            xvr, xvi = _cdiv(r_r, r_i, hii - L_r, -L_i)
            xvr = tl.where(act1, xvr, 0.0)
            xvi = tl.where(act1, xvi, 0.0)
            xr = tl.where(idx == ii, xr + xvr, xr)
            xi = tl.where(idx == ii, xi + xvi, xi)
            # 2x2 block with top at ii (bottom at ii + 1)
            act2 = (ii <= top) & (cur_b == 1) & (ii + 1 < N)
            row_ib = tl.load(H + base + ic1 * N + idx, mask=idx < N, other=0.0)
            cm2 = (idx > ii + 1).to(tl.float32)
            r0r = -tl.sum(cm2 * row_ii * xr)
            r0i = -tl.sum(cm2 * row_ii * xi)
            r1r = -tl.sum(cm2 * row_ib * xr)
            r1i = -tl.sum(cm2 * row_ib * xi)
            a00 = hii - L_r
            a01 = tl.load(H + base + ic * N + ic1)
            a10 = tl.load(H + base + ic1 * N + ic)
            a11 = tl.load(H + base + ic1 * N + ic1) - L_r
            detr = (a00 * a11 - (-L_i) * (-L_i)) - a01 * a10
            deti = a00 * (-L_i) + (-L_i) * a11
            n0r = r0r * a11 - r0i * (-L_i) - a01 * r1r
            n0i = r0r * (-L_i) + r0i * a11 - a01 * r1i
            n1r = a00 * r1r - r1i * (-L_i) - a10 * r0r
            n1i = a00 * r1i + r1r * (-L_i) - a10 * r0i
            x0r, x0i = _cdiv(n0r, n0i, detr, deti)
            x1r, x1i = _cdiv(n1r, n1i, detr, deti)
            x0r = tl.where(act2, x0r, 0.0)
            x0i = tl.where(act2, x0i, 0.0)
            x1r = tl.where(act2, x1r, 0.0)
            x1i = tl.where(act2, x1i, 0.0)
            xr = tl.where(idx == ii, xr + x0r, tl.where(idx == ii + 1, xr + x1r, xr))
            xi = tl.where(idx == ii, xi + x0i, tl.where(idx == ii + 1, xi + x1i, xi))

        # V[:, j] = Q @ x; row by row so no 2-D Q tile is ever held in registers
        nrm2 = 0.0
        for r in tl.static_range(0, BLOCK):
            rmask = (idx < N) & (r < N)
            qrow = tl.load(Q + base + r * N + idx, mask=rmask, other=0.0)
            sr = tl.sum(qrow * xr)
            si = tl.sum(qrow * xi)
            nrm2 += sr * sr + si * si
        nrm = tl.sqrt(nrm2)
        nrm = tl.where(nrm > _TINY, nrm, 1.0)
        for r in tl.static_range(0, BLOCK):
            rmask = (idx < N) & (r < N)
            qrow = tl.load(Q + base + r * N + idx, mask=rmask, other=0.0)
            sr = tl.sum(qrow * xr) / nrm
            si = tl.sum(qrow * xi) / nrm
            rc = tl.minimum(r, N - 1)
            tl.store(VR + base + rc * N + j, sr, mask=r < N)
            tl.store(VI + base + rc * N + j, si, mask=r < N)
        j += 1


def linalg_eig(A):
    logger.debug("GEMS_ASCEND LINALG_EIG")

    # First-order autograd entry (same contract as the generic implementation).
    if torch.is_grad_enabled() and A.requires_grad and A.is_floating_point():
        return _EigBackward.apply(A)

    if A.dim() < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError("linalg.eig expects batches of square matrices")

    if A.is_complex():
        raise NotImplementedError("FlagGems linalg.eig supports real inputs only")

    if A.dtype != torch.float32:
        raise NotImplementedError("FlagGems linalg.eig currently supports float32 only")

    n = A.shape[-1]
    if n > _MAX_N:
        raise NotImplementedError(
            f"FlagGems linalg.eig on Ascend supports n <= {_MAX_N}, got n = {n}"
        )

    batch_shape = A.shape[:-2]
    batch = 1
    for d in batch_shape:
        batch *= d

    if n == 0 or batch == 0:
        eigvals = torch.empty((*batch_shape, n), dtype=torch.complex64, device=A.device)
        eigvecs = torch.empty(
            (*batch_shape, n, n), dtype=torch.complex64, device=A.device
        )
        return eigvals, eigvecs

    A_work = A.reshape(batch, n, n).to(torch.float32).contiguous()
    block = max(8, triton.next_power_of_2(n))
    maxit = 100 * n + 100

    dev = A.device
    h1 = torch.empty((batch, n, n), dtype=torch.float32, device=dev)
    q1 = torch.empty((batch, n, n), dtype=torch.float32, device=dev)
    t = torch.empty((batch, n, n), dtype=torch.float32, device=dev)
    # At most BLOCK reflectors are stored per QR iteration.
    vref = torch.empty(batch * maxit * block * block, dtype=torch.float32, device=dev)
    cnt = torch.empty((batch,), dtype=torch.int32, device=dev)
    lr = torch.zeros((batch, block), dtype=torch.float32, device=dev)
    li = torch.zeros((batch, block), dtype=torch.float32, device=dev)
    blk = torch.zeros((batch, block), dtype=torch.int32, device=dev)
    vr = torch.empty((batch, n, n), dtype=torch.float32, device=dev)
    vi = torch.empty((batch, n, n), dtype=torch.float32, device=dev)

    with torch.no_grad(), torch_device_fn.device(dev):
        _hess_kernel[(batch,)](A_work, h1, q1, n, BLOCK=block)
        _qr_kernel[(batch,)](h1, t, vref, cnt, n, maxit, BLOCK=block)
        _qaccum_kernel[(batch,)](q1, vref, cnt, n, maxit, BLOCK=block)
        _eigval_kernel[(batch,)](t, lr, li, blk, n, BLOCK=block)
        _eigvec_kernel[(batch,)](t, q1, lr, li, blk, vr, vi, n, BLOCK=block)

    eigvals = torch.view_as_complex(
        torch.cat([lr[:, :n].unsqueeze(-1), li[:, :n].unsqueeze(-1)], dim=-1)
    ).reshape(*batch_shape, n)
    eigvecs = torch.view_as_complex(
        torch.cat([vr.unsqueeze(-1), vi.unsqueeze(-1)], dim=-1)
    ).reshape(*batch_shape, n, n)
    return eigvals, eigvecs


class _EigBackward(torch.autograd.Function):
    """Autograd entry mirroring the generic first-order eig backward."""

    @staticmethod
    def forward(ctx, A):
        eigenvalues, eigenvectors = linalg_eig(A)
        ctx.save_for_backward(eigenvalues, eigenvectors)
        ctx.set_materialize_grads(False)
        return eigenvalues, eigenvectors

    @staticmethod
    def backward(ctx, grad_w, grad_v):
        from flag_gems.ops.linalg_eig import linalg_eig_backward

        w, v = ctx.saved_tensors
        if grad_v is not None and grad_v.numel() == 0:
            grad_v = None
        if grad_w is None and grad_v is None:
            return None
        return linalg_eig_backward(grad_w, grad_v, w, v)
