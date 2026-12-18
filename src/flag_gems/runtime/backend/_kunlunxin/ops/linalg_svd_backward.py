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

"""Kunlunxin implementation of ``aten::_linalg_svd`` and its input gradient.

The generic ``flag_gems.ops._linalg_svd`` backward kernels do not compile on
the XPU backend: the fused kernel trips the backend's pipeline-event limit
(``pipeline event id 64 exceeds the limit 64``) and the transposed
``tl.dot`` operand patterns used by the coefficient kernel are miscompiled
(two transposed dots that share an operand pair corrupt each other, and a
broadcast tensor added to a dot result is dropped).  This module keeps the
same real-SVD backward formula but restructures it into single-purpose
kernels that the XPU compiler handles correctly:

    Gu  = U^T gU            Gv  = Vh gVh^T
    F_ij = 1 / (s_j^2 - s_i^2)   (zero on the diagonal)
    T_ij = F_ij ((Gu_ij - Gu_ji) s_j + s_i (Gv_ij - Gv_ji)) + diag(gS)
    C    = T - Gu diag(1/s) - diag(1/s) Gv^T
    Z    = C Vhc + diag(1/s) gVhc
    dA   = Uc Z + (gUc diag(1/s)) Vhc

Only float32 is supported, matching the generic Triton SVD contract.  The
forward reuses the one-sided Jacobi SVD that the kunlunxin ``linalg_svd``
already provides, so the factors handed to the backward are the same ones
the vendor forward produces.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .linalg_svd import _osj_svd_impl

logger = logging.getLogger(__name__)

# Drivers the native CUDA op accepts.  ``gesvd``/``gesvda`` are accepted and
# ``gesdd`` is rejected for ``aten::_linalg_svd``; the strings are
# case-sensitive.  The Triton kernels have no driver concept, so a valid
# driver only has to be accepted.
_VALID_DRIVERS = ("gesvd", "gesvda")

# Smallest power-of-two tile side used by the padded kernels.  ``tl.dot``
# needs a 16-wide tile on the float32 path, and every block below is padded
# to a power of two so the kernels never need load/store masks (the XPU
# backend miscompiles masked stores of dot results and compound load masks).
_SVD_MIN_TILE = 16
# Output tile of the input-gradient kernel.  The padded M/N dimensions are
# powers of two, so 32 divides them exactly for every supported shape.
_SVD_BWD_BLOCK = 32


def _svd_pad(size):
    padded = _SVD_MIN_TILE
    while padded < size:
        padded *= 2
    return padded


# Scratch buffers are internal to one backward call and are never returned,
# so they can be reused across calls with the same shape.  Avoiding the
# per-call ``torch.empty`` set keeps the small (launch-bound) cases close to
# the native baseline; stream ordering makes the reuse safe.
_SVD_WS_CACHE = {}
# Padded copies of the operands, keyed by the padded block shape.  They are
# written by the fused copy kernels, which is much cheaper than a
# torch.-level pad per operand (each is a separate launch).
_SVD_IN_CACHE = {}


@libentry()
@triton.jit
def _svd_bwd_copy2_kernel(
    A,
    B,
    OA,
    OB,
    M,
    N,
    MP: tl.constexpr,
    NP: tl.constexpr,
):
    """Copy two ``M x N`` contiguous matrices into two zero-padded
    ``MP x NP`` blocks (flat 1-D form)."""
    t = tl.arange(0, MP * NP)
    i = t // NP
    j = t % NP
    iv = i < M
    jv = j < N
    valid = iv & jv
    # Clamp before the load and zero afterwards: a compound load mask is
    # mis-lowered by the XPU backend, so the predicate is applied to the
    # value instead of the access.
    idx = tl.where(iv, i, 0) * N + tl.where(jv, j, 0)
    a = tl.load(A + idx)
    b = tl.load(B + idx)
    tl.store(OA + t, tl.where(valid, a, 0.0))
    tl.store(OB + t, tl.where(valid, b, 0.0))


@libentry()
@triton.jit
def _svd_bwd_copy_s_kernel(
    S,
    gS,
    OS,
    OG,
    K,
    KP: tl.constexpr,
):
    """Copy ``S``/``gS`` into padded vectors.

    The singular-value padding lanes get large negative values so the
    reciprocal differences stay finite; the padded Gram blocks are exactly
    zero, so those lanes of the coefficient matrix are zero too.  Singular
    values are non-negative, so a negative pad cannot collide with one.
    """
    t = tl.arange(0, KP)
    valid = t < K
    src = tl.where(valid, t, 0)
    s = tl.load(S + src)
    g = tl.load(gS + src)
    pad = -1.0e6 - t.to(tl.float32)
    tl.store(OS + t, tl.where(valid, s, pad))
    tl.store(OG + t, tl.where(valid, g, 0.0))


def _svd_input_workspace(device, batch, mp, np, kp):
    key = (device, tuple(batch), mp, np, kp)
    ws = _SVD_IN_CACHE.get(key)
    if ws is None:
        up = torch.zeros(batch + (mp, kp), dtype=torch.float32, device=device)
        gup = torch.zeros(batch + (mp, kp), dtype=torch.float32, device=device)
        vhp = torch.zeros(batch + (kp, np), dtype=torch.float32, device=device)
        gvhp = torch.zeros(batch + (kp, np), dtype=torch.float32, device=device)
        sp = torch.zeros(batch + (kp,), dtype=torch.float32, device=device)
        gsp = torch.zeros(batch + (kp,), dtype=torch.float32, device=device)
        ws = (up, gup, vhp, gvhp, sp, gsp)
        _SVD_IN_CACHE[key] = ws
    return ws


def _svd_workspace(device, batch, mp, np, kp):
    key = (device, tuple(batch), mp, np, kp)
    ws = _SVD_WS_CACHE.get(key)
    if ws is None:
        gu = torch.empty(batch + (kp, kp), dtype=torch.float32, device=device)
        gut = torch.empty_like(gu)
        gv = torch.empty_like(gu)
        gvt = torch.empty_like(gu)
        cbuf = torch.empty_like(gu)
        d = torch.empty(batch + (kp, np), dtype=torch.float32, device=device)
        z = torch.empty_like(d)
        ws = (gu, gut, gv, gvt, cbuf, d, z)
        _SVD_WS_CACHE[key] = ws
    return ws


@libentry()
@triton.jit
def _svd_bwd_gram_a_kernel(
    U,
    gU,
    Vh,
    gVh,
    GU,
    GV,
    MP: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    PREC: tl.constexpr,
):
    """``GU = U^T gU`` and ``GV = Vh gVh^T``.

    A transposed ``tl.dot`` operand is expressed as a transposed-pointer
    load when it is the first operand and as ``tl.trans`` of a normal load
    when it is the second: those are the two forms the XPU lowering handles
    correctly.  Computing the ``U^T gU`` / ``gU^T U`` pair in one kernel
    would also corrupt the results, so the two Gram pairs live in separate
    kernels.
    """
    kk = tl.arange(0, KP)
    mm = tl.arange(0, MP)
    nn = tl.arange(0, NP)
    ut = tl.load(U + mm[None, :] * KP + kk[:, None])
    gu = tl.load(gU + mm[:, None] * KP + kk[None, :])
    guk = tl.dot(ut, gu, input_precision=PREC)
    vh = tl.load(Vh + kk[:, None] * NP + nn[None, :])
    gvh = tl.load(gVh + kk[:, None] * NP + nn[None, :])
    gvk = tl.dot(vh, tl.trans(gvh), input_precision=PREC)
    tl.store(GU + kk[:, None] * KP + kk[None, :], guk)
    tl.store(GV + kk[:, None] * KP + kk[None, :], gvk)


@libentry()
@triton.jit
def _svd_bwd_gram_b_kernel(
    U,
    gU,
    Vh,
    gVh,
    GUT,
    GVT,
    MP: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    PREC: tl.constexpr,
):
    """``GUT = gU^T U`` and ``GVT = gVh Vh^T`` (the transposed Gram pairs)."""
    kk = tl.arange(0, KP)
    mm = tl.arange(0, MP)
    nn = tl.arange(0, NP)
    gut = tl.load(gU + mm[None, :] * KP + kk[:, None])
    u = tl.load(U + mm[:, None] * KP + kk[None, :])
    gutk = tl.dot(gut, u, input_precision=PREC)
    gvh = tl.load(gVh + kk[:, None] * NP + nn[None, :])
    vh = tl.load(Vh + kk[:, None] * NP + nn[None, :])
    gvtk = tl.dot(gvh, tl.trans(vh), input_precision=PREC)
    tl.store(GUT + kk[:, None] * KP + kk[None, :], gutk)
    tl.store(GVT + kk[:, None] * KP + kk[None, :], gvtk)


@libentry()
@triton.jit
def _svd_bwd_coeff_kernel(
    GU,
    GUT,
    GV,
    GVT,
    S,
    gS,
    C,
    KP: tl.constexpr,
):
    """Build the ``k x k`` coefficient matrix from the four Gram blocks.

    Flat 1-D indexing: XPU elementwise kernels that use 2-D block layouts are
    roughly an order of magnitude slower than the equivalent 1-D form
    (measured 60-160us vs 6-16us for ``KP`` in 16..128).
    """
    t = tl.arange(0, KP * KP)
    i = t // KP
    j = t % KP
    gu = tl.load(GU + t)
    gut = tl.load(GUT + t)
    gv = tl.load(GV + t)
    gvt = tl.load(GVT + t)
    si = tl.load(S + i)
    sj = tl.load(S + j)
    gs = tl.load(gS + i)
    ondiag = i == j
    sinv = 1.0 / si
    f = tl.where(~ondiag, 1.0 / ((sj - si) * (sj + si)), 0.0)
    tt = f * ((gu - gut) * sj + si * (gv - gvt)) + tl.where(ondiag, gs, 0.0)
    c = tt - gu * (1.0 / sj) - sinv * gvt
    tl.store(C + t, c)


@libentry()
@triton.jit
def _svd_bwd_scale_kernel(
    gVh,
    S,
    D,
    KP: tl.constexpr,
    NP: tl.constexpr,
):
    """``D = diag(1/s) gVhc`` in flat 1-D form (see ``_svd_bwd_coeff_kernel``).

    Kept out of the coefficient kernel: combining a broadcast multiply with
    the surrounding dot/layout traffic made the XPU backend produce wrong
    values.
    """
    t = tl.arange(0, KP * NP)
    i = t // NP
    gvh = tl.load(gVh + t)
    sinv = 1.0 / tl.load(S + i)
    tl.store(D + t, gvh * sinv)


@libentry()
@triton.jit
def _svd_bwd_z_kernel(
    C,
    Vh,
    D,
    Z,
    KP: tl.constexpr,
    NP: tl.constexpr,
    PREC: tl.constexpr,
):
    """``Z = C Vhc + diag(1/s) gVhc``; adding a loaded tile to the dot result
    is handled correctly by the backend (an elementwise-created tensor is
    not)."""
    kk = tl.arange(0, KP)
    nn = tl.arange(0, NP)
    c = tl.load(C + kk[:, None] * KP + kk[None, :])
    vh = tl.load(Vh + kk[:, None] * NP + nn[None, :])
    d = tl.load(D + kk[:, None] * NP + nn[None, :])
    z = tl.dot(c, vh, input_precision=PREC) + d
    tl.store(Z + kk[:, None] * NP + nn[None, :], z)


@libentry()
@triton.jit
def _svd_bwd_out_kernel(
    U,
    Vh,
    gU,
    Z,
    S,
    gA,
    MP: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PREC: tl.constexpr,
):
    """``dA = Uc Z + (gUc diag(1/s)) Vhc`` over one padded output tile."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    kk = tl.arange(0, KP)
    mm = pm * BM + tl.arange(0, BM)
    nn = pn * BN + tl.arange(0, BN)
    u = tl.load(U + mm[:, None] * KP + kk[None, :])
    z = tl.load(Z + kk[:, None] * NP + nn[None, :])
    acc = tl.dot(u, z, input_precision=PREC)
    gu = tl.load(gU + mm[:, None] * KP + kk[None, :])
    sinv = 1.0 / tl.load(S + kk[None, :])
    gus = gu * sinv
    vh = tl.load(Vh + kk[:, None] * NP + nn[None, :])
    acc += tl.dot(gus, vh, input_precision=PREC)
    tl.store(gA + mm[:, None] * NP + nn[None, :], acc)


def _svd_backward(grad_U, grad_S, grad_Vh, U, S, Vh):
    """Triton first-order gradient of the real reduced/full SVD.

    ``U``/``Vh`` may be the full factors; only the leading ``k = min(M, N)``
    columns/rows participate, matching native autograd.
    """
    k = S.shape[-1]
    m, n = U.shape[-2], Vh.shape[-1]
    batch = S.shape[:-1]
    grad_A = torch.empty(batch + (m, n), dtype=S.dtype, device=S.device)
    if k == 0 or m == 0 or n == 0:
        return grad_A.zero_()
    if S.dtype != torch.float32:
        raise TypeError(f"_svd_backward only supports float32, got {S.dtype}")
    if grad_U is None:
        grad_U = torch.zeros_like(U)
    if grad_Vh is None:
        grad_Vh = torch.zeros_like(Vh)
    if grad_S is None:
        grad_S = torch.zeros_like(S)

    u_c = U[..., :, :k]
    gu_c = grad_U[..., :, :k]
    vh_c = Vh[..., :k, :]
    gvh_c = grad_Vh[..., :k, :]

    kp = _svd_pad(k)
    mp = _svd_pad(m)
    np = _svd_pad(n)
    bm = min(_SVD_BWD_BLOCK, mp)
    bn = min(_SVD_BWD_BLOCK, np)
    n_batch = 1
    for size in batch:
        n_batch *= size
    if n_batch == 0:
        return grad_A.zero_()

    need_pad = m != mp or n != np or k != kp
    gu, gut, gv, gvt, cbuf, d, z = _svd_workspace(S.device, batch, mp, np, kp)
    # Only pad the output when the tile grid would not cover m x n exactly.
    padded_out = m != mp or n != np
    ga = torch.empty(batch + (mp, np), dtype=torch.float32, device=S.device)

    src = None
    if need_pad:
        up, gup, vhp, gvhp, sp, gsp = _svd_input_workspace(S.device, batch, mp, np, kp)
        src = (
            u_c.contiguous(),
            gu_c.contiguous(),
            vh_c.contiguous(),
            gvh_c.contiguous(),
            S.contiguous(),
            grad_S.contiguous(),
        )
    else:
        up = u_c.contiguous()
        gup = gu_c.contiguous()
        vhp = vh_c.contiguous()
        gvhp = gvh_c.contiguous()
        sp = S.contiguous()
        gsp = grad_S.contiguous()

    if batch:
        up = up.reshape(n_batch, mp, kp)
        gup = gup.reshape(n_batch, mp, kp)
        vhp = vhp.reshape(n_batch, kp, np)
        gvhp = gvhp.reshape(n_batch, kp, np)
        sp = sp.reshape(n_batch, kp)
        gsp = gsp.reshape(n_batch, kp)
        gu = gu.reshape(n_batch, kp, kp)
        gut = gut.reshape(n_batch, kp, kp)
        gv = gv.reshape(n_batch, kp, kp)
        gvt = gvt.reshape(n_batch, kp, kp)
        cbuf = cbuf.reshape(n_batch, kp, kp)
        d = d.reshape(n_batch, kp, np)
        z = z.reshape(n_batch, kp, np)
        ga = ga.reshape(n_batch, mp, np)
        if need_pad:
            src = tuple(t.reshape(n_batch, *t.shape[len(batch) :]) for t in src)

    prec = "ieee"
    grid_out = (triton.cdiv(mp, bm), triton.cdiv(np, bn))
    with torch_device_fn.device(S.device):
        for bi in range(n_batch):
            if need_pad:
                if batch:
                    uc, guc, vhc, gvhc, s_c, gs_c = (t[bi] for t in src)
                else:
                    uc, guc, vhc, gvhc, s_c, gs_c = src
                u_i = up[bi] if batch else up
                gu_i = gup[bi] if batch else gup
                vh_i = vhp[bi] if batch else vhp
                gvh_i = gvhp[bi] if batch else gvhp
                s_i = sp[bi] if batch else sp
                gs_i = gsp[bi] if batch else gsp
                _svd_bwd_copy2_kernel[(1,)](uc, guc, u_i, gu_i, m, k, MP=mp, NP=kp)
                _svd_bwd_copy2_kernel[(1,)](vhc, gvhc, vh_i, gvh_i, k, n, MP=kp, NP=np)
                _svd_bwd_copy_s_kernel[(1,)](s_c, gs_c, s_i, gs_i, k, KP=kp)
            else:
                u_i = up[bi] if batch else up
                gu_i = gup[bi] if batch else gup
                vh_i = vhp[bi] if batch else vhp
                gvh_i = gvhp[bi] if batch else gvhp
                s_i = sp[bi] if batch else sp
                gs_i = gsp[bi] if batch else gsp
            gu_o = gu[bi] if batch else gu
            gut_o = gut[bi] if batch else gut
            gv_o = gv[bi] if batch else gv
            gvt_o = gvt[bi] if batch else gvt
            c_o = cbuf[bi] if batch else cbuf
            d_o = d[bi] if batch else d
            z_o = z[bi] if batch else z
            ga_o = ga[bi] if batch else ga
            _svd_bwd_gram_a_kernel[(1,)](
                u_i,
                gu_i,
                vh_i,
                gvh_i,
                gu_o,
                gv_o,
                MP=mp,
                NP=np,
                KP=kp,
                PREC=prec,
            )
            _svd_bwd_gram_b_kernel[(1,)](
                u_i,
                gu_i,
                vh_i,
                gvh_i,
                gut_o,
                gvt_o,
                MP=mp,
                NP=np,
                KP=kp,
                PREC=prec,
            )
            _svd_bwd_coeff_kernel[(1,)](gu_o, gut_o, gv_o, gvt_o, s_i, gs_i, c_o, KP=kp)
            _svd_bwd_scale_kernel[(1,)](gvh_i, s_i, d_o, KP=kp, NP=np)
            _svd_bwd_z_kernel[(1,)](c_o, vh_i, d_o, z_o, KP=kp, NP=np, PREC=prec)
            _svd_bwd_out_kernel[grid_out](
                u_i,
                vh_i,
                gu_i,
                z_o,
                s_i,
                ga_o,
                MP=mp,
                NP=np,
                KP=kp,
                BM=bm,
                BN=bn,
                PREC=prec,
            )

    if batch:
        ga = ga.reshape(batch + (mp, np))
    if padded_out:
        return ga[..., :m, :n].contiguous()
    return ga


class _LinalgSvdBackward(torch.autograd.Function):
    """First-order autograd entry for ``aten::_linalg_svd`` on kunlunxin."""

    @staticmethod
    def forward(ctx, A, full_matrices, compute_uv, driver):
        # Autograd runs forward with grad mode disabled, so re-entering
        # ``_linalg_svd`` here cannot recurse into ``apply``.
        U, S, Vh = _linalg_svd(A, full_matrices, True, driver=driver)
        ctx.save_for_backward(U, S, Vh)
        ctx.compute_uv = compute_uv
        if not compute_uv:
            empty = A.new_empty(0)
            return empty, S, empty
        return U, S, Vh

    @staticmethod
    def backward(ctx, grad_U, grad_S, grad_Vh):
        U, S, Vh = ctx.saved_tensors
        if ctx.compute_uv:
            grad_A = _svd_backward(grad_U, grad_S, grad_Vh, U, S, Vh)
        else:
            grad_A = _svd_backward(None, grad_S, None, U, S, Vh)
        return grad_A, None, None, None


def _linalg_svd(A, full_matrices=False, compute_uv=True, *, driver=None):
    """Kunlunxin implementation of ``aten::_linalg_svd``.

    The forward uses the one-sided Jacobi SVD that ``linalg_svd`` already
    provides; the backward is the XPU-safe Triton gradient implemented in
    this module.
    """
    logger.debug("GEMS_KUNLUNXIN _LINALG_SVD")
    if driver is not None and driver not in _VALID_DRIVERS:
        raise RuntimeError(
            f"torch.linalg.svd: unknown svd driver {driver} in svd_cusolver "
            "computation. Check doc at "
            "https://pytorch.org/docs/stable/generated/torch.linalg.svd.html"
        )
    if A.dtype != torch.float32:
        raise TypeError(f"_linalg_svd only supports float32 input, got {A.dtype}")
    if torch.is_grad_enabled() and A.requires_grad:
        return _LinalgSvdBackward.apply(A, full_matrices, compute_uv, driver)
    U, S, Vh = _osj_svd_impl(A, full_matrices=full_matrices)
    if not compute_uv:
        empty = A.new_empty(0)
        return empty, S, empty
    return U, S, Vh


def linalg_svd_backward(grad_U, grad_S, grad_Vh, U, S, Vh):
    """Return the first-order input gradient from real float32 SVD factors."""
    logger.debug("GEMS_KUNLUNXIN LINALG_SVD_BACKWARD")
    if any(
        t is not None and t.dtype != torch.float32
        for t in (grad_U, grad_S, grad_Vh, U, S, Vh)
    ):
        raise TypeError(
            "linalg_svd_backward only supports float32 factors and gradients"
        )
    return _svd_backward(grad_U, grad_S, grad_Vh, U, S, Vh)
