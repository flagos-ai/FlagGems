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

Backward scratch buffers are cached per (device, stream, padded shape) with
a bounded LRU (bypassed under graph capture); the output gradient is always
freshly allocated.  Every kernel grid covers the flattened batch dimension.
The flat single-program tiles are limited to ``_SVD_MAX_TILE_ELEMS`` fp32
elements after power-of-two padding (e.g. up to 128x128); larger shapes raise
``NotImplementedError`` before any kernel launch instead of hitting the XPU
``uni_sram`` per-program resource limit.
"""

import logging
from collections import OrderedDict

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
# Maximum number of fp32 elements in any single-program flat tile after
# power-of-two padding.  The coefficient kernel keeps four ``kc x kc``
# tensors live and the Gram/scale/copy kernels keep tiles of ``mc x kc``,
# ``kc x nc`` and ``mc x nc`` live.  At k >= 256 the padded k is 256, so
# those tiles reach >= 65536 elements and exceed the XPU per-program SRAM /
# local-memory budget (``OutOfResources: uni_sram``).  The supported limit
# keeps every such tile at <= 16384 fp32 elements (e.g. up to 128x128),
# matching the largest shapes exercised by the existing suite.  Larger
# inputs fail early with a clear error instead of an XPU compiler resource
# failure; tile/chunking those kernels would be needed to lift the limit.
_SVD_MAX_TILE_ELEMS = 16384
# Bounded per-stream scratch cache.  Scratch is keyed by device, stream and
# padded shape so calls on different streams never share buffers, and entries
# are evicted LRU-style once the bound is exceeded (no unbounded retention).
# Stream capture bypasses the cache and allocates a private buffer per call so
# a captured graph never aliases scratch from another capture/replay.
_SVD_SCRATCH_CACHE = OrderedDict()
_SVD_SCRATCH_CACHE_MAX = 8


def _svd_scratch_key(device, n_batch, mp, np, kp, s_stride, need_pad):
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(device)
        stream_id = getattr(stream, "cuda_stream", None)
        if stream_id is None:
            stream_id = id(stream)
    except Exception:
        return None
    return (
        str(device),
        stream_id,
        n_batch,
        mp,
        np,
        kp,
        s_stride,
        need_pad,
    )


def _svd_pad(size):
    padded = _SVD_MIN_TILE
    while padded < size:
        padded *= 2
    return padded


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
    BATCHED: tl.constexpr,
):
    """Copy two ``M x N`` contiguous matrices into two zero-padded
    ``MP x NP`` blocks (flat 1-D form); one program per batch entry."""
    if BATCHED:
        bid = tl.program_id(0)
        src_off = bid * M * N
        dst_off = bid * MP * NP
    else:
        src_off = 0
        dst_off = 0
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
    a = tl.load(A + src_off + idx)
    b = tl.load(B + src_off + idx)
    tl.store(OA + dst_off + t, tl.where(valid, a, 0.0))
    tl.store(OB + dst_off + t, tl.where(valid, b, 0.0))


@libentry()
@triton.jit
def _svd_bwd_copy_s_kernel(
    S,
    gS,
    OS,
    OG,
    K,
    KP: tl.constexpr,
    KS: tl.constexpr,
    BATCHED: tl.constexpr,
):
    """Copy ``S``/``gS`` into padded vectors; one program per batch entry.

    The singular-value padding lanes get large negative values so the
    reciprocal differences stay finite; the padded Gram blocks are exactly
    zero, so those lanes of the coefficient matrix are zero too.  Singular
    values are non-negative, so a negative pad cannot collide with one.
    ``KS`` is the padded row stride: the XPU backend lowers a 1-D vector
    store below 64 elements at 64-lane width, so a padded row is kept at
    >= 64 elements to keep those lanes inside the buffer.
    """
    if BATCHED:
        bid = tl.program_id(0)
        src_off = bid * K
        dst_off = bid * KS
    else:
        src_off = 0
        dst_off = 0
    t = tl.arange(0, KP)
    valid = t < K
    src = tl.where(valid, t, 0)
    s = tl.load(S + src_off + src)
    g = tl.load(gS + src_off + src)
    pad = -1.0e6 - t.to(tl.float32)
    tl.store(OS + dst_off + t, tl.where(valid, s, pad))
    tl.store(OG + dst_off + t, tl.where(valid, g, 0.0))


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
    BATCHED: tl.constexpr,
):
    """``GU = U^T gU`` and ``GV = Vh gVh^T``; one program per batch entry.

    A transposed ``tl.dot`` operand is expressed as a transposed-pointer
    load when it is the first operand and as ``tl.trans`` of a normal load
    when it is the second: those are the two forms the XPU lowering handles
    correctly.  Computing the ``U^T gU`` / ``gU^T U`` pair in one kernel
    would also corrupt the results, so the two Gram pairs live in separate
    kernels.
    """
    if BATCHED:
        bid = tl.program_id(0)
        u_off = bid * MP * KP
        vh_off = bid * KP * NP
        g_off = bid * KP * KP
    else:
        u_off = 0
        vh_off = 0
        g_off = 0
    kk = tl.arange(0, KP)
    mm = tl.arange(0, MP)
    nn = tl.arange(0, NP)
    ut = tl.load(U + u_off + mm[None, :] * KP + kk[:, None])
    gu = tl.load(gU + u_off + mm[:, None] * KP + kk[None, :])
    guk = tl.dot(ut, gu, input_precision=PREC)
    vh = tl.load(Vh + vh_off + kk[:, None] * NP + nn[None, :])
    gvh = tl.load(gVh + vh_off + kk[:, None] * NP + nn[None, :])
    gvk = tl.dot(vh, tl.trans(gvh), input_precision=PREC)
    tl.store(GU + g_off + kk[:, None] * KP + kk[None, :], guk)
    tl.store(GV + g_off + kk[:, None] * KP + kk[None, :], gvk)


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
    BATCHED: tl.constexpr,
):
    """``GUT = gU^T U`` and ``GVT = gVh Vh^T``; one program per batch entry."""
    if BATCHED:
        bid = tl.program_id(0)
        u_off = bid * MP * KP
        vh_off = bid * KP * NP
        g_off = bid * KP * KP
    else:
        u_off = 0
        vh_off = 0
        g_off = 0
    kk = tl.arange(0, KP)
    mm = tl.arange(0, MP)
    nn = tl.arange(0, NP)
    gut = tl.load(gU + u_off + mm[None, :] * KP + kk[:, None])
    u = tl.load(U + u_off + mm[:, None] * KP + kk[None, :])
    gutk = tl.dot(gut, u, input_precision=PREC)
    gvh = tl.load(gVh + vh_off + kk[:, None] * NP + nn[None, :])
    vh = tl.load(Vh + vh_off + kk[:, None] * NP + nn[None, :])
    gvtk = tl.dot(gvh, tl.trans(vh), input_precision=PREC)
    tl.store(GUT + g_off + kk[:, None] * KP + kk[None, :], gutk)
    tl.store(GVT + g_off + kk[:, None] * KP + kk[None, :], gvtk)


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
    KS: tl.constexpr,
    BATCHED: tl.constexpr,
):
    """Build the ``k x k`` coefficient matrix from the four Gram blocks.

    Flat 1-D indexing: XPU elementwise kernels that use 2-D block layouts are
    roughly an order of magnitude slower than the equivalent 1-D form
    (measured 60-160us vs 6-16us for ``KP`` in 16..128).  One program builds
    one ``KP x KP`` block per batch entry.
    """
    if BATCHED:
        bid = tl.program_id(0)
        g_off = bid * KP * KP
        s_off = bid * KS
    else:
        g_off = 0
        s_off = 0
    t = tl.arange(0, KP * KP)
    i = t // KP
    j = t % KP
    gu = tl.load(GU + g_off + t)
    gut = tl.load(GUT + g_off + t)
    gv = tl.load(GV + g_off + t)
    gvt = tl.load(GVT + g_off + t)
    si = tl.load(S + s_off + i)
    sj = tl.load(S + s_off + j)
    gs = tl.load(gS + s_off + i)
    ondiag = i == j
    sinv = 1.0 / si
    f = tl.where(~ondiag, 1.0 / ((sj - si) * (sj + si)), 0.0)
    tt = f * ((gu - gut) * sj + si * (gv - gvt)) + tl.where(ondiag, gs, 0.0)
    c = tt - gu * (1.0 / sj) - sinv * gvt
    tl.store(C + g_off + t, c)


@libentry()
@triton.jit
def _svd_bwd_scale_kernel(
    gVh,
    S,
    D,
    KP: tl.constexpr,
    NP: tl.constexpr,
    KS: tl.constexpr,
    BATCHED: tl.constexpr,
):
    """``D = diag(1/s) gVhc`` in flat 1-D form (see ``_svd_bwd_coeff_kernel``).

    Kept out of the coefficient kernel: combining a broadcast multiply with
    the surrounding dot/layout traffic made the XPU backend produce wrong
    values.  One program handles one ``KP x NP`` block per batch entry.
    """
    if BATCHED:
        bid = tl.program_id(0)
        d_off = bid * KP * NP
        s_off = bid * KS
    else:
        d_off = 0
        s_off = 0
    t = tl.arange(0, KP * NP)
    i = t // NP
    gvh = tl.load(gVh + d_off + t)
    sinv = 1.0 / tl.load(S + s_off + i)
    tl.store(D + d_off + t, gvh * sinv)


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
    BATCHED: tl.constexpr,
):
    """``Z = C Vhc + diag(1/s) gVhc``; adding a loaded tile to the dot result
    is handled correctly by the backend (an elementwise-created tensor is
    not).  One program handles one batch entry."""
    if BATCHED:
        bid = tl.program_id(0)
        c_off = bid * KP * KP
        vh_off = bid * KP * NP
    else:
        c_off = 0
        vh_off = 0
    kk = tl.arange(0, KP)
    nn = tl.arange(0, NP)
    c = tl.load(C + c_off + kk[:, None] * KP + kk[None, :])
    vh = tl.load(Vh + vh_off + kk[:, None] * NP + nn[None, :])
    d = tl.load(D + vh_off + kk[:, None] * NP + nn[None, :])
    z = tl.dot(c, vh, input_precision=PREC) + d
    tl.store(Z + vh_off + kk[:, None] * NP + nn[None, :], z)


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
    KS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PREC: tl.constexpr,
    BATCHED: tl.constexpr,
):
    """``dA = Uc Z + (gUc diag(1/s)) Vhc`` over one padded output tile.

    A flat 1-D grid indexes (batch, output tile) so one launch covers the
    whole batch; ``BM``/``BN`` divide the padded ``MP``/``NP`` exactly."""
    gy = NP // BN
    if BATCHED:
        pid = tl.program_id(0)
        per_batch = (MP // BM) * gy
        bid = pid // per_batch
        tile = pid % per_batch
        pm = tile // gy
        pn = tile % gy
        u_off = bid * MP * KP
        vh_off = bid * KP * NP
        s_off = bid * KS
        ga_off = bid * MP * NP
    else:
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        u_off = 0
        vh_off = 0
        s_off = 0
        ga_off = 0
    kk = tl.arange(0, KP)
    mm = pm * BM + tl.arange(0, BM)
    nn = pn * BN + tl.arange(0, BN)
    u = tl.load(U + u_off + mm[:, None] * KP + kk[None, :])
    z = tl.load(Z + vh_off + kk[:, None] * NP + nn[None, :])
    acc = tl.dot(u, z, input_precision=PREC)
    gu = tl.load(gU + u_off + mm[:, None] * KP + kk[None, :])
    sinv = 1.0 / tl.load(S + s_off + kk[None, :])
    gus = gu * sinv
    vh = tl.load(Vh + vh_off + kk[:, None] * NP + nn[None, :])
    acc += tl.dot(gus, vh, input_precision=PREC)
    tl.store(gA + ga_off + mm[:, None] * NP + nn[None, :], acc)


def _svd_backward(grad_U, grad_S, grad_Vh, U, S, Vh):
    """Triton first-order gradient of the real reduced/full SVD.

    ``U``/``Vh`` may be the full factors; only the leading ``k = min(M, N)``
    columns/rows participate, matching native autograd.  Scratch buffers use
    a bounded per-(device, stream, shape) cache (bypassed under capture), and
    every kernel grid covers the flattened batch dimension.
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

    kp = _svd_pad(k)
    mp = _svd_pad(m)
    np = _svd_pad(n)
    if max(kp * kp, mp * kp, kp * np, mp * np) > _SVD_MAX_TILE_ELEMS:
        raise NotImplementedError(
            "_linalg_svd backward on kunlunxin supports at most "
            f"{_SVD_MAX_TILE_ELEMS} fp32 elements per padded tile "
            f"(power-of-two padded shape {mp}x{np}, kp={kp}); got "
            f"m={m}, n={n}, k={k}.  Tile/chunk the kernels to lift this limit."
        )
    bm = min(_SVD_BWD_BLOCK, mp)
    bn = min(_SVD_BWD_BLOCK, np)
    n_batch = 1
    for size in batch:
        n_batch *= size
    if n_batch == 0:
        return grad_A.zero_()

    # Flatten the batch dimension for every kernel launch.  Unbatched inputs
    # keep their 2-D/1-D contiguous layout (the kernels add batch offsets to
    # the pointer, so batch 0 addresses are identical).
    u_c = U[..., :, :k].contiguous()
    gu_c = grad_U[..., :, :k].contiguous()
    vh_c = Vh[..., :k, :].contiguous()
    gvh_c = grad_Vh[..., :k, :].contiguous()
    s_c = S.contiguous()
    gs_c = grad_S.contiguous()
    if batch:
        u_c = u_c.reshape(n_batch, m, k)
        gu_c = gu_c.reshape(n_batch, m, k)
        vh_c = vh_c.reshape(n_batch, k, n)
        gvh_c = gvh_c.reshape(n_batch, k, n)
        s_c = s_c.reshape(n_batch, k)
        gs_c = gs_c.reshape(n_batch, k)

    need_pad = m != mp or n != np or k != kp
    # Only pad the output when the tile grid would not cover m x n exactly.
    padded_out = m != mp or n != np
    # A 1-D vector store with fewer than 64 lanes is lowered at 64-lane
    # width on XPU (copy_s computes lanes 0..63 even for KP=16/32), so each
    # padded S row is allocated with at least 64 lanes to keep those lanes
    # inside the buffer.
    s_stride = max(kp, 64) if need_pad else kp
    # Scratch is cached per (device, stream, padded shape) with a bounded LRU
    # and bypassed under graph capture; the returned output tensor is always
    # freshly allocated.
    key = _svd_scratch_key(S.device, n_batch, mp, np, kp, s_stride, need_pad)
    cached = _SVD_SCRATCH_CACHE.get(key) if key is not None else None
    if cached is not None:
        _SVD_SCRATCH_CACHE.move_to_end(key)
        gu, gut, gv, gvt, cbuf, d, z, pad_views, _scratch = cached
        if need_pad:
            up, gup, vhp, gvhp, sp, gsp = pad_views
        else:
            up, gup, vhp, gvhp, sp, gsp = u_c, gu_c, vh_c, gvh_c, s_c, gs_c
    else:
        up_n = 2 * n_batch * mp * kp if need_pad else 0
        vh_n = 2 * n_batch * kp * np if need_pad else 0
        s_n = 2 * n_batch * s_stride if need_pad else 0
        mats_n = 5 * n_batch * kp * kp
        dz_n = 2 * n_batch * kp * np
        scratch = torch.empty(
            up_n + vh_n + s_n + mats_n + dz_n,
            dtype=torch.float32,
            device=S.device,
        )
        off = 0
        pad_views = None
        if need_pad:
            up_gup = scratch[off : off + up_n].view(2, n_batch, mp, kp)
            off += up_n
            vh_gvh = scratch[off : off + vh_n].view(2, n_batch, kp, np)
            off += vh_n
            s_gs = scratch[off : off + s_n].view(2, n_batch, s_stride)
            off += s_n
            up, gup = up_gup[0], up_gup[1]
            vhp, gvhp = vh_gvh[0], vh_gvh[1]
            sp, gsp = s_gs[0], s_gs[1]
            pad_views = (up, gup, vhp, gvhp, sp, gsp)
        else:
            up, gup, vhp, gvhp, sp, gsp = u_c, gu_c, vh_c, gvh_c, s_c, gs_c
        mats = scratch[off : off + mats_n].view(5, n_batch, kp, kp)
        off += mats_n
        gu, gut, gv, gvt, cbuf = mats[0], mats[1], mats[2], mats[3], mats[4]
        dz = scratch[off : off + dz_n].view(2, n_batch, kp, np)
        d, z = dz[0], dz[1]
        if key is not None:
            _SVD_SCRATCH_CACHE[key] = (
                gu,
                gut,
                gv,
                gvt,
                cbuf,
                d,
                z,
                pad_views,
                scratch,
            )
            while len(_SVD_SCRATCH_CACHE) > _SVD_SCRATCH_CACHE_MAX:
                _SVD_SCRATCH_CACHE.popitem(last=False)
    ga = torch.empty(batch + (mp, np), dtype=torch.float32, device=S.device)

    batched = n_batch > 1
    prec = "ieee"
    gx = triton.cdiv(mp, bm)
    gy = triton.cdiv(np, bn)
    grid_out = (gx * gy * n_batch,) if batched else (gx, gy)
    with torch_device_fn.device(S.device):
        if need_pad:
            _svd_bwd_copy2_kernel[(n_batch,)](
                u_c, gu_c, up, gup, m, k, MP=mp, NP=kp, BATCHED=batched
            )
            _svd_bwd_copy2_kernel[(n_batch,)](
                vh_c, gvh_c, vhp, gvhp, k, n, MP=kp, NP=np, BATCHED=batched
            )
            _svd_bwd_copy_s_kernel[(n_batch,)](
                s_c, gs_c, sp, gsp, k, KP=kp, KS=s_stride, BATCHED=batched
            )
        _svd_bwd_gram_a_kernel[(n_batch,)](
            up,
            gup,
            vhp,
            gvhp,
            gu,
            gv,
            MP=mp,
            NP=np,
            KP=kp,
            PREC=prec,
            BATCHED=batched,
        )
        _svd_bwd_gram_b_kernel[(n_batch,)](
            up,
            gup,
            vhp,
            gvhp,
            gut,
            gvt,
            MP=mp,
            NP=np,
            KP=kp,
            PREC=prec,
            BATCHED=batched,
        )
        _svd_bwd_coeff_kernel[(n_batch,)](
            gu, gut, gv, gvt, sp, gsp, cbuf, KP=kp, KS=s_stride, BATCHED=batched
        )
        _svd_bwd_scale_kernel[(n_batch,)](
            gvhp, sp, d, KP=kp, NP=np, KS=s_stride, BATCHED=batched
        )
        _svd_bwd_z_kernel[(n_batch,)](
            cbuf, vhp, d, z, KP=kp, NP=np, PREC=prec, BATCHED=batched
        )
        _svd_bwd_out_kernel[grid_out](
            up,
            vhp,
            gup,
            z,
            sp,
            ga,
            MP=mp,
            NP=np,
            KP=kp,
            KS=s_stride,
            BM=bm,
            BN=bn,
            PREC=prec,
            BATCHED=batched,
        )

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
