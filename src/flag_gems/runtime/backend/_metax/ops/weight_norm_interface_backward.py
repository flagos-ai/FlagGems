"""weight_norm_interface_backward (Triton).

aten::_weight_norm_interface_backward(grad_w, saved_v, saved_g, saved_norms, dim)
    -> (grad_v, grad_g)

View the operand as (P, K, R): P = prod(shape[:dim]), K = shape[dim],
R = prod(shape[dim+1:]).  The K groups are indexed by the position along
``dim``; each group reduces over every other axis:

    s[k]          = sum_{p, r} grad_w[p,k,r] * saved_v[p,k,r]
    grad_g[k]     = s[k] / norms[k]
    grad_v[p,k,r] = grad_w[p,k,r] * (g[k] / norms[k])
                    - saved_v[p,k,r] * (g[k] * s[k]) / norms[k]**3

Layout classes (each is a single launch when the reduction span is register
resident, otherwise a deterministic split reduction into a private fp32
partial buffer plus a fully parallel finalize/elementwise kernel):

  P == 1 : group axis is followed by the contiguous reduction axis; tiles are
           [BLOCK_K, BLOCK_R] with R innermost, the split axis is R.
  P > 1  : the reduction axis crosses the outer/strided axes; tiles are
           [BLOCK_P, BLOCK_K] with K innermost, the split axis is P.

Every hot path has a contiguous-operand kernel plus a generic stride-aware
variant for non-contiguous operands.  Tile shape and warp count for the
memory-bound P == 1 kernels come from a bounded per-shape autotune (the tuner
measures on the active device, so a C500 run re-tunes instead of inheriting
C550 winners); the launch-bound small shapes bypass the tuner to keep their
per-call cost minimal.  All math is fp32 (fp16/bf16 accumulate in fp32) and is
rounded only at the stores.  No epsilon, no clamping: a zero norm propagates
inf/nan exactly as the reference does.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CAP_TILE = 4096  # max elements of one register tile (per tensor)
_MAX_SINGLE_R = 4096  # fused single-pass limit for the P == 1 class
_TARGET_PROGRAMS = 512  # grid target used by the static block-size heuristics
_TUNE_MIN = 32768  # below this element count skip autotune (launch bound)
_NPMAX = 16  # max reduction splits for the P == 1 long-R class

_FUSED_CFGS = [
    triton.Config({"BLOCK_K": 1}, num_warps=1),
    triton.Config({"BLOCK_K": 1}, num_warps=4),
    triton.Config({"BLOCK_K": 2}, num_warps=2),
    triton.Config({"BLOCK_K": 2}, num_warps=4),
    triton.Config({"BLOCK_K": 4}, num_warps=4),
    triton.Config({"BLOCK_K": 8}, num_warps=4),
    triton.Config({"BLOCK_K": 8}, num_warps=8),
]

_RED_CFGS = [
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 1024}, num_warps=4),
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 1024}, num_warps=8),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 1024}, num_warps=4),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 1024}, num_warps=8),
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 2048}, num_warps=8),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 2048}, num_warps=8),
]

# BLOCK_NP lives in the config rather than in the call: passing it per call
# while other constexprs came from the config made this Triton build bind the
# keyword twice.  NSPLIT is capped at _NPMAX on the host and the partial
# reduction is mask-guarded, so a fixed BLOCK_NP is exact.
_FIN_CFGS = [
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 1024, "BLOCK_NP": _NPMAX}, num_warps=4),
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 1024, "BLOCK_NP": _NPMAX}, num_warps=8),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 1024, "BLOCK_NP": _NPMAX}, num_warps=4),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 1024, "BLOCK_NP": _NPMAX}, num_warps=8),
    triton.Config({"BLOCK_K": 2, "BLOCK_R": 2048, "BLOCK_NP": _NPMAX}, num_warps=8),
    triton.Config({"BLOCK_K": 4, "BLOCK_R": 2048, "BLOCK_NP": _NPMAX}, num_warps=8),
]


@triton.autotune(configs=_FUSED_CFGS, key=["K", "R"])
@triton.jit
def _fused_r_c(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    gv_ptr,
    gg_ptr,
    K,
    R,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """P == 1, contiguous operands, BLOCK_R >= R: each input read once."""
    pid = tl.program_id(0)
    ks = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K
    row = ks * R
    rs = tl.arange(0, BLOCK_R)
    m = kmask[:, None] & (rs < R)[None, :]

    a = tl.load(gw_ptr + row[:, None] + rs[None, :], mask=m, other=0.0).to(tl.float32)
    b = tl.load(v_ptr + row[:, None] + rs[None, :], mask=m, other=0.0).to(tl.float32)
    s = tl.sum(a * b, 1)

    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    tl.store(gg_ptr + ks, s / nval, mask=kmask)
    tl.store(
        gv_ptr + row[:, None] + rs[None, :],
        a * (gval / nval)[:, None] - b * ((gval * s) / n3)[:, None],
        mask=m,
    )


@triton.jit
def _fused_r(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    gv_ptr,
    gg_ptr,
    K,
    R,
    skw,
    skv,
    srw,
    srv,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P == 1, generic (possibly strided) operands, BLOCK_R >= R."""
    pid = tl.program_id(0)
    ks = pid * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K
    if GWC:
        gwrow = ks * R
    else:
        gwrow = ks * skw
    if VC:
        vrow = ks * R
    else:
        vrow = ks * skv
    orow = ks * R

    rs = tl.arange(0, BLOCK_R)
    m = kmask[:, None] & (rs < R)[None, :]

    if GWC:
        a = tl.load(gw_ptr + gwrow[:, None] + rs[None, :], mask=m, other=0.0).to(
            tl.float32
        )
    else:
        a = tl.load(gw_ptr + gwrow[:, None] + rs[None, :] * srw, mask=m, other=0.0).to(
            tl.float32
        )
    if VC:
        b = tl.load(v_ptr + vrow[:, None] + rs[None, :], mask=m, other=0.0).to(
            tl.float32
        )
    else:
        b = tl.load(v_ptr + vrow[:, None] + rs[None, :] * srv, mask=m, other=0.0).to(
            tl.float32
        )

    s = tl.sum(a * b, 1)
    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    alpha = gval / nval
    beta = (gval * s) / n3
    out = a * alpha[:, None] - b * beta[:, None]
    tl.store(gv_ptr + orow[:, None] + rs[None, :], out, mask=m)
    tl.store(gg_ptr + ks, s / nval, mask=kmask)


@triton.autotune(configs=_RED_CFGS, key=["K", "R", "NSPLIT"])
@triton.jit
def _red_r(
    gw_ptr,
    v_ptr,
    part_ptr,
    K,
    R,
    skw,
    skv,
    srw,
    srv,
    NSPLIT,
    RCHUNK,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P == 1, long R: partial group sums over one R range (no atomics)."""
    pid_k = tl.program_id(0)
    pid_s = tl.program_id(1)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K
    if GWC:
        gwrow = ks * R
    else:
        gwrow = ks * skw
    if VC:
        vrow = ks * R
    else:
        vrow = ks * skv

    r_start = pid_s * RCHUNK
    r_end = tl.minimum(r_start + RCHUNK, R)

    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for r0 in range(r_start, r_end, BLOCK_R):
        rs = r0 + tl.arange(0, BLOCK_R)
        m = kmask[:, None] & (rs < r_end)[None, :]
        if GWC:
            a = tl.load(gw_ptr + gwrow[:, None] + rs[None, :], mask=m, other=0.0).to(
                tl.float32
            )
        else:
            a = tl.load(
                gw_ptr + gwrow[:, None] + rs[None, :] * srw, mask=m, other=0.0
            ).to(tl.float32)
        if VC:
            b = tl.load(v_ptr + vrow[:, None] + rs[None, :], mask=m, other=0.0).to(
                tl.float32
            )
        else:
            b = tl.load(
                v_ptr + vrow[:, None] + rs[None, :] * srv, mask=m, other=0.0
            ).to(tl.float32)
        acc += tl.sum(a * b, 1)
    tl.store(part_ptr + pid_s * K + ks, acc, mask=kmask)


@triton.autotune(configs=_FIN_CFGS, key=["K", "R", "NSPLIT"])
@triton.jit
def _fin_r(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    part_ptr,
    gv_ptr,
    gg_ptr,
    K,
    R,
    skw,
    skv,
    srw,
    srv,
    NSPLIT,
    RCHUNK,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_NP: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P == 1, long R: finalize partials and write grad_v over one R range."""
    pid_k = tl.program_id(0)
    pid_s = tl.program_id(1)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K
    if GWC:
        gwrow = ks * R
    else:
        gwrow = ks * skw
    if VC:
        vrow = ks * R
    else:
        vrow = ks * skv
    orow = ks * R

    nps = tl.arange(0, BLOCK_NP)
    pv = tl.load(
        part_ptr + nps[:, None] * K + ks[None, :],
        mask=(nps < NSPLIT)[:, None] & kmask[None, :],
        other=0.0,
    )
    s = tl.sum(pv, 0)
    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    alpha = gval / nval
    beta = (gval * s) / n3
    if pid_s == 0:
        tl.store(gg_ptr + ks, s / nval, mask=kmask)

    r_start = pid_s * RCHUNK
    r_end = tl.minimum(r_start + RCHUNK, R)
    for r0 in range(r_start, r_end, BLOCK_R):
        rs = r0 + tl.arange(0, BLOCK_R)
        m = kmask[:, None] & (rs < r_end)[None, :]
        if GWC:
            a = tl.load(gw_ptr + gwrow[:, None] + rs[None, :], mask=m, other=0.0).to(
                tl.float32
            )
        else:
            a = tl.load(
                gw_ptr + gwrow[:, None] + rs[None, :] * srw, mask=m, other=0.0
            ).to(tl.float32)
        if VC:
            b = tl.load(v_ptr + vrow[:, None] + rs[None, :], mask=m, other=0.0).to(
                tl.float32
            )
        else:
            b = tl.load(
                v_ptr + vrow[:, None] + rs[None, :] * srv, mask=m, other=0.0
            ).to(tl.float32)
        tl.store(
            gv_ptr + orow[:, None] + rs[None, :],
            a * alpha[:, None] - b * beta[:, None],
            mask=m,
        )


@triton.jit
def _fused_p_c(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    gv_ptr,
    gg_ptr,
    P,
    K,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """P > 1, R == 1, contiguous, small total: one program per reduction."""
    ks = tl.arange(0, BLOCK_K)
    kmask = ks < K
    ps = tl.arange(0, BLOCK_P)
    m = (ps < P)[:, None] & kmask[None, :]
    off = ps[:, None] * K + ks[None, :]

    a = tl.load(gw_ptr + off, mask=m, other=0.0).to(tl.float32)
    b = tl.load(v_ptr + off, mask=m, other=0.0).to(tl.float32)
    s = tl.sum(a * b, 0)

    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    alpha = gval / nval
    beta = (gval * s) / n3
    out = a * alpha[None, :] - b * beta[None, :]
    tl.store(gv_ptr + off, out, mask=m)
    tl.store(gg_ptr + ks, s / nval, mask=kmask)


@triton.jit
def _fused_p(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    gv_ptr,
    gg_ptr,
    P,
    K,
    spw,
    skw,
    spv,
    skv,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P > 1, R == 1, small total: one program spans the whole reduction."""
    ks = tl.arange(0, BLOCK_K)
    kmask = ks < K
    ps = tl.arange(0, BLOCK_P)
    m = (ps < P)[:, None] & kmask[None, :]

    if GWC:
        aoff = ps[:, None] * K + ks[None, :]
    else:
        aoff = ps[:, None] * spw + ks[None, :] * skw
    if VC:
        voff = ps[:, None] * K + ks[None, :]
    else:
        voff = ps[:, None] * spv + ks[None, :] * skv

    a = tl.load(gw_ptr + aoff, mask=m, other=0.0).to(tl.float32)
    b = tl.load(v_ptr + voff, mask=m, other=0.0).to(tl.float32)
    s = tl.sum(a * b, 0)

    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    alpha = gval / nval
    beta = (gval * s) / n3
    out = a * alpha[None, :] - b * beta[None, :]
    tl.store(gv_ptr + ps[:, None] * K + ks[None, :], out, mask=m)
    tl.store(gg_ptr + ks, s / nval, mask=kmask)


@triton.jit
def _red_p(
    gw_ptr,
    v_ptr,
    part_ptr,
    P,
    K,
    R,
    spw,
    skw,
    srw,
    spv,
    skv,
    srv,
    PCHUNK,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P > 1: partial group sums over one P range (no atomics)."""
    pid_k = tl.program_id(0)
    pid_p = tl.program_id(1)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K
    p_start = pid_p * PCHUNK
    p_end = tl.minimum(p_start + PCHUNK, P)

    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for r in range(0, R):
        for p0 in range(p_start, p_end, BLOCK_P):
            ps = p0 + tl.arange(0, BLOCK_P)
            m = (ps < p_end)[:, None] & kmask[None, :]
            if GWC:
                aoff = ps[:, None] * (K * R) + ks[None, :] * R + r
            else:
                aoff = ps[:, None] * spw + ks[None, :] * skw + r * srw
            if VC:
                voff = ps[:, None] * (K * R) + ks[None, :] * R + r
            else:
                voff = ps[:, None] * spv + ks[None, :] * skv + r * srv
            a = tl.load(gw_ptr + aoff, mask=m, other=0.0).to(tl.float32)
            b = tl.load(v_ptr + voff, mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(a * b, 0)
    tl.store(part_ptr + pid_p * K + ks, acc, mask=kmask)


@triton.jit
def _fin_p(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    part_ptr,
    gv_ptr,
    gg_ptr,
    P,
    K,
    R,
    NP,
    spw,
    skw,
    srw,
    spv,
    skv,
    srv,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_NP: tl.constexpr,
    GWC: tl.constexpr,
    VC: tl.constexpr,
):
    """P > 1: finalize partials -> alpha/beta and write grad_v (parallel)."""
    pid_p = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = ks < K

    nps = tl.arange(0, BLOCK_NP)
    pv = tl.load(
        part_ptr + nps[:, None] * K + ks[None, :],
        mask=(nps < NP)[:, None] & kmask[None, :],
        other=0.0,
    )
    s = tl.sum(pv, 0)
    gval = tl.load(g_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + ks, mask=kmask, other=1.0).to(tl.float32)
    n3 = nval * nval * nval
    alpha = gval / nval
    beta = (gval * s) / n3
    if pid_p == 0:
        tl.store(gg_ptr + ks, s / nval, mask=kmask)

    ps = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    m = (ps < P)[:, None] & kmask[None, :]
    for r in range(0, R):
        if GWC:
            aoff = ps[:, None] * (K * R) + ks[None, :] * R + r
        else:
            aoff = ps[:, None] * spw + ks[None, :] * skw + r * srw
        if VC:
            voff = ps[:, None] * (K * R) + ks[None, :] * R + r
        else:
            voff = ps[:, None] * spv + ks[None, :] * skv + r * srv
        a = tl.load(gw_ptr + aoff, mask=m, other=0.0).to(tl.float32)
        b = tl.load(v_ptr + voff, mask=m, other=0.0).to(tl.float32)
        tl.store(
            gv_ptr + ps[:, None] * (K * R) + ks[None, :] * R + r,
            a * alpha[None, :] - b * beta[None, :],
            mask=m,
        )


def _next_pow2(x):
    x = int(x)
    return 1 << (x - 1).bit_length() if x > 1 else 1


def _nwarps(tile):
    """Warps so each thread holds >= 16 fp32 of one tile."""
    if tile <= 256:
        return 1
    nw = tile // 512
    if nw < 2:
        nw = 2
    if nw > 8:
        nw = 8
    return nw


def _blocks(k, cap):
    """Power-of-two BLOCK_K that yields about _TARGET_PROGRAMS programs."""
    want = (k + _TARGET_PROGRAMS - 1) // _TARGET_PROGRAMS
    blk = _next_pow2(want)
    if blk > cap:
        blk = cap
    if blk > k:
        blk = _next_pow2(k)
    return blk if blk >= 1 else 1


def _split_strides(t, dim):
    """(sp, sk, sr) for the (P, K, R) view of ``t``; raise if inexpressible."""
    st = t.stride()
    sz = t.shape
    nd = len(sz)
    for i in range(dim - 1):
        if st[i] != sz[i + 1] * st[i + 1]:
            raise ValueError("weight_norm_interface_backward: unsupported layout")
    for i in range(dim + 1, nd - 1):
        if st[i] != sz[i + 1] * st[i + 1]:
            raise ValueError("weight_norm_interface_backward: unsupported layout")
    sp = st[dim - 1] if dim > 0 else 0
    sr = st[dim + 1] if dim + 1 < nd else 0
    return sp, st[dim], sr


def weight_norm_interface_backward(grad_w, saved_v, saved_g, saved_norms, dim):
    logger.debug("GEMS_METAX WEIGHT_NORM_INTERFACE_BACKWARD")
    nd = grad_w.dim()
    if dim < 0:
        dim += nd
    K = grad_w.shape[dim]
    total = grad_w.numel()

    gw_c = grad_w.is_contiguous()
    v_c = saved_v.is_contiguous()
    if gw_c:
        grad_v = torch.empty_like(grad_w)
        spw = skw = srw = 0
    else:
        grad_v = torch.empty(grad_w.shape, dtype=grad_w.dtype, device=grad_w.device)
        spw, skw, srw = _split_strides(grad_w, dim)
    if saved_g.is_contiguous():
        grad_g = torch.empty_like(saved_g)
    else:
        grad_g = torch.empty(saved_g.shape, dtype=saved_g.dtype, device=saved_g.device)
    if total == 0 or K == 0:
        return grad_v, grad_g

    P = 1
    for i in range(dim):
        P *= grad_w.shape[i]
    R = total // (P * K)
    flat = gw_c and v_c
    if v_c:
        spv = skv = srv = 0
    else:
        spv, skv, srv = _split_strides(saved_v, dim)

    if P == 1:
        if R <= _MAX_SINGLE_R:
            blk_r = _next_pow2(R)
            blk_k = _blocks(K, max(1, _CAP_TILE // blk_r))
            if flat and total >= _TUNE_MIN:
                _fused_r_c[
                    lambda META: ((K + META["BLOCK_K"] - 1) // META["BLOCK_K"],)
                ](
                    grad_w,
                    saved_v,
                    saved_g,
                    saved_norms,
                    grad_v,
                    grad_g,
                    K,
                    R,
                    BLOCK_R=blk_r,
                )
            else:
                _fused_r[((K + blk_k - 1) // blk_k,)](
                    grad_w,
                    saved_v,
                    saved_g,
                    saved_norms,
                    grad_v,
                    grad_g,
                    K,
                    R,
                    skw,
                    skv,
                    srw,
                    srv,
                    BLOCK_K=blk_k,
                    BLOCK_R=blk_r,
                    GWC=gw_c,
                    VC=v_c,
                    num_warps=_nwarps(blk_k * blk_r),
                )
            return grad_v, grad_g

        blk_k = _blocks(K, 64)
        if blk_k < 2 and K >= 2:
            blk_k = 2
        grid_k = (K + blk_k - 1) // blk_k
        nsplit = (_TARGET_PROGRAMS + grid_k - 1) // grid_k
        if nsplit < 1:
            nsplit = 1
        if nsplit > _NPMAX:
            nsplit = _NPMAX
        rchunk = (R + nsplit - 1) // nsplit
        part = torch.empty((nsplit, K), dtype=torch.float32, device=grad_w.device)
        grid_r = lambda META: (
            (K + META["BLOCK_K"] - 1) // META["BLOCK_K"],
            nsplit,
        )
        _red_r[grid_r](
            grad_w,
            saved_v,
            part,
            K,
            R,
            skw,
            skv,
            srw,
            srv,
            nsplit,
            rchunk,
            GWC=gw_c,
            VC=v_c,
        )
        _fin_r[grid_r](
            grad_w,
            saved_v,
            saved_g,
            saved_norms,
            part,
            grad_v,
            grad_g,
            K,
            R,
            skw,
            skv,
            srw,
            srv,
            nsplit,
            rchunk,
            GWC=gw_c,
            VC=v_c,
        )
        return grad_v, grad_g

    if R == 1 and P * K <= _CAP_TILE:
        blk_k = _next_pow2(K)
        blk_p = _next_pow2(P)
        while blk_p * blk_k > _CAP_TILE and blk_k > 1:
            blk_k //= 2
        nw = _nwarps(blk_p * blk_k)
        if flat:
            _fused_p_c[(1,)](
                grad_w,
                saved_v,
                saved_g,
                saved_norms,
                grad_v,
                grad_g,
                P,
                K,
                BLOCK_P=blk_p,
                BLOCK_K=blk_k,
                num_warps=nw,
            )
        else:
            _fused_p[(1,)](
                grad_w,
                saved_v,
                saved_g,
                saved_norms,
                grad_v,
                grad_g,
                P,
                K,
                spw,
                skw,
                spv,
                skv,
                BLOCK_P=blk_p,
                BLOCK_K=blk_k,
                GWC=gw_c,
                VC=v_c,
                num_warps=nw,
            )
        return grad_v, grad_g

    blk_p = 64
    blk_k = 32 if _next_pow2(K) >= 32 else _next_pow2(K)
    grid_k = (K + blk_k - 1) // blk_k
    np_ = (_TARGET_PROGRAMS + grid_k - 1) // grid_k
    if np_ < 1:
        np_ = 1
    if np_ > 128:
        np_ = 128
    pchunk = (P + np_ - 1) // np_
    nw = _nwarps(blk_p * blk_k)
    part = torch.empty((np_, K), dtype=torch.float32, device=grad_w.device)
    _red_p[(grid_k, np_)](
        grad_w,
        saved_v,
        part,
        P,
        K,
        R,
        spw,
        skw,
        srw,
        spv,
        skv,
        srv,
        pchunk,
        BLOCK_P=blk_p,
        BLOCK_K=blk_k,
        GWC=gw_c,
        VC=v_c,
        num_warps=nw,
    )
    _fin_p[((P + blk_p - 1) // blk_p, grid_k)](
        grad_w,
        saved_v,
        saved_g,
        saved_norms,
        part,
        grad_v,
        grad_g,
        P,
        K,
        R,
        np_,
        spw,
        skw,
        srw,
        spv,
        skv,
        srv,
        BLOCK_P=blk_p,
        BLOCK_K=blk_k,
        BLOCK_NP=_next_pow2(np_),
        GWC=gw_c,
        VC=v_c,
        num_warps=nw,
    )
    return grad_v, grad_g
