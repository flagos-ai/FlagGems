"""Triton implementation of aten::_weight_norm_interface_backward.

grad_v = gw * (g/n) - v * (g*P)/n^3      with P = sum over all non-`dim` elements of (gw*v)
grad_g = P / n

n and g are indexed by the slice index along `dim` only (canonical weight-norm shape).
All arithmetic in fp32; outputs stored in the input dtypes.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAX_GROUPS = 6


@triton.jit
def _r_offsets(
    r,
    n0,
    s0,
    n1,
    s1,
    n2,
    s2,
    n3,
    s3,
    n4,
    s4,
    n5,
    s5,
    RND: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Map reduction index r (0 <= r < NR) to an element offset in the R group.

    The R dims are enumerated least-significant-first (entry 0 is the fastest
    varying one) and dense neighbours are already merged by the host.
    """
    o = tl.zeros([BLOCK_R], dtype=tl.int32)
    if RND > 0:
        q = r // n0
        o += (r - q * n0) * s0
        r = q
    if RND > 1:
        q = r // n1
        o += (r - q * n1) * s1
        r = q
    if RND > 2:
        q = r // n2
        o += (r - q * n2) * s2
        r = q
    if RND > 3:
        q = r // n3
        o += (r - q * n3) * s3
        r = q
    if RND > 4:
        q = r // n4
        o += (r - q * n4) * s4
        r = q
    if RND > 5:
        o += r * s5
    return o


@triton.jit
def _row_sum(t, C_INNER: tl.constexpr):
    """Sum over the reduction axis of a tile whose inner axis is c when C_INNER."""
    if C_INNER:
        return tl.sum(t, axis=0)
    else:
        return tl.sum(t, axis=1)


@triton.jit
def _wn_bwd_kernel(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    go_ptr,
    gg_ptr,
    C,
    NR,
    sc_gw,
    sc_v,
    sc_go,
    sg,
    sn,
    sgg,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    w0,
    w1,
    w2,
    w3,
    w4,
    w5,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    RND: tl.constexpr,
    C_INNER: tl.constexpr,
    ONE_TILE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C

    gval = tl.load(g_ptr + c * sg, mask=cmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + c * sn, mask=cmask, other=1.0).to(tl.float32)
    inv = 1.0 / nval
    gn = gval * inv

    if C_INNER:
        oc_gw = (c * sc_gw)[None, :]
        oc_v = (c * sc_v)[None, :]
        oc_go = (c * sc_go)[None, :]
        cm = cmask[None, :]
    else:
        oc_gw = (c * sc_gw)[:, None]
        oc_v = (c * sc_v)[:, None]
        oc_go = (c * sc_go)[:, None]
        cm = cmask[:, None]

    if ONE_TILE:
        r = tl.arange(0, BLOCK_R).to(tl.int32)
        rmask = r < NR
        ogw = _r_offsets(
            r, n0, w0, n1, w1, n2, w2, n3, w3, n4, w4, n5, w5, RND, BLOCK_R
        )
        ov = _r_offsets(r, n0, v0, n1, v1, n2, v2, n3, v3, n4, v4, n5, v5, RND, BLOCK_R)
        og = _r_offsets(r, n0, o0, n1, o1, n2, o2, n3, o3, n4, o4, n5, o5, RND, BLOCK_R)
        if C_INNER:
            ogw = ogw[:, None]
            ov = ov[:, None]
            og = og[:, None]
            rm = rmask[:, None]
            gnb = gn[None, :]
        else:
            ogw = ogw[None, :]
            ov = ov[None, :]
            og = og[None, :]
            rm = rmask[None, :]
            gnb = gn[:, None]
        m = cm & rm
        a = tl.load(gw_ptr + oc_gw + ogw, mask=m, other=0.0).to(tl.float32)
        b = tl.load(v_ptr + oc_v + ov, mask=m, other=0.0).to(tl.float32)
        P = _row_sum(a * b, C_INNER)
        tl.store(gg_ptr + c * sgg, P * inv, mask=cmask)
        coef = gval * P * inv * inv * inv
        if C_INNER:
            cb = coef[None, :]
        else:
            cb = coef[:, None]
        tl.store(go_ptr + oc_go + og, a * gnb - b * cb, mask=m)
    else:
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for r0 in range(0, NR, BLOCK_R):
            r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int32)
            rmask = r < NR
            ogw = _r_offsets(
                r, n0, w0, n1, w1, n2, w2, n3, w3, n4, w4, n5, w5, RND, BLOCK_R
            )
            ov = _r_offsets(
                r, n0, v0, n1, v1, n2, v2, n3, v3, n4, v4, n5, v5, RND, BLOCK_R
            )
            if C_INNER:
                ogw = ogw[:, None]
                ov = ov[:, None]
                rm = rmask[:, None]
            else:
                ogw = ogw[None, :]
                ov = ov[None, :]
                rm = rmask[None, :]
            m = cm & rm
            a = tl.load(gw_ptr + oc_gw + ogw, mask=m, other=0.0).to(tl.float32)
            b = tl.load(v_ptr + oc_v + ov, mask=m, other=0.0).to(tl.float32)
            acc += _row_sum(a * b, C_INNER)

        tl.store(gg_ptr + c * sgg, acc * inv, mask=cmask)
        coef = gval * acc * inv * inv * inv
        if C_INNER:
            gnb = gn[None, :]
            cb = coef[None, :]
        else:
            gnb = gn[:, None]
            cb = coef[:, None]

        for r0 in range(0, NR, BLOCK_R):
            r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int32)
            rmask = r < NR
            ogw = _r_offsets(
                r, n0, w0, n1, w1, n2, w2, n3, w3, n4, w4, n5, w5, RND, BLOCK_R
            )
            ov = _r_offsets(
                r, n0, v0, n1, v1, n2, v2, n3, v3, n4, v4, n5, v5, RND, BLOCK_R
            )
            og = _r_offsets(
                r, n0, o0, n1, o1, n2, o2, n3, o3, n4, o4, n5, o5, RND, BLOCK_R
            )
            if C_INNER:
                ogw = ogw[:, None]
                ov = ov[:, None]
                og = og[:, None]
                rm = rmask[:, None]
            else:
                ogw = ogw[None, :]
                ov = ov[None, :]
                og = og[None, :]
                rm = rmask[None, :]
            m = cm & rm
            a = tl.load(gw_ptr + oc_gw + ogw, mask=m, other=0.0).to(tl.float32)
            b = tl.load(v_ptr + oc_v + ov, mask=m, other=0.0).to(tl.float32)
            tl.store(go_ptr + oc_go + og, a * gnb - b * cb, mask=m)


def _pow2(n):
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _c_stride(t, d, C):
    """Element stride along the normalized dim for a per-slice tensor.

    `saved_g`, `saved_norms` and the returned grad_g may be 1-D (indexed linearly
    by the slice index) or have the canonical weight-norm shape with size C along
    `dim` and 1 elsewhere.
    """
    if t.dim() == 0:
        return 0
    if t.dim() > d and int(t.shape[d]) == C:
        return int(t.stride(d))
    if t.dim() == 1:
        return int(t.stride(0))
    sd = int(t.stride(t.dim() - 1))
    return sd if int(t.shape[t.dim() - 1]) == C else 1


def _descriptors(v, gw, go, shape, d):
    """Merged (size, [gw_stride, v_stride, go_stride]) groups of the reduced dims.

    Ordered least-significant-first (fastest varying / smallest stride first).
    """
    rank = v.dim()
    vs = v.stride()
    ws = gw.stride()
    os_ = go.stride()
    dims = [i for i in range(rank) if i != d and shape[i] != 1]
    dims.sort(key=lambda i: vs[i])
    sizes = []
    strides = []
    for i in dims:
        sz = int(shape[i])
        st = (int(ws[i]), int(vs[i]), int(os_[i]))
        if sizes:
            cur_size = sizes[-1]
            cur_st = strides[-1]
            if (
                st[0] == cur_st[0] * cur_size
                and st[1] == cur_st[1] * cur_size
                and st[2] == cur_st[2] * cur_size
            ):
                sizes[-1] = cur_size * sz
                continue
        sizes.append(sz)
        strides.append(st)
    return sizes, strides


@triton.jit
def _wn_partials(
    gw_ptr,
    v_ptr,
    scr_ptr,
    C,
    NR,
    sc_gw,
    sc_v,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    w0,
    w1,
    w2,
    w3,
    w4,
    w5,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    RND: tl.constexpr,
    C_INNER: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Per (c block, r chunk) partial sums of grad_w*saved_v -> scr[chunk, c]."""
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C
    r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int32)
    rmask = r < NR
    ogw = _r_offsets(r, n0, w0, n1, w1, n2, w2, n3, w3, n4, w4, n5, w5, RND, BLOCK_R)
    ov = _r_offsets(r, n0, v0, n1, v1, n2, v2, n3, v3, n4, v4, n5, v5, RND, BLOCK_R)
    if C_INNER:
        oc_gw = (c * sc_gw)[None, :]
        oc_v = (c * sc_v)[None, :]
        ogw2 = ogw[:, None]
        ov2 = ov[:, None]
        m = cmask[None, :] & rmask[:, None]
    else:
        oc_gw = (c * sc_gw)[:, None]
        oc_v = (c * sc_v)[:, None]
        ogw2 = ogw[None, :]
        ov2 = ov[None, :]
        m = cmask[:, None] & rmask[None, :]
    a = tl.load(gw_ptr + oc_gw + ogw2, mask=m, other=0.0).to(tl.float32)
    b = tl.load(v_ptr + oc_v + ov2, mask=m, other=0.0).to(tl.float32)
    acc = _row_sum(a * b, C_INNER)
    tl.store(scr_ptr + pid_r * C + c, acc, mask=cmask)


@triton.jit
def _wn_apply(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    scr_ptr,
    go_ptr,
    gg_ptr,
    C,
    NR,
    S1,
    sc_gw,
    sc_v,
    sc_go,
    sg,
    sn,
    sgg,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    w0,
    w1,
    w2,
    w3,
    w4,
    w5,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    RND: tl.constexpr,
    C_INNER: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fold the S1 partials into P per slice, write grad_g, and write grad_v."""
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C

    P = tl.zeros([BLOCK_C], dtype=tl.float32)
    for jj in range(0, S1):
        P += tl.load(scr_ptr + jj * C + c, mask=cmask, other=0.0)

    nval = tl.load(n_ptr + c * sn, mask=cmask, other=1.0).to(tl.float32)
    inv = 1.0 / nval
    if pid_r == 0:
        tl.store(gg_ptr + c * sgg, P * inv, mask=cmask)
    gval = tl.load(g_ptr + c * sg, mask=cmask, other=0.0).to(tl.float32)
    gn = gval * inv
    coef = gval * P * inv * inv * inv

    r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int32)
    rmask = r < NR
    ogw = _r_offsets(r, n0, w0, n1, w1, n2, w2, n3, w3, n4, w4, n5, w5, RND, BLOCK_R)
    ov = _r_offsets(r, n0, v0, n1, v1, n2, v2, n3, v3, n4, v4, n5, v5, RND, BLOCK_R)
    og = _r_offsets(r, n0, o0, n1, o1, n2, o2, n3, o3, n4, o4, n5, o5, RND, BLOCK_R)
    if C_INNER:
        oc_gw = (c * sc_gw)[None, :]
        oc_v = (c * sc_v)[None, :]
        oc_go = (c * sc_go)[None, :]
        ogw2 = ogw[:, None]
        ov2 = ov[:, None]
        og2 = og[:, None]
        m = cmask[None, :] & rmask[:, None]
        gnb = gn[None, :]
        cb = coef[None, :]
    else:
        oc_gw = (c * sc_gw)[:, None]
        oc_v = (c * sc_v)[:, None]
        oc_go = (c * sc_go)[:, None]
        ogw2 = ogw[None, :]
        ov2 = ov[None, :]
        og2 = og[None, :]
        m = cmask[:, None] & rmask[None, :]
        gnb = gn[:, None]
        cb = coef[:, None]
    a = tl.load(gw_ptr + oc_gw + ogw2, mask=m, other=0.0).to(tl.float32)
    b = tl.load(v_ptr + oc_v + ov2, mask=m, other=0.0).to(tl.float32)
    tl.store(go_ptr + oc_go + og2, a * gnb - b * cb, mask=m)


@triton.jit
def _wn_reduce(
    scr_ptr,
    n_ptr,
    p_ptr,
    gg_ptr,
    C,
    S1,
    sn,
    sgg,
    BLOCK_C: tl.constexpr,
):
    """Fold the S1 partials into P and write grad_g = P/n (tiny grid over C)."""
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for jj in range(0, S1):
        acc += tl.load(scr_ptr + jj * C + c, mask=cmask, other=0.0)
    tl.store(p_ptr + c, acc, mask=cmask)
    nval = tl.load(n_ptr + c * sn, mask=cmask, other=1.0).to(tl.float32)
    tl.store(gg_ptr + c * sgg, acc / nval, mask=cmask)


@triton.jit
def _wn_bwd_flat(
    gw_ptr,
    v_ptr,
    g_ptr,
    n_ptr,
    go_ptr,
    gg_ptr,
    C,
    NR,
    sc,
    sr,
    sg,
    sn,
    sgg,
    C_INNER: tl.constexpr,
    ONE_TILE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused kernel for the common case: grad_w/saved_v/grad_v share one dense
    layout, so the reduction dims collapse to a single (size NR, stride sr) run
    and the slice axis to (size C, stride sc)."""
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < C
    gval = tl.load(g_ptr + c * sg, mask=cmask, other=0.0).to(tl.float32)
    nval = tl.load(n_ptr + c * sn, mask=cmask, other=1.0).to(tl.float32)
    inv = 1.0 / nval
    gn = gval * inv
    if C_INNER:
        occ = (c * sc)[None, :]
        cm = cmask[None, :]
    else:
        occ = (c * sc)[:, None]
        cm = cmask[:, None]

    if ONE_TILE:
        r = tl.arange(0, BLOCK_R).to(tl.int32)
        rmask = r < NR
        if C_INNER:
            ro = (r * sr)[:, None]
            rm = rmask[:, None]
            gnb = gn[None, :]
        else:
            ro = (r * sr)[None, :]
            rm = rmask[None, :]
            gnb = gn[:, None]
        m = cm & rm
        a = tl.load(gw_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
        b = tl.load(v_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
        P = _row_sum(a * b, C_INNER)
        tl.store(gg_ptr + c * sgg, P * inv, mask=cmask)
        coef = gval * P * inv * inv * inv
        if C_INNER:
            cb = coef[None, :]
        else:
            cb = coef[:, None]
        tl.store(go_ptr + occ + ro, a * gnb - b * cb, mask=m)
    else:
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for r0 in range(0, NR, BLOCK_R):
            r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int32)
            rmask = r < NR
            if C_INNER:
                ro = (r * sr)[:, None]
                rm = rmask[:, None]
            else:
                ro = (r * sr)[None, :]
                rm = rmask[None, :]
            m = cm & rm
            a = tl.load(gw_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
            b = tl.load(v_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
            acc += _row_sum(a * b, C_INNER)
        tl.store(gg_ptr + c * sgg, acc * inv, mask=cmask)
        coef = gval * acc * inv * inv * inv
        if C_INNER:
            gnb = gn[None, :]
            cb = coef[None, :]
        else:
            gnb = gn[:, None]
            cb = coef[:, None]
        for r0 in range(0, NR, BLOCK_R):
            r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int32)
            rmask = r < NR
            if C_INNER:
                ro = (r * sr)[:, None]
                rm = rmask[:, None]
            else:
                ro = (r * sr)[None, :]
                rm = rmask[None, :]
            m = cm & rm
            a = tl.load(gw_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
            b = tl.load(v_ptr + occ + ro, mask=m, other=0.0).to(tl.float32)
            tl.store(go_ptr + occ + ro, a * gnb - b * cb, mask=m)


def weight_norm_interface_backward(grad_w, saved_v, saved_g, saved_norms, dim):
    logger.debug("GEMS_MTHREADS WEIGHT_NORM_INTERFACE_BACKWARD")
    v = saved_v
    gw = grad_w
    g = saved_g
    n = saved_norms

    rank = v.dim()
    if rank == 0:
        d = 0
        C = 1
        NR = 1
        shape = (1,)
    else:
        d = int(dim) % rank
        shape = v.shape
        C = int(shape[d])
        NR = int(v.numel()) // C if C else 0

    grad_v = torch.empty_like(v)
    grad_g = torch.empty_like(g)
    if v.numel() == 0 or C == 0 or NR == 0:
        return grad_v, grad_g

    mesh = v.shape
    dense = (
        gw.shape == mesh
        and grad_v.shape == mesh
        and v.is_contiguous()
        and gw.is_contiguous()
        and grad_v.is_contiguous()
    )
    if dense:
        # grad_w / saved_v / grad_v share one dense layout: the reduction dims
        # collapse to a single (NR, sr) run and the slice axis to (C, sc)
        if d == rank - 1:
            sc, sr = 1, C
            c_inner = True
        else:
            sc, sr = NR, 1
            c_inner = False
        sizes, strides = [NR], [(sr, sr, sr)]
        sc_gw = sc_v = sc_go = sc
    else:
        sizes, strides = _descriptors(v, gw, grad_v, shape, d)
        sc_gw = int(gw.stride(d))
        sc_v = int(v.stride(d))
        sc_go = int(grad_v.stride(d))
        c_inner = sc_v <= (strides[0][1] if strides else sc_v)

    if len(sizes) > _MAX_GROUPS:
        raise RuntimeError("weight_norm_backward: unsupported reduction layout")

    c_p2 = _pow2(C)
    nr_p2 = _pow2(NR)
    budget_elems = 4096
    one_tile = False
    blk_r = min(1024, max(32, nr_p2))
    blk_c = 1
    if nr_p2 <= budget_elems:
        # register-resident single pass: read grad_w/saved_v once, write grad_v
        rt = max(32, nr_p2)
        c_min = 16 if c_inner else 1
        ct = max(c_min, budget_elems // rt)
        grid_cap = max(1, c_p2 // 60)
        ct = min(ct, grid_cap, c_p2)
        ct = _pow2(max(1, ct))
        if rt * ct <= budget_elems:
            blk_r = rt
            blk_c = ct
            one_tile = True
    if not one_tile:
        blk_r = min(1024, max(32, nr_p2))
        want = -(-C // 120)
        blk_c = min(_pow2(max(1, min(want, max(1, budget_elems // blk_r)))), c_p2)
    num_warps = 8 if blk_r * blk_c >= 1024 else 4

    n_vals = [1] * _MAX_GROUPS
    w_vals = [0] * _MAX_GROUPS
    v_vals = [0] * _MAX_GROUPS
    o_vals = [0] * _MAX_GROUPS
    for k, (sz, st) in enumerate(zip(sizes, strides)):
        n_vals[k] = sz
        w_vals[k] = st[0]
        v_vals[k] = st[1]
        o_vals[k] = st[2]

    sg_c = _c_stride(g, d, C)
    sn_c = _c_stride(n, d, C)
    sgg_c = _c_stride(grad_g, d, C)
    rnd = len(sizes)

    if (not one_tile) and triton.cdiv(C, blk_c) < 2 * 60 and C * NR >= 65536:
        # split-R pipeline: the fused form would expose too few programs
        pc = min(16 if c_inner else 1, c_p2)
        chunk = max(64, budget_elems // pc)
        s1 = triton.cdiv(NR, chunk)
        scr = torch.empty(s1 * C, dtype=torch.float32, device=v.device)
        _wn_partials[(-(-C // pc), s1)](
            gw,
            v,
            scr,
            C,
            NR,
            sc_gw,
            sc_v,
            n_vals[0],
            n_vals[1],
            n_vals[2],
            n_vals[3],
            n_vals[4],
            n_vals[5],
            w_vals[0],
            w_vals[1],
            w_vals[2],
            w_vals[3],
            w_vals[4],
            w_vals[5],
            v_vals[0],
            v_vals[1],
            v_vals[2],
            v_vals[3],
            v_vals[4],
            v_vals[5],
            RND=rnd,
            C_INNER=c_inner,
            BLOCK_C=pc,
            BLOCK_R=chunk,
            num_warps=8 if pc * chunk >= 1024 else 4,
        )
        if s1 <= 32:
            _wn_apply[(-(-C // pc), s1)](
                gw,
                v,
                g,
                n,
                scr,
                grad_v,
                grad_g,
                C,
                NR,
                s1,
                sc_gw,
                sc_v,
                sc_go,
                sg_c,
                sn_c,
                sgg_c,
                n_vals[0],
                n_vals[1],
                n_vals[2],
                n_vals[3],
                n_vals[4],
                n_vals[5],
                w_vals[0],
                w_vals[1],
                w_vals[2],
                w_vals[3],
                w_vals[4],
                w_vals[5],
                v_vals[0],
                v_vals[1],
                v_vals[2],
                v_vals[3],
                v_vals[4],
                v_vals[5],
                o_vals[0],
                o_vals[1],
                o_vals[2],
                o_vals[3],
                o_vals[4],
                o_vals[5],
                RND=rnd,
                C_INNER=c_inner,
                BLOCK_C=pc,
                BLOCK_R=chunk,
                num_warps=8 if pc * chunk >= 1024 else 4,
            )
            return grad_v, grad_g

        # long partial chain: fold it in a dedicated kernel so the streaming
        # kernel has no serial prologue and can use multi-row tiles
        pc2 = min(16 if c_inner else 4, c_p2)
        chunk2 = max(64, budget_elems // pc2)
        pbuf = torch.empty(C, dtype=torch.float32, device=v.device)
        pr = min(64, c_p2)
        _wn_reduce[(-(-C // pr),)](
            scr,
            n,
            pbuf,
            grad_g,
            C,
            s1,
            sn_c,
            sgg_c,
            BLOCK_C=pr,
            num_warps=4,
        )
        _wn_apply[(-(-C // pc2), -(-NR // chunk2))](
            gw,
            v,
            g,
            n,
            pbuf,
            grad_v,
            grad_g,
            C,
            NR,
            1,
            sc_gw,
            sc_v,
            sc_go,
            sg_c,
            sn_c,
            sgg_c,
            n_vals[0],
            n_vals[1],
            n_vals[2],
            n_vals[3],
            n_vals[4],
            n_vals[5],
            w_vals[0],
            w_vals[1],
            w_vals[2],
            w_vals[3],
            w_vals[4],
            w_vals[5],
            v_vals[0],
            v_vals[1],
            v_vals[2],
            v_vals[3],
            v_vals[4],
            v_vals[5],
            o_vals[0],
            o_vals[1],
            o_vals[2],
            o_vals[3],
            o_vals[4],
            o_vals[5],
            RND=rnd,
            C_INNER=c_inner,
            BLOCK_C=pc2,
            BLOCK_R=chunk2,
            num_warps=8 if pc2 * chunk2 >= 1024 else 4,
        )
        return grad_v, grad_g

    if dense:
        _wn_bwd_flat[(triton.cdiv(C, blk_c),)](
            gw,
            v,
            g,
            n,
            grad_v,
            grad_g,
            C,
            NR,
            sc,
            sr,
            sg_c,
            sn_c,
            sgg_c,
            C_INNER=c_inner,
            ONE_TILE=one_tile,
            BLOCK_C=blk_c,
            BLOCK_R=blk_r,
            num_warps=num_warps,
        )
        return grad_v, grad_g

    grid = (triton.cdiv(C, blk_c),)
    _wn_bwd_kernel[grid](
        gw,
        v,
        g,
        n,
        grad_v,
        grad_g,
        C,
        NR,
        sc_gw,
        sc_v,
        sc_go,
        sg_c,
        sn_c,
        sgg_c,
        n_vals[0],
        n_vals[1],
        n_vals[2],
        n_vals[3],
        n_vals[4],
        n_vals[5],
        w_vals[0],
        w_vals[1],
        w_vals[2],
        w_vals[3],
        w_vals[4],
        w_vals[5],
        v_vals[0],
        v_vals[1],
        v_vals[2],
        v_vals[3],
        v_vals[4],
        v_vals[5],
        o_vals[0],
        o_vals[1],
        o_vals[2],
        o_vals[3],
        o_vals[4],
        o_vals[5],
        RND=rnd,
        C_INNER=c_inner,
        ONE_TILE=one_tile,
        BLOCK_C=blk_c,
        BLOCK_R=blk_r,
        num_warps=num_warps,
    )
    return grad_v, grad_g
