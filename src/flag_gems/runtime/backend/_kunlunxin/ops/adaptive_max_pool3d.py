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

"""Adaptive max pooling 3D (values + optional indices) in Triton.

Toolchain constraints learned on this target (flagtree/xpu, KL3):
  * the XPU core-tiling pass rejects `tt.reduce` / tensor arithmetic inside
    *runtime-trip* scf.for regions, so every window loop here has a constexpr
    trip count and the per-tap update is purely elementwise (no tile reduce,
    no 2-D tile).
  * compound i1 masked loads are a slow path, so taps are loaded from clamped
    addresses and window membership is resolved value-wise with tl.where.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _amp3d_kernel(
    x_ptr,
    out_ptr,
    idx_ptr,
    n_elems,
    D,
    H,
    W,
    HW,
    sN,
    sC,
    sD,
    sH,
    sW,
    wd,
    wh,
    ww,
    C: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    WIN_D: tl.constexpr,
    WIN_H: tl.constexpr,
    WIN_W: tl.constexpr,
    BLOCK: tl.constexpr,
    HAVE_IDX: tl.constexpr,
    EXACT: tl.constexpr,
):
    # Trailing lanes are clamped onto the last output element: they recompute
    # the identical result for it, so the duplicate writes are benign and both
    # stores can stay unmasked (masked i1 stores are a slow path on this XPU).
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    so = tl.minimum(offs, n_elems - 1)

    ow = so % OW
    t = so // OW
    oh = t % OH
    t2 = t // OH
    od = t2 % OD
    nc = t2 // OD
    n = nc // C
    c = nc - n * C

    if EXACT:
        d_start = od * wd
        h_start = oh * wh
        w_start = ow * ww
    else:
        d_start = (od * D) // OD
        h_start = (oh * H) // OH
        w_start = (ow * W) // OW

    pbase = x_ptr + (n * sN + c * sC + d_start * sD + h_start * sH + w_start * sW)
    ibase = d_start * HW + h_start * W + w_start

    acc_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK,), tl.int32)

    if EXACT:
        for kd in tl.range(0, WIN_D, loop_unroll_factor=4):
            q = pbase + kd * sD
            for kh in tl.range(0, WIN_H, loop_unroll_factor=4):
                row = q + kh * sH
                if WIN_W <= 8:
                    for kw in tl.static_range(0, WIN_W):
                        v = tl.load(row + kw * sW).to(tl.float32)
                        new = (v > acc_val) | (v != v)
                        acc_val = tl.where(new, v, acc_val)
                        if HAVE_IDX:
                            acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)
                else:
                    for kw in range(0, WIN_W):
                        v = tl.load(row + kw * sW).to(tl.float32)
                        new = (v > acc_val) | (v != v)
                        acc_val = tl.where(new, v, acc_val)
                        if HAVE_IDX:
                            acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)
    else:
        d_end = tl.minimum(((od + 1) * D + OD - 1) // OD, D)
        h_end = tl.minimum(((oh + 1) * H + OH - 1) // OH, H)
        w_end = tl.minimum(((ow + 1) * W + OW - 1) // OW, W)
        for kd in tl.range(0, WIN_D, loop_unroll_factor=8):
            d_ok = (d_start + kd) < d_end
            doff = tl.where(d_ok, kd * sD, 0)
            for kh in tl.range(0, WIN_H, loop_unroll_factor=8):
                h_ok = (h_start + kh) < h_end
                hoff = tl.where(h_ok, kh * sH, 0)
                row = pbase + doff + hoff
                if WIN_W <= 8:
                    for kw in tl.static_range(0, WIN_W):
                        w_ok = (w_start + kw) < w_end
                        woff = tl.where(w_ok, kw * sW, 0)
                        v = tl.load(row + woff).to(tl.float32)
                        new = d_ok & h_ok & w_ok & ((v > acc_val) | (v != v))
                        acc_val = tl.where(new, v, acc_val)
                        if HAVE_IDX:
                            acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)
                else:
                    for kw in range(0, WIN_W):
                        w_ok = (w_start + kw) < w_end
                        woff = tl.where(w_ok, kw * sW, 0)
                        v = tl.load(row + woff).to(tl.float32)
                        new = d_ok & h_ok & w_ok & ((v > acc_val) | (v != v))
                        acc_val = tl.where(new, v, acc_val)
                        if HAVE_IDX:
                            acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)

    tl.store(out_ptr + so, acc_val.to(out_ptr.dtype.element_ty))
    if HAVE_IDX:
        tl.store(idx_ptr + so, (acc_idx + ibase).to(tl.int64))


@triton.jit
def _amp3d_unrolled_kernel(
    x_ptr,
    out_ptr,
    idx_ptr,
    n_elems,
    D,
    H,
    W,
    HW,
    sN,
    sC,
    sD,
    sH,
    sW,
    wd,
    wh,
    ww,
    C: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    WIN_D: tl.constexpr,
    WIN_H: tl.constexpr,
    WIN_W: tl.constexpr,
    BLOCK: tl.constexpr,
    HAVE_IDX: tl.constexpr,
    EXACT: tl.constexpr,
):
    """Same math and the same 64-lane tile as _amp3d_kernel, but the window scan
    is fully unrolled (tl.static_range) so a very short window carries no loop
    compare/branch overhead.  Used only when the window has few taps; the
    unrolled body is what makes wider tiles catastrophic on this backend, so the
    tile width stays at 64."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    so = tl.minimum(offs, n_elems - 1)

    ow = so % OW
    t = so // OW
    oh = t % OH
    t2 = t // OH
    od = t2 % OD
    nc = t2 // OD
    n = nc // C
    c = nc - n * C

    if EXACT:
        d_start = od * wd
        h_start = oh * wh
        w_start = ow * ww
    else:
        d_start = (od * D) // OD
        h_start = (oh * H) // OH
        w_start = (ow * W) // OW

    pbase = x_ptr + (n * sN + c * sC + d_start * sD + h_start * sH + w_start * sW)
    ibase = d_start * HW + h_start * W + w_start

    acc_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK,), tl.int32)

    if EXACT:
        for kd in tl.static_range(0, WIN_D):
            q = pbase + kd * sD
            for kh in tl.static_range(0, WIN_H):
                row = q + kh * sH
                for kw in tl.static_range(0, WIN_W):
                    v = tl.load(row + kw * sW).to(tl.float32)
                    new = (v > acc_val) | (v != v)
                    acc_val = tl.where(new, v, acc_val)
                    if HAVE_IDX:
                        acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)
    else:
        d_end = tl.minimum(((od + 1) * D + OD - 1) // OD, D)
        h_end = tl.minimum(((oh + 1) * H + OH - 1) // OH, H)
        w_end = tl.minimum(((ow + 1) * W + OW - 1) // OW, W)
        for kd in tl.static_range(0, WIN_D):
            d_ok = (d_start + kd) < d_end
            doff = tl.where(d_ok, kd * sD, 0)
            for kh in tl.static_range(0, WIN_H):
                h_ok = (h_start + kh) < h_end
                hoff = tl.where(h_ok, kh * sH, 0)
                row = pbase + doff + hoff
                for kw in tl.static_range(0, WIN_W):
                    w_ok = (w_start + kw) < w_end
                    woff = tl.where(w_ok, kw * sW, 0)
                    v = tl.load(row + woff).to(tl.float32)
                    new = d_ok & h_ok & w_ok & ((v > acc_val) | (v != v))
                    acc_val = tl.where(new, v, acc_val)
                    if HAVE_IDX:
                        acc_idx = tl.where(new, (kd * HW) + (kh * W) + kw, acc_idx)

    tl.store(out_ptr + so, acc_val.to(out_ptr.dtype.element_ty))
    if HAVE_IDX:
        tl.store(idx_ptr + so, (acc_idx + ibase).to(tl.int64))


@triton.jit
def _identity_kernel(
    x_ptr,
    out_ptr,
    idx_ptr,
    n_elems,
    DHW: tl.constexpr,
    BLOCK: tl.constexpr,
    HAVE_IDX: tl.constexpr,
):
    """(D,H,W) == (OD,OH,OW): the pooled values are a flat copy and the indices
    are the per-plane flat offset, so this is pure contiguous streaming with no
    window scan and no per-lane decomposition."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elems
    src = tl.where(mask, off, 0)
    v = tl.load(x_ptr + src)
    tl.store(out_ptr + off, v, mask=mask)
    if HAVE_IDX:
        tl.store(idx_ptr + off, (src % DHW).to(tl.int64), mask=mask)


@triton.jit
def _amp3d_split_pass(
    x_ptr,
    pval_ptr,
    pcode_ptr,
    n_elems,
    D,
    H,
    W,
    HW,
    sN,
    sC,
    sD,
    sH,
    sW,
    C: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    WIN_D: tl.constexpr,
    WIN_H: tl.constexpr,
    WIN_WC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partial window scan over one chunk of the W taps.

    Shapes with very few output elements (a global or near-global pool) launch
    only a handful of 64-lane blocks, so the device is mostly idle.  Splitting
    the tap range of the largest window dimension across `program_id(1)` raises
    the block count; each program writes its partial maximum and the flat index
    of the winning tap, and a tiny combine kernel merges the partials.
    """
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    so = tl.minimum(offs, n_elems - 1)

    ow = so % OW
    t = so // OW
    oh = t % OH
    t2 = t // OH
    od = t2 % OD
    nc = t2 // OD
    n = nc // C
    c = nc - n * C

    d_start = (od * D) // OD
    h_start = (oh * H) // OH
    w_start = (ow * W) // OW
    d_end = tl.minimum(((od + 1) * D + OD - 1) // OD, D)
    h_end = tl.minimum(((oh + 1) * H + OH - 1) // OH, H)
    w_end = tl.minimum(((ow + 1) * W + OW - 1) // OW, W)

    pbase = x_ptr + (n * sN + c * sC + d_start * sD + h_start * sH + w_start * sW)
    w_base = sp * WIN_WC

    acc_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    acc_code = tl.zeros((BLOCK,), tl.int32)

    for kd in tl.range(0, WIN_D, loop_unroll_factor=8):
        dpos = d_start + kd
        d_ok = dpos < d_end
        doff = tl.where(d_ok, kd * sD, 0)
        for kh in tl.range(0, WIN_H, loop_unroll_factor=8):
            hpos = h_start + kh
            h_ok = hpos < h_end
            hoff = tl.where(h_ok, kh * sH, 0)
            row = pbase + doff + hoff
            if WIN_WC <= 8:
                # the chunk is a handful of taps, so unroll it: cheap to compile
                # and it removes the inner loop overhead entirely
                for kw in tl.static_range(0, WIN_WC):
                    wi = w_base + kw
                    w_ok = (w_start + wi) < w_end
                    woff = tl.where(w_ok, wi * sW, 0)
                    v = tl.load(row + woff).to(tl.float32)
                    new = d_ok & h_ok & w_ok & ((v > acc_val) | (v != v))
                    acc_val = tl.where(new, v, acc_val)
                    acc_code = tl.where(new, ((kd * HW) + (kh * W)) + wi, acc_code)
            else:
                for kw in range(0, WIN_WC):
                    wi = w_base + kw
                    w_ok = (w_start + wi) < w_end
                    woff = tl.where(w_ok, wi * sW, 0)
                    v = tl.load(row + woff).to(tl.float32)
                    new = d_ok & h_ok & w_ok & ((v > acc_val) | (v != v))
                    acc_val = tl.where(new, v, acc_val)
                    acc_code = tl.where(new, ((kd * HW) + (kh * W)) + wi, acc_code)

    tl.store(pval_ptr + sp * n_elems + so, acc_val)
    tl.store(pcode_ptr + sp * n_elems + so, acc_code)


@triton.jit
def _amp3d_combine(
    pval_ptr,
    pcode_ptr,
    out_ptr,
    idx_ptr,
    n_elems,
    D,
    H,
    W,
    HW,
    C: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    HAVE_IDX: tl.constexpr,
):
    """Merge the SPLIT partial maxima of one output element."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    so = tl.minimum(offs, n_elems - 1)

    ow = so % OW
    t = so // OW
    oh = t % OH
    t2 = t // OH
    od = t2 % OD

    ibase = ((od * D) // OD) * HW + ((oh * H) // OH) * W + ((ow * W) // OW)

    acc_val = tl.full((BLOCK,), float("-inf"), tl.float32)
    acc_code = tl.zeros((BLOCK,), tl.int32)
    for s in range(0, SPLIT):
        v = tl.load(pval_ptr + s * n_elems + so)
        code = tl.load(pcode_ptr + s * n_elems + so)
        # Ties keep the lowest code, i.e. the earliest (d, h, w) tap in the
        # reference scan order; chunk order alone would be wrong because
        # earlier chunks cover later w positions of the same (d, h) plane.
        new = (v > acc_val) | (v != v) | ((v == acc_val) & (code < acc_code))
        acc_val = tl.where(new, v, acc_val)
        acc_code = tl.where(new, code, acc_code)

    tl.store(out_ptr + so, acc_val.to(out_ptr.dtype.element_ty))
    if HAVE_IDX:
        tl.store(idx_ptr + so, (acc_code + ibase).to(tl.int64))


def _max_window(src, dst):
    """Exact upper bound on the adaptive window length for one dim."""
    q, r = divmod(src, dst)
    if r == 0:
        return q
    return q + 1 if dst % r == 0 else q + 2


def _norm_output_size(output_size, spatial):
    if output_size is None:
        return tuple(int(s) for s in spatial)
    if isinstance(output_size, int):
        vals = [output_size] * 3
    else:
        vals = list(output_size)
        if len(vals) != 3:
            raise ValueError("adaptive_max_pool3d expects 3 output sizes")
    return tuple(s if v is None else int(v) for v, s in zip(vals, spatial))


def adaptive_max_pool3d(input, output_size=None, return_indices=False):
    logger.debug("GEMS_KUNLUNXIN ADAPTIVE_MAX_POOL3D")
    x = input
    ndim = x.dim()
    if ndim == 5:
        lead = x.shape[:2]
        spatial = x.shape[2:]
        st = x.stride()
        sN, sC, sD, sH, sW = st[0], st[1], st[2], st[3], st[4]
    elif ndim == 4:
        lead = x.shape[:1]
        spatial = x.shape[1:]
        st = x.stride()
        sN, sC, sD, sH, sW = 0, st[0], st[1], st[2], st[3]
    elif ndim == 3:
        lead = ()
        spatial = x.shape
        st = x.stride()
        sN, sC, sD, sH, sW = 0, 0, st[0], st[1], st[2]
    else:
        raise ValueError("adaptive_max_pool3d expects 4D or 5D input")

    D, H, W = int(spatial[0]), int(spatial[1]), int(spatial[2])
    OD, OH, OW = _norm_output_size(output_size, (D, H, W))

    out_shape = tuple(lead) + (OD, OH, OW)
    values = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    indices = torch.empty(out_shape, dtype=torch.int64, device=x.device)

    C = 1
    for s in lead:
        C *= int(s)
    n_elems = C * OD * OH * OW
    if n_elems == 0:
        return (values, indices) if return_indices else values

    win_d = _max_window(D, OD)
    win_h = _max_window(H, OH)
    win_w = _max_window(W, OW)
    exact = (D % OD == 0) and (H % OH == 0) and (W % OW == 0)

    # This backend's TritonXPUUnrollControl pass aborts for BLOCK >= 128 as soon
    # as the window scan has more than one iteration, so 64 lanes is the maximum
    # safe tile; the tap chain then stays inside the VRF budget for every shape.
    block, num_warps = 64, 1
    grid = (triton.cdiv(n_elems, block),)

    if D == OD and H == OH and W == OW and x.is_contiguous():
        # identity pooling: one contiguous stream, no window arithmetic at all
        cblock = 1024
        _identity_kernel[(triton.cdiv(n_elems, cblock),)](
            x,
            values,
            indices,
            n_elems,
            DHW=D * H * W,
            BLOCK=cblock,
            HAVE_IDX=bool(return_indices),
            num_warps=4,
        )
        if return_indices:
            return values, indices
        return values

    taps = win_d * win_h * win_w
    if win_w >= 2 and n_elems <= 65536 and taps >= 256:
        # Few output elements but a huge window (global / near-global pooling):
        # the single-kernel scan would launch only a handful of 64-lane blocks,
        # so split the W taps across program_id(1) and merge the partials.
        split = 16 if win_w >= 16 else win_w
        wc = -(-win_w // split)
        pval = torch.empty(split * n_elems, dtype=torch.float32, device=x.device)
        pcode = torch.empty(split * n_elems, dtype=torch.int32, device=x.device)
        _amp3d_split_pass[(triton.cdiv(n_elems, block), split)](
            x,
            pval,
            pcode,
            n_elems,
            D,
            H,
            W,
            H * W,
            sN,
            sC,
            sD,
            sH,
            sW,
            C=C,
            OD=OD,
            OH=OH,
            OW=OW,
            WIN_D=win_d,
            WIN_H=win_h,
            WIN_WC=wc,
            BLOCK=block,
            num_warps=num_warps,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )
        _amp3d_combine[(triton.cdiv(n_elems, block),)](
            pval,
            pcode,
            values,
            indices,
            n_elems,
            D,
            H,
            W,
            H * W,
            C=C,
            OD=OD,
            OH=OH,
            OW=OW,
            SPLIT=split,
            BLOCK=block,
            HAVE_IDX=bool(return_indices),
            num_warps=num_warps,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )
        if return_indices:
            return values, indices
        return values

    if taps <= 8 or (win_h == 1 and win_w == 1 and win_d <= 24):
        # short window, or a pure one-dimensional d-scan: unrolling removes the
        # scan's loop overhead.  The d-scan clause is kept narrow (H and W
        # windows of one, at most 24 taps) so only a few shapes ever compile an
        # unrolled body of that size.
        # tiny window: unrolling removes the loop overhead from a 4-8 tap scan
        _amp3d_unrolled_kernel[grid](
            x,
            values,
            indices,
            n_elems,
            D,
            H,
            W,
            H * W,
            sN,
            sC,
            sD,
            sH,
            sW,
            D // OD,
            H // OH,
            W // OW,
            C=C,
            OD=OD,
            OH=OH,
            OW=OW,
            WIN_D=win_d,
            WIN_H=win_h,
            WIN_W=win_w,
            BLOCK=block,
            HAVE_IDX=bool(return_indices),
            EXACT=exact,
            num_warps=num_warps,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )
        if return_indices:
            return values, indices
        return values

    _amp3d_kernel[grid](
        x,
        values,
        indices,
        n_elems,
        D,
        H,
        W,
        H * W,
        sN,
        sC,
        sD,
        sH,
        sW,
        D // OD,
        H // OH,
        W // OW,
        C=C,
        OD=OD,
        OH=OH,
        OW=OW,
        WIN_D=win_d,
        WIN_H=win_h,
        WIN_W=win_w,
        BLOCK=block,
        HAVE_IDX=bool(return_indices),
        EXACT=exact,
        num_warps=num_warps,
        buffer_size_limit=2048,
        isCloseVectorization=True,
    )
    if return_indices:
        return values, indices
    return values
