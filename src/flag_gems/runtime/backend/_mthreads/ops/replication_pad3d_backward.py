"""Replication (edge) padding 3D backward, implemented with a fused Triton gather.

grad_input[n, c, i, j, k] = sum_{od in Sd(i)} sum_{oh in Sh(j)} sum_{ow in Sw(k)}
                             grad_output[n, c, od, oh, ow]

with, per dimension, Sx(x) = {o in [0, Ox-1] : clamp(o - pad_lo, 0, X-1) == x}
and its closed form
    lo(x) = 0            if x == 0
          = max(0, x+pl) otherwise
    hi(x) = Ox-1         if x == X-1
          = min(Ox-1, x+pl) otherwise
(empty when lo > hi, i.e. for negative/cropping padding).  For a size-1
dimension both branches apply, which the pair above already unions.

The three index sets are Cartesian and partition the padded output volume, so
every grad_output element is read exactly once and every grad_input element is
written exactly once: DRAM traffic is the theoretical minimum.

Measured lessons that shaped this version (see the round history):
  * these shapes are far too small to saturate DRAM, so the limiting resource is
    memory-level parallelism, not DRAM traffic and not per-element ALU work --
    shrinking the program count (one program doing BRH rows sequentially) lost
    15-44%, and shortening the per-program hot path with a uniform branch lost
    7-12%;
  * therefore one program now covers BRH *rows in its lane dimension*, so a
    single load instruction fetches BRH rows at once: the program count drops by
    BRH while the total warp count and the one-element-per-thread layout are
    preserved;
  * the depth interval stays a program-uniform exact-trip-count loop, the height
    interval becomes per-lane and is searched over HMAX = max(1, pad_t+1,
    pad_b+1) iterations with a lane mask (extra iterations issue no traffic);
  * the W search stays specialised: the identity load carries only the lane
    mask, and the max(0, pad_l) / max(0, pad_r) genuine padding columns are
    constexpr-unrolled extra loads masked to the single boundary lane.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _replication_pad3d_bwd_rows_kernel(
    GO,  # *grad_output
    GI,  # *grad_input (contiguous)
    D,
    H,
    W,  # unpadded spatial sizes (== grad_input sizes)
    DO,
    HO,
    WO,  # padded spatial sizes (== grad_output sizes)
    HR,  # ceil(H / BRH) : row-groups per depth slice
    s_nc,  # grad_output stride of the flattened N*C axis
    s_d,
    s_h,
    s_w,  # grad_output strides of the D/H/W axes
    s_row,  # H*W (grad_input row-block stride)
    pl,
    pt,
    pf,  # left / top / front padding
    pr,
    pb,
    pd,  # right / bottom / back padding
    NWB,  # number of W-blocks per row
    BW: tl.constexpr,
    BRH: tl.constexpr,  # rows per program (in the lane dimension)
    HMAX: tl.constexpr,  # max(|Sh(ih)|) over all ih
    PLX: tl.constexpr,  # max(0, pl): genuine left padding columns
    PRX: tl.constexpr,  # max(0, pr): genuine right padding columns
    SAFE_W: tl.constexpr,  # (pl >= 0 and pr >= 0): identity load in range
):
    pid = tl.program_id(0)
    row = pid // NWB
    pid_w = pid - row * NWB
    ihb = row % HR
    t = row // HR
    id_ = t % D
    nc = t // D

    lane = tl.arange(0, BRH * BW)
    r = lane // BW
    w = lane - r * BW
    ihv = ihb * BRH + r
    iw = pid_w * BW + w
    lm = (iw < W) & (ihv < H)
    ow0 = iw + pl

    # per-lane height interval, program-uniform depth interval
    h_lo = tl.where(ihv == 0, 0, tl.maximum(0, ihv + pt))
    h_hi = tl.where(ihv == H - 1, HO - 1, tl.minimum(HO - 1, ihv + pt))
    d_lo = tl.where(id_ == 0, 0, tl.maximum(0, id_ + pf))
    d_hi = tl.where(id_ == D - 1, DO - 1, tl.minimum(DO - 1, id_ + pf))

    if SAFE_W:
        mk = lm
    else:
        mk = lm & (ow0 >= 0) & (ow0 <= WO - 1)
    ml = lm & (iw == 0)
    mr = lm & (iw == W - 1)

    gbase = GO + nc * s_nc
    acc = tl.zeros((BRH * BW,), dtype=tl.float32)
    for od in range(d_lo, d_hi + 1):
        bd = gbase + od * s_d
        for k in tl.static_range(HMAX):
            oh = h_lo + k
            hm = oh <= h_hi
            rp = bd + oh * s_h
            acc += tl.load(rp + ow0 * s_w, mask=mk & hm, other=0.0).to(tl.float32)
            for j in tl.static_range(1, PLX + 1):
                acc += tl.load(rp + (ow0 - j) * s_w, mask=ml & hm, other=0.0).to(
                    tl.float32
                )
            for j in tl.static_range(1, PRX + 1):
                acc += tl.load(rp + (ow0 + j) * s_w, mask=mr & hm, other=0.0).to(
                    tl.float32
                )

    gp = GI + (nc * D + id_) * s_row + ihv * W + iw
    tl.store(gp, acc.to(GI.dtype.element_ty), mask=lm)


@triton.jit
def _replication_pad3d_bwd_kernel(
    GO,  # *grad_output
    GI,  # *grad_input (contiguous)
    D,
    H,
    W,  # unpadded spatial sizes (== grad_input sizes)
    DO,
    HO,
    WO,  # padded spatial sizes (== grad_output sizes)
    s_nc,  # grad_output stride of the flattened N*C axis
    s_d,
    s_h,
    s_w,  # grad_output strides of the D/H/W axes
    s_row,  # H*W (grad_input row-block stride)
    pl,
    pt,
    pf,  # left / top / front padding
    pr,
    pb,
    pd,  # right / bottom / back padding
    NWB,  # number of W-blocks per row
    BW: tl.constexpr,
    PLX: tl.constexpr,
    PRX: tl.constexpr,
    SAFE_W: tl.constexpr,
):
    """Fallback for pads too large for the bounded HMAX sweep: one row per
    program with exact program-uniform D and H loop bounds."""
    pid = tl.program_id(0)
    row = pid // NWB
    pid_w = pid - row * NWB

    ih = row % H
    t = row // H
    id_ = t % D
    nc = t // D

    iw = pid_w * BW + tl.arange(0, BW)
    lm = iw < W
    ow0 = iw + pl

    d_lo = tl.where(id_ == 0, 0, tl.maximum(0, id_ + pf))
    d_hi = tl.where(id_ == D - 1, DO - 1, tl.minimum(DO - 1, id_ + pf))
    h_lo = tl.where(ih == 0, 0, tl.maximum(0, ih + pt))
    h_hi = tl.where(ih == H - 1, HO - 1, tl.minimum(HO - 1, ih + pt))

    if SAFE_W:
        mk = lm
    else:
        mk = lm & (ow0 >= 0) & (ow0 <= WO - 1)
    ml = lm & (iw == 0)
    mr = lm & (iw == W - 1)

    gbase = GO + nc * s_nc
    acc = tl.zeros((BW,), dtype=tl.float32)
    for od in range(d_lo, d_hi + 1):
        bd = gbase + od * s_d
        for oh in range(h_lo, h_hi + 1):
            rp = bd + oh * s_h
            acc += tl.load(rp + ow0 * s_w, mask=mk, other=0.0).to(tl.float32)
            for k in tl.static_range(1, PLX + 1):
                acc += tl.load(rp + (ow0 - k) * s_w, mask=ml, other=0.0).to(tl.float32)
            for k in tl.static_range(1, PRX + 1):
                acc += tl.load(rp + (ow0 + k) * s_w, mask=mr, other=0.0).to(tl.float32)

    gp = GI + (nc * D + id_) * s_row + ih * W
    tl.store(gp + iw, acc.to(GI.dtype.element_ty), mask=lm)


def _next_pow2(v):
    return 1 << (v - 1).bit_length() if v > 1 else 1


def replication_pad3d_backward(grad_output, self, padding):
    logger.debug("GEMS_MTHREADS REPLICATION_PAD3D_BACKWARD")
    pads = [int(p) for p in padding]
    if len(pads) != 6:
        raise RuntimeError(
            "replication_pad3d_backward: padding must be a sequence of 6 integers"
        )
    pl, pr, pt, pb, pf, pd = pads

    gshape = grad_output.shape
    sshape = self.shape
    if len(gshape) < 3 or len(sshape) < 3:
        raise RuntimeError("replication_pad3d_backward: expected at least 3D tensors")
    if tuple(gshape[:-3]) != tuple(sshape[:-3]):
        raise ValueError(
            "replication_pad3d_backward: grad_output and self must agree on "
            "leading dimensions, got {} and {}".format(
                tuple(gshape[:-3]), tuple(sshape[:-3])
            )
        )
    D, H, W = int(sshape[-3]), int(sshape[-2]), int(sshape[-1])
    DO, HO, WO = int(gshape[-3]), int(gshape[-2]), int(gshape[-1])
    if DO != D + pf + pd or HO != H + pt + pb or WO != W + pl + pr:
        raise RuntimeError(
            "replication_pad3d_backward: grad_output spatial size mismatch "
            "with self + padding"
        )

    out = torch.empty(sshape, dtype=self.dtype, device=grad_output.device)
    if out.numel() == 0:
        return out

    nrow = 1
    for s in gshape[:-3]:
        nrow *= int(s)
    if nrow == 0:
        return out

    BW = 16 if W <= 16 else min(1024, _next_pow2(W))
    nwb = (W + BW - 1) // BW

    s_nc, s_d, s_h, s_w = (int(v) for v in grad_output.stride()[-4:])
    plx = max(0, pl)
    prx = max(0, pr)
    safe_w = pl >= 0 and pr >= 0

    # rows per program: BRH rows live in the lane dimension, so the program
    # count falls by BRH while the warp count and one-element-per-thread layout
    # are unchanged.  Bounded so the lane block and the HMAX sweep stay small.
    hmax = max(1, max(0, pt) + 1, max(0, pb) + 1)
    brh = 1
    for cand in (16, 8, 4, 2):
        # keep enough programs to fill the machine, and keep the lane block and
        # the HMAX sweep small
        if BW <= 64 and hmax <= 8 and ((H + cand - 1) // cand) * nrow * D >= 120:
            brh = cand
            break
    hr = (H + brh - 1) // brh

    if brh > 1:
        nw = (brh * BW) // 32
        if nw < 1:
            nw = 1
        elif nw > 4:
            nw = 4
        _replication_pad3d_bwd_rows_kernel[(nwb * hr * nrow * D,)](
            grad_output,
            out,
            D,
            H,
            W,
            DO,
            HO,
            WO,
            hr,
            s_nc,
            s_d,
            s_h,
            s_w,
            H * W,
            pl,
            pt,
            pf,
            pr,
            pb,
            pd,
            nwb,
            BW=BW,
            BRH=brh,
            HMAX=hmax,
            PLX=plx,
            PRX=prx,
            SAFE_W=safe_w,
            num_warps=nw,
        )
        return out

    nw = BW // 32
    if nw < 1:
        nw = 1
    elif nw > 8:
        nw = 8
    _replication_pad3d_bwd_kernel[(nwb * nrow * D * H,)](
        grad_output,
        out,
        D,
        H,
        W,
        DO,
        HO,
        WO,
        s_nc,
        s_d,
        s_h,
        s_w,
        H * W,
        pl,
        pt,
        pf,
        pr,
        pb,
        pd,
        nwb,
        BW=BW,
        PLX=plx,
        PRX=prx,
        SAFE_W=safe_w,
        num_warps=nw,
    )
    return out
