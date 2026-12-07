import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 256
_NUM_WARPS = 4
_LANE_BUDGET = 1024


@triton.jit
def _adaptive_max_pool2d_backward_kernel(
    go_ptr,
    idx_ptr,
    out_ptr,
    HW: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
    OW: tl.constexpr,
    OH: tl.constexpr,
    LOOP_H: tl.constexpr,
    LOOP_W: tl.constexpr,
    NBLK: tl.constexpr,
    S_GO_P: tl.constexpr,
    S_GO_H: tl.constexpr,
    S_GO_W: tl.constexpr,
    S_IDX_P: tl.constexpr,
    S_IDX_H: tl.constexpr,
    S_IDX_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Input-centric reverse-window kernel for the general (non-divisible or
    up-sampling) case.

    An input element i in a dimension of size Dim is claimed by the output cells
    o in [i*ODim//Dim, min(ODim-1, ((i+1)*ODim - 1)//Dim)], so each input element
    accumulates the gradients of at most LOOP_H*LOOP_W neighbouring windows whose
    saved index equals its flattened in-plane position. No atomics are needed.
    """
    pid = tl.program_id(0)
    plane = pid // NBLK
    blk = pid - plane * NBLK
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW

    h = offs // W
    w = offs - h * W

    oh_lo = (h * OH) // H
    oh_hi = tl.minimum(OH - 1, ((h + 1) * OH - 1) // H)
    ow_lo = (w * OW) // W
    ow_hi = tl.minimum(OW - 1, ((w + 1) * OW - 1) // W)

    go_base = plane * S_GO_P
    idx_base = plane * S_IDX_P

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(LOOP_H):
        oh = oh_lo + i
        mh = oh <= oh_hi
        for j in tl.static_range(LOOP_W):
            ow = ow_lo + j
            m = mask & mh & (ow <= ow_hi)
            ogo = go_base + oh * S_GO_H + ow * S_GO_W
            oidx = idx_base + oh * S_IDX_H + ow * S_IDX_W
            idx = tl.load(idx_ptr + oidx, mask=m, other=-1).to(tl.int32)
            g = tl.load(go_ptr + ogo, mask=m, other=0.0)
            acc += tl.where(idx == offs, g.to(tl.float32), 0.0)

    tl.store(
        out_ptr + plane * HW + offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _adaptive_max_pool2d_backward_div_kernel(
    go_ptr,
    idx_ptr,
    out_ptr,
    W: tl.constexpr,
    HW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    WB: tl.constexpr,
    RB: tl.constexpr,
    NWB: tl.constexpr,
    NRB: tl.constexpr,
    S_GO_P: tl.constexpr,
    S_GO_H: tl.constexpr,
    S_GO_W: tl.constexpr,
    S_IDX_P: tl.constexpr,
    S_IDX_H: tl.constexpr,
    S_IDX_W: tl.constexpr,
):
    """Exactly-divisible fast path.

    When OH divides H (and OW divides W) every input row maps to exactly one
    output row and every input column to exactly one output column, so the
    adaptive windows are disjoint and the reverse map collapses to
    oh = h // KH, ow = w // KW with KH = H//OH, KW = W//OW. One program owns one
    (plane, oh) and a tile of RB input rows x WB input columns; the saved index
    and gradient depend only on (oh, w), so they are loaded once per program and
    broadcast over the input rows. All per-element window arithmetic reduces to
    one division (w // KW) and one add (h*W + w).
    """
    pid = tl.program_id(0)
    wb = pid % NWB
    t = pid // NWB
    rb = t % NRB
    t = t // NRB
    oh = t % OH
    plane = t // OH

    c = wb * WB + tl.arange(0, WB)
    r = rb * RB + tl.arange(0, RB)
    mc = c < W
    mr = r < KH

    ow = c // KW
    idxv = tl.load(
        idx_ptr + plane * S_IDX_P + oh * S_IDX_H + ow * S_IDX_W,
        mask=mc,
        other=-1,
    ).to(tl.int32)
    gov = tl.load(
        go_ptr + plane * S_GO_P + oh * S_GO_H + ow * S_GO_W,
        mask=mc,
        other=0.0,
    )

    h = oh * KH + r
    p = h[:, None] * W + c[None, :]
    m = mr[:, None] & mc[None, :]
    res = tl.where(idxv[None, :] == p, gov[None, :], 0.0)
    tl.store(
        out_ptr + plane * HW + p,
        res.to(out_ptr.dtype.element_ty),
        mask=m,
    )


def adaptive_max_pool2d_backward(grad_output, self, indices):
    logger.debug("GEMS_METAX ADAPTIVE_MAX_POOL2D_BACKWARD")
    H = self.shape[-2]
    W = self.shape[-1]
    OH = grad_output.shape[-2]
    OW = grad_output.shape[-1]
    HW = H * W
    out = torch.empty_like(self)
    P = self.numel() // HW if HW > 0 else 0
    if P == 0 or HW == 0:
        return out

    go3 = grad_output.view(P, OH, OW)
    idx3 = indices.view(P, OH, OW)
    out3 = out.view(P, H, W)

    s_go = (go3.stride(0), go3.stride(1), go3.stride(2))
    s_idx = (idx3.stride(0), idx3.stride(1), idx3.stride(2))

    if OH > 0 and OW > 0 and H % OH == 0 and W % OW == 0:
        # Disjoint windows -> broadcast fast path, no per-element window math.
        KH = H // OH
        KW = W // OW
        w_p2 = triton.next_power_of_2(W)
        wb = min(w_p2, _LANE_BUDGET)
        rb = min(triton.next_power_of_2(KH), max(1, _LANE_BUDGET // wb))
        nwb = triton.cdiv(W, wb)
        nrb = triton.cdiv(KH, rb)
        lanes = rb * wb
        num_warps = max(1, min(8, lanes // 256))
        _adaptive_max_pool2d_backward_div_kernel[(P * OH * nrb * nwb,)](
            go3,
            idx3,
            out3,
            W=W,
            HW=HW,
            OH=OH,
            OW=OW,
            KH=KH,
            KW=KW,
            WB=wb,
            RB=rb,
            NWB=nwb,
            NRB=nrb,
            S_GO_P=s_go[0],
            S_GO_H=s_go[1],
            S_GO_W=s_go[2],
            S_IDX_P=s_idx[0],
            S_IDX_H=s_idx[1],
            S_IDX_W=s_idx[2],
            num_warps=num_warps,
        )
        return out

    nblk = triton.cdiv(HW, _BLOCK)
    loop_h = min(OH, (OH + H - 1) // H + 1)
    loop_w = min(OW, (OW + W - 1) // W + 1)

    _adaptive_max_pool2d_backward_kernel[(P * nblk,)](
        go3,
        idx3,
        out3,
        HW=HW,
        W=W,
        H=H,
        OW=OW,
        OH=OH,
        LOOP_H=loop_h,
        LOOP_W=loop_w,
        NBLK=nblk,
        S_GO_P=s_go[0],
        S_GO_H=s_go[1],
        S_GO_W=s_go[2],
        S_IDX_P=s_idx[0],
        S_IDX_H=s_idx[1],
        S_IDX_W=s_idx[2],
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
