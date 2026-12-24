"""Triton implementation of aten::conv_tbc_backward (TBC layout, time-major).

Reference semantics (verified against ATen in fp64 on CPU):
    out[t, b, co] = bias[co] + sum_{k, ci} x[t + k - pad, b, ci] * W[k, ci, co]
    grad_bias[co]        = sum_{t, b} gout[t, b, co]
    grad_weight[k, ci, co] = sum_{t, b} gout[t, b, co] * x[t + k - pad, b, ci]
    grad_input[s, b, ci]   = sum_{k, co} gout[s + pad - k, b, co] * W[k, ci, co]

All three gradients are gathers over the flat (t, b) row index with explicit
tensor strides, so non-contiguous inputs need no host-side copies.

Two launches per call:
  * _gw_kernel : grid (K * n_ci * n_co, split).  Reduces over the (t, b) axis and
                 also produces the grad_bias column sums (only the k == 0,
                 ib == 0 program of each (co block, split) adds them up).  When
                 split > 1 it writes fp32 partials.
  * _gi_kernel : grid (gi programs + reduce programs).  The first NGI programs
                 compute the grad_input tiles; the remaining programs fold the
                 grad_weight / grad_bias partials.  Both roles share one launch
                 because grad_weight is launched first and kernels on a stream
                 run in order, which keeps the whole op at two launches.

Masks are specialised at compile time (R/CI/CO_EXACT): a block that divides its
axis exactly drops that mask term, so the channel-contiguous axis keeps fully
vectorised loads instead of per-element predication.  All math accumulates in
fp32; only the final store casts to the output dtype.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- #
# kernels
# ----------------------------------------------------------------------------- #
@triton.jit
def _gi_kernel(
    GOUT,
    W,
    GI,
    PART,
    GW,
    BIAS_PART,
    GB,
    B,
    CIN,
    COUT,
    K,
    PAD,
    TOUT,
    sgT,
    sgB,
    sgC,
    swK,
    swI,
    swO,
    NR,
    NCO,
    NCI,
    NGI,
    NPART,
    PN,
    NCOB,
    SPLIT,
    BLOCK_R: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    MODE: tl.constexpr,
    R_EXACT: tl.constexpr,
    CI_EXACT: tl.constexpr,
    CO_EXACT: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid < NGI:
        pid_r = pid // NCI
        pid_c = pid - pid_r * NCI

        r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        t = r // B
        b = r - t * B
        ci = pid_c * BLOCK_CI + tl.arange(0, BLOCK_CI)

        acc = tl.zeros((BLOCK_R, BLOCK_CI), dtype=tl.float32)
        for k in range(0, K):
            gr = t + PAD - k
            gm = (gr >= 0) & (gr < TOUT)
            for i in range(0, NCO):
                co = i * BLOCK_CO + tl.arange(0, BLOCK_CO)
                gp = GOUT + gr[:, None] * sgT + b[:, None] * sgB + co[None, :] * sgC
                if CO_EXACT:
                    if R_EXACT:
                        g_tile = tl.load(gp, mask=gm[:, None], other=0.0)
                    else:
                        g_tile = tl.load(
                            gp, mask=(r < NR)[:, None] & gm[:, None], other=0.0
                        )
                else:
                    if R_EXACT:
                        g_tile = tl.load(
                            gp, mask=gm[:, None] & (co < COUT)[None, :], other=0.0
                        )
                    else:
                        g_tile = tl.load(
                            gp,
                            mask=(r < NR)[:, None] & gm[:, None] & (co < COUT)[None, :],
                            other=0.0,
                        )
                wp = W + k * swK + co[:, None] * swO + ci[None, :] * swI
                if CO_EXACT and CI_EXACT:
                    w_tile = tl.load(wp)
                elif CO_EXACT:
                    w_tile = tl.load(wp, mask=(ci < CIN)[None, :], other=0.0)
                elif CI_EXACT:
                    w_tile = tl.load(wp, mask=(co < COUT)[:, None], other=0.0)
                else:
                    w_tile = tl.load(
                        wp,
                        mask=(co < COUT)[:, None] & (ci < CIN)[None, :],
                        other=0.0,
                    )
                if MODE == 1:
                    acc = tl.dot(g_tile, w_tile, acc, input_precision="tf32x3")
                elif MODE == 2:
                    acc = tl.dot(g_tile, w_tile, acc, input_precision="ieee")
                else:
                    acc = tl.dot(g_tile, w_tile, acc)

        op = GI + r[:, None] * CIN + ci[None, :]
        v = acc.to(GI.dtype.element_ty)
        if CI_EXACT and R_EXACT:
            tl.store(op, v)
        elif CI_EXACT:
            tl.store(op, v, mask=(r < NR)[:, None])
        elif R_EXACT:
            tl.store(op, v, mask=(ci < CIN)[None, :])
        else:
            tl.store(op, v, mask=(r < NR)[:, None] & (ci < CIN)[None, :])
    else:
        if pid < NGI + NPART:
            rpid = pid - NGI
            off = rpid * RBLOCK + tl.arange(0, RBLOCK)
            mask = off < PN
            pacc = tl.zeros((RBLOCK,), dtype=tl.float32)
            for s in range(0, SPLIT):
                pacc += tl.load(PART + s * PN + off, mask=mask, other=0.0)
            tl.store(GW + off, pacc.to(GW.dtype.element_ty), mask=mask)
            if rpid == 0:
                boff = tl.arange(0, RBLOCK)
                bacc = tl.zeros((RBLOCK,), dtype=tl.float32)
                for s in range(0, SPLIT):
                    bacc += tl.load(
                        BIAS_PART + s * NCOB + boff, mask=boff < NCOB, other=0.0
                    )
                tl.store(GB + boff, bacc.to(GB.dtype.element_ty), mask=boff < COUT)


@triton.jit
def _gw_kernel(
    GOUT,
    X,
    OUT,
    BIAS_OUT,
    B,
    CIN,
    COUT,
    K,
    PAD,
    T,
    sgT,
    sgB,
    sgC,
    sxT,
    sxB,
    sxC,
    soS,
    soK,
    soI,
    soO,
    NR,
    NIT,
    NCI,
    NCOB,
    BLOCK_R: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    MODE: tl.constexpr,
    R_EXACT: tl.constexpr,
    CI_EXACT: tl.constexpr,
    CO_EXACT: tl.constexpr,
    BIAS_DIRECT: tl.constexpr,
):
    pid0 = tl.program_id(0)
    sp = tl.program_id(1)

    k = pid0 % K
    tmp = pid0 // K
    ib = tmp % NCI
    jb = tmp // NCI

    ci = ib * BLOCK_CI + tl.arange(0, BLOCK_CI)
    co = jb * BLOCK_CO + tl.arange(0, BLOCK_CO)

    shift = k - PAD
    r_start = sp * NIT * BLOCK_R
    do_bias = (k == 0) & (ib == 0)

    acc = tl.zeros((BLOCK_CI, BLOCK_CO), dtype=tl.float32)
    bacc = tl.zeros((BLOCK_CO,), dtype=tl.float32)
    for it in range(0, NIT):
        r = r_start + it * BLOCK_R + tl.arange(0, BLOCK_R)
        tt = r // B
        bb = r - tt * B
        xt = tt + shift
        xm = (xt >= 0) & (xt < T)

        gp = GOUT + tt[:, None] * sgT + bb[:, None] * sgB + co[None, :] * sgC
        if CO_EXACT:
            if R_EXACT:
                g_tile = tl.load(gp)
            else:
                g_tile = tl.load(gp, mask=(r < NR)[:, None], other=0.0)
        else:
            g_tile = tl.load(
                gp, mask=(r < NR)[:, None] & (co < COUT)[None, :], other=0.0
            )
        xp = X + xt[:, None] * sxT + bb[:, None] * sxB + ci[None, :] * sxC
        if CI_EXACT:
            x_tile = tl.load(xp, mask=xm[:, None], other=0.0)
        else:
            x_tile = tl.load(xp, mask=xm[:, None] & (ci < CIN)[None, :], other=0.0)

        if MODE == 1:
            acc = tl.dot(tl.trans(x_tile), g_tile, acc, input_precision="tf32x3")
        elif MODE == 2:
            acc = tl.dot(tl.trans(x_tile), g_tile, acc, input_precision="ieee")
        else:
            acc = tl.dot(tl.trans(x_tile), g_tile, acc)
        if do_bias:
            bacc += tl.sum(g_tile.to(tl.float32), axis=0)

    op = OUT + sp * soS + k * soK + ci[:, None] * soI + co[None, :] * soO
    v = acc.to(OUT.dtype.element_ty)
    if CI_EXACT and CO_EXACT:
        tl.store(op, v)
    else:
        tl.store(op, v, mask=(ci < CIN)[:, None] & (co < COUT)[None, :])

    if do_bias:
        if BIAS_DIRECT:
            if CO_EXACT:
                tl.store(BIAS_OUT + co, bacc.to(BIAS_OUT.dtype.element_ty))
            else:
                tl.store(
                    BIAS_OUT + co,
                    bacc.to(BIAS_OUT.dtype.element_ty),
                    mask=co < COUT,
                )
        else:
            tl.store(BIAS_OUT + sp * NCOB + co, bacc)


# ----------------------------------------------------------------------------- #
# host-side helpers
# ----------------------------------------------------------------------------- #
def _clamp_pow2(x, lo, hi):
    v = lo
    while v < x and v < hi:
        v <<= 1
    return v if v <= hi else hi


def _largest_divisor(n, limit):
    """Largest divisor of n that is <= limit (returns 1 if none)."""
    if limit < 1:
        return 1
    for d in range(min(limit, n), 0, -1):
        if n % d == 0:
            return d
    return 1


def conv_tbc_backward(self, input, weight, bias, pad):
    logger.debug("GEMS_MTHREADS CONV_TBC_BACKWARD")
    gout = self
    if gout.dim() != 3 or input.dim() != 3 or weight.dim() != 3 or bias.dim() != 1:
        raise RuntimeError(
            "conv_tbc_backward: grad_output/input/weight must be 3D and bias 1D"
        )
    T, B, Cin = input.shape
    K, Cin_w, Cout = weight.shape
    pad = int(pad)
    if Cin != Cin_w:
        raise RuntimeError("conv_tbc_backward: input.size(2) must match weight.size(1)")
    if bias.shape[0] != Cout:
        raise RuntimeError("conv_tbc_backward: weight.size(2) must match bias.size(0)")
    T_out = T + 2 * pad - K + 1
    if T_out <= 0:
        raise RuntimeError(
            "conv_tbc_backward: kernel size / padding gives an empty output"
        )
    if gout.shape[0] != T_out or gout.shape[1] != B or gout.shape[2] != Cout:
        raise RuntimeError(
            "conv_tbc_backward: grad_output shape is inconsistent with input/weight/pad"
        )

    grad_input = torch.empty((T, B, Cin), device=input.device, dtype=input.dtype)
    grad_weight = torch.empty((K, Cin, Cout), device=weight.device, dtype=weight.dtype)
    grad_bias = torch.empty((Cout,), device=bias.device, dtype=bias.dtype)

    if T * B == 0 or Cout == 0 or Cin == 0 or K == 0:
        return grad_input, grad_weight, grad_bias

    # fp32 needs fp32-grade accuracy: plain tf32 truncation fails the pytest
    # tolerance, and the FMA ("ieee") dot lowering mis-executes on this backend
    # for wide tiles, so use the split-tf32 (tf32x3) tensor-core path.  Half and
    # bfloat16 use their native dot with fp32 accumulation.  fp32 dot tiles are
    # kept at <= 64 because wider fp32 dot operands fault on this backend.
    is_f32 = gout.dtype == torch.float32
    mode = 1 if is_f32 else 0
    cap = 64 if is_f32 else 128

    # ---- grad_weight (+ grad_bias) : launched first, writes fp32 partials ----
    NR = T_out * B
    N = K * Cin * Cout
    WBCI = _clamp_pow2(Cin, 16, cap)
    # Halving the co tile doubles the x re-reads but halves the fp32 accumulator,
    # which is the largest per-program resource and therefore the occupancy cap.
    WBCO = _clamp_pow2(Cout, 16, min(cap, 64))
    wnci = triton.cdiv(Cin, WBCI)
    wnco = triton.cdiv(Cout, WBCO)
    NCOB = wnco * WBCO
    WBR = 32
    if NR < WBR:
        WBR = 16
    tiles = K * wnci * wnco

    # Split the (t, b) reduction so the grid reaches the machine, bounded by the
    # fp32 partial traffic and by keeping the reduction loop at >= 4 iterations
    # per program.  Measured on this target: more concurrent programs beats less
    # partial traffic, so the CTA target is deliberately high.
    target = max(1, -(-240 // tiles))
    target = min(target, 32, max(1, 16_000_000 // (4 * N)))
    if NR % WBR == 0:
        nblk = NR // WBR
        split = _largest_divisor(nblk, max(1, min(target, nblk // 4)))
        wnit = max(1, nblk // split)
        r_exact = True
    else:
        split = max(1, min(target, max(1, NR // WBR)))
        wnit = triton.cdiv(triton.cdiv(NR, split), WBR)
        r_exact = False

    if split > 1:
        part = torch.empty((split, N), device=grad_weight.device, dtype=torch.float32)
        bias_part = torch.empty(
            (split, NCOB), device=grad_bias.device, dtype=torch.float32
        )
        out_buf = part
        soS, soK, soI, soO = N, Cin * Cout, Cout, 1
        bias_buf = bias_part
        bias_direct = False
    else:
        out_buf = grad_weight
        soS, soK, soI, soO = 0, Cin * Cout, Cout, 1
        bias_buf = grad_bias
        bias_direct = True

    wnw = 8 if WBCI * WBCO >= 8192 else 4
    _gw_kernel[(tiles, split)](
        gout,
        input,
        out_buf,
        bias_buf,
        B,
        Cin,
        Cout,
        K,
        pad,
        T,
        gout.stride(0),
        gout.stride(1),
        gout.stride(2),
        input.stride(0),
        input.stride(1),
        input.stride(2),
        soS,
        soK,
        soI,
        soO,
        NR,
        wnit,
        wnci,
        NCOB,
        BLOCK_R=WBR,
        BLOCK_CI=WBCI,
        BLOCK_CO=WBCO,
        MODE=mode,
        R_EXACT=r_exact,
        CI_EXACT=(Cin % WBCI == 0),
        CO_EXACT=(Cout % WBCO == 0),
        BIAS_DIRECT=bias_direct,
        num_warps=wnw,
        num_stages=1,
    )

    # ---- grad_input (+ folding of the partials) ----
    GNR = T * B
    BCI = _clamp_pow2(Cin, 16, cap)
    # The co tile only spans the reduction axis, so shrinking it costs no extra
    # grad_output traffic while shrinking both dot operands, which raises occupancy.
    BCO = _clamp_pow2(Cout, 16, min(cap, 64))
    nci = triton.cdiv(Cin, BCI)
    nco = triton.cdiv(Cout, BCO)
    # Row block: aim for ~2 CTAs per SM; narrower rows means more programs, which
    # measured better than fewer, larger ones.  A row block below 64 may only be
    # combined with narrow (<= 64) dot tiles: wider fp16/bf16 dot tiles mis-compute
    # or fault on this backend.
    BR = 64
    for cand in (min(128, cap), 64, 32, 16):
        if cand >= 64 or BCI * BCO <= 4096:
            BR = cand
            if triton.cdiv(GNR, cand) * nci >= 120:
                break
    ngr = triton.cdiv(GNR, BR)
    ngi = ngr * nci
    rblock = 1024
    npart = 0 if split == 1 else triton.cdiv(N, rblock)
    nw = 8 if BR * BCI >= 8192 else 4
    _gi_kernel[(ngi + npart,)](
        gout,
        weight,
        grad_input,
        out_buf,
        grad_weight,
        bias_buf,
        grad_bias,
        B,
        Cin,
        Cout,
        K,
        pad,
        T_out,
        gout.stride(0),
        gout.stride(1),
        gout.stride(2),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        GNR,
        nco,
        nci,
        ngi,
        npart,
        N,
        NCOB,
        split,
        BLOCK_R=BR,
        BLOCK_CI=BCI,
        BLOCK_CO=BCO,
        MODE=mode,
        R_EXACT=(GNR % BR == 0),
        CI_EXACT=(Cin % BCI == 0),
        CO_EXACT=(Cout % BCO == 0),
        RBLOCK=rblock,
        num_warps=nw,
        num_stages=1,
    )

    return grad_input, grad_weight, grad_bias
