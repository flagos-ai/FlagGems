"""Triton implementation of aten::conv_tbc_backward.

Forward (time-major 1D cross-correlation, weight layout (K, Cin, Cout)):
    y[u, b, co] = bias[co] + sum_{k, ci} x[u + k - pad, b, ci] * W[k, ci, co]
with x masked to [0, T) and u in [0, T_out), T_out = T + 2*pad - K + 1.

Backward, with g = grad_output (T_out, B, Cout):
    grad_bias[co]                 = sum_{u, b} g[u, b, co]
    grad_weight[k, ci, co]        = sum_{u, b} g[u, b, co] * x[u + k - pad, b, ci]
    grad_input[t, b, ci]          = sum_{k, co} g[t + pad - k, b, co] * W[k, ci, co]

Flattening row = t*B + b turns every time shift into a constant row offset
(shift * B), so both backward passes are plain tiled GEMMs on the flattened
(T*B, C) matrices, and BOTH fit in a single launch with a flat grid:

    pid <  NA : grad_input  program (ci, tb)   -> contraction over (k, co)
    pid >= NA : grad_weight program (ci, co, k) -> contraction over T_out*B,
                with the grad_bias column sum folded into the (ci==0, k==0)
                group, which sees the whole row range in one program.

Keeping grad_weight free of any cross-program reduction (its parallelism comes
from the (ci, co, k) tile plane instead of a split over the row axis) is what
allows one launch, no partial buffers, no atomics and no second pass: for these
small workloads the per-call host/launch cost is a large share of the measured
latency, so a second launch is more expensive than the tiling freedom it buys.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _row_off(r, B, st, sb, CG: tl.constexpr):
    """Flat (t, b) row -> element offset of column 0."""
    if CG:
        # stride_t == B * stride_b  =>  t*st + b*sb == r*sb
        return r * sb
    else:
        t = r // B
        return t * st + (r - t * B) * sb


@triton.jit
def _conv_tbc_kernel(
    G,
    X,
    W,
    GI,
    GW,
    GB,
    T,
    B,
    CIN,
    COUT,
    K,
    PAD,
    sg_t,
    sg_b,
    sg_c,
    sx_t,
    sx_b,
    sx_c,
    sw_k,
    sw_ci,
    sw_co,
    CG: tl.constexpr,
    CX: tl.constexpr,
    I64: tl.constexpr,
    DTL: tl.constexpr,
    BTA: tl.constexpr,
    BCIA: tl.constexpr,
    BCOA: tl.constexpr,
    BTB: tl.constexpr,
    BCIB: tl.constexpr,
    BCOB: tl.constexpr,
):
    TB = T * B
    TOUTB = (T + 2 * PAD - K + 1) * B
    ncia = tl.cdiv(CIN, BCIA)
    ntb = tl.cdiv(TB, BTA)
    na = ncia * ntb
    pid = tl.program_id(0)

    if pid < na:
        # ---------------- grad_input: contraction over (k, co) ----------------
        pid_ci = pid % ncia
        pid_tb = pid // ncia

        r = pid_tb * BTA + tl.arange(0, BTA)
        if I64:
            r = r.to(tl.int64)
        mr = r < TB

        ci = pid_ci * BCIA + tl.arange(0, BCIA)
        mci = ci < CIN

        acc = tl.zeros((BTA, BCIA), dtype=tl.float32)
        co0 = tl.arange(0, BCOA) * sg_c
        ncb = tl.cdiv(COUT, BCOA)

        for k in range(0, K):
            ru = r + (PAD - k) * B
            mg = mr & (ru >= 0) & (ru < TOUTB)
            ro = _row_off(ru, B, sg_t, sg_b, CG)
            for cb in range(0, ncb):
                co = cb * BCOA + tl.arange(0, BCOA)
                mc = co < COUT
                gt = tl.load(
                    G + ro[:, None] + (co0 + cb * BCOA * sg_c)[None, :],
                    mask=mg[:, None] & mc[None, :],
                    other=0.0,
                )
                wt = tl.load(
                    W + k * sw_k + ci[None, :] * sw_ci + co[:, None] * sw_co,
                    mask=mci[None, :] & mc[:, None],
                    other=0.0,
                )
                if DTL == 0:
                    acc = tl.dot(
                        gt.to(tl.float32),
                        wt.to(tl.float32),
                        acc,
                        input_precision="ieee",
                    )
                elif DTL == 1:
                    acc = tl.dot(gt.to(tl.float16), wt.to(tl.float16), acc)
                else:
                    acc = tl.dot(gt.to(tl.bfloat16), wt.to(tl.bfloat16), acc)

        tl.store(
            GI + r[:, None] * CIN + ci[None, :],
            acc.to(GI.dtype.element_ty),
            mask=mr[:, None] & mci[None, :],
        )
    else:
        # ------------- grad_weight (+ grad_bias): contraction over T_out*B -----
        q = pid - na
        ncib = tl.cdiv(CIN, BCIB)
        ncob = tl.cdiv(COUT, BCOB)
        pci = q % ncib
        tmp = q // ncib
        pco = tmp % ncob
        kb = tmp // ncob

        cib = pci * BCIB + tl.arange(0, BCIB)
        mcib = cib < CIN
        cob = pco * BCOB + tl.arange(0, BCOB)
        mcob = cob < COUT

        accb = tl.zeros((BCIB, BCOB), dtype=tl.float32)
        bacc = tl.zeros((BCOB,), dtype=tl.float32)
        do_b = (pci == 0) & (kb == 0)

        gco = (cob * sg_c)[None, :]
        xci = (cib * sx_c)[None, :]
        # grad_weight[k] = sum_u g[u, co] * x[u + k - pad, ci]
        shift = (kb - PAD) * B
        nrbb = tl.cdiv(TOUTB, BTB)

        for rb in range(0, nrbb):
            rub = rb * BTB + tl.arange(0, BTB)
            if I64:
                rub = rub.to(tl.int64)
            mru = rub < TOUTB
            xub = rub + shift
            mxb = mru & (xub >= 0) & (xub < TB)
            rogb = _row_off(rub, B, sg_t, sg_b, CG)
            roxb = _row_off(xub, B, sx_t, sx_b, CX)

            gtb = tl.load(
                G + rogb[:, None] + gco, mask=mru[:, None] & mcob[None, :], other=0.0
            )
            xtb = tl.load(
                X + roxb[:, None] + xci, mask=mxb[:, None] & mcib[None, :], other=0.0
            )

            if DTL == 0:
                accb = tl.dot(
                    tl.trans(xtb).to(tl.float32),
                    gtb.to(tl.float32),
                    accb,
                    input_precision="ieee",
                )
            elif DTL == 1:
                accb = tl.dot(tl.trans(xtb).to(tl.float16), gtb.to(tl.float16), accb)
            else:
                accb = tl.dot(tl.trans(xtb).to(tl.bfloat16), gtb.to(tl.bfloat16), accb)

            if do_b:
                bacc += tl.sum(gtb.to(tl.float32), 0)

        tl.store(
            GW + kb * (CIN * COUT) + cib[:, None] * COUT + cob[None, :],
            accb.to(GW.dtype.element_ty),
            mask=mcib[:, None] & mcob[None, :],
        )
        if do_b:
            tl.store(GB + cob, bacc.to(GB.dtype.element_ty), mask=mcob)


def _bc(n, cap):
    """Smallest power of two >= n, clamped to [16, cap]."""
    p = 16
    while p < n and p < cap:
        p *= 2
    return p


def _qtile(n):
    """A quarter of the channel count, rounded up to a power of two and clamped
    to [16, 32]. Without a row split, grad_weight's parallelism is
    K*cdiv(Cin,b)*cdiv(Cout,b) programs and its read amplification is
    (Cin/b + Cout/b): 16 keeps the C=64 shapes cheap, 32 keeps 4x4 tiles per k
    for larger channels, and stopping at 32 avoids the 80-program, 32-iteration
    serial loop that a 64-wide tile produced for Cout=256."""
    q = 16
    while q < 32 and q * 4 < n:
        q *= 2
    return q


def conv_tbc_backward(self, input, weight, bias, pad):
    logger.debug("GEMS_HYGON CONV_TBC_BACKWARD")
    g = self  # grad_output, NOT the module/self argument

    if input.dim() != 3 or weight.dim() != 3 or bias.dim() != 1:
        raise RuntimeError(
            "conv_tbc_backward: expected 3D input, 3D weight and 1D bias, got "
            f"{input.dim()}D input, {weight.dim()}D weight, {bias.dim()}D bias"
        )
    if g.dim() != 3:
        raise RuntimeError(
            f"conv_tbc_backward: expected 3D grad_output, got {g.dim()}D"
        )

    T, B, Cin = input.shape
    K, Cin_w, Cout = weight.shape
    Tout = T + 2 * pad - K + 1

    if Cin_w != Cin or bias.shape[0] != Cout:
        raise RuntimeError(
            "conv_tbc_backward: inconsistent channel sizes: input "
            f"{tuple(input.shape)}, weight {tuple(weight.shape)}, "
            f"bias {tuple(bias.shape)}"
        )
    if tuple(g.shape) != (Tout, B, Cout):
        raise RuntimeError(
            "conv_tbc_backward: expected grad_output of shape "
            f"{(Tout, B, Cout)} (T_out = T + 2*pad - K + 1), got "
            f"{tuple(g.shape)}"
        )

    dev = input.device
    if K <= 0 or Cout <= 0 or Cin <= 0 or T <= 0 or B <= 0 or Tout <= 0:
        return (
            torch.zeros((T, B, Cin), dtype=input.dtype, device=dev),
            torch.zeros((K, Cin, Cout), dtype=weight.dtype, device=dev),
            torch.zeros((Cout,), dtype=bias.dtype, device=dev),
        )

    gi = torch.empty((T, B, Cin), dtype=input.dtype, device=dev)
    gw = torch.empty((K, Cin, Cout), dtype=weight.dtype, device=dev)
    gb = torch.empty((Cout,), dtype=bias.dtype, device=dev)

    TB = T * B
    TOUTB = Tout * B

    sg_t, sg_b, sg_c = g.stride()
    sx_t, sx_b, sx_c = input.stride()
    sw_k, sw_ci, sw_co = weight.stride()

    CG = sg_t == B * sg_b
    CX = sx_t == B * sx_b
    I64 = max(gi.numel(), gw.numel(), g.numel(), input.numel()) >= (1 << 31)

    dtl = 0
    if g.dtype == weight.dtype == input.dtype:
        if g.dtype == torch.float16:
            dtl = 1
        elif g.dtype == torch.bfloat16:
            dtl = 2

    BCIA = _bc(Cin, 64)
    BCOA = _bc(Cout, 64)
    BTA = _bc(TB, 64)
    BCIB = _qtile(Cin)
    BCOB = _qtile(Cout)
    BTB = _bc(TOUTB, 128)

    na = triton.cdiv(Cin, BCIA) * triton.cdiv(TB, BTA)
    nb = K * triton.cdiv(Cin, BCIB) * triton.cdiv(Cout, BCOB)

    _conv_tbc_kernel[(na + nb,)](
        g,
        input,
        weight,
        gi,
        gw,
        gb,
        T,
        B,
        Cin,
        Cout,
        K,
        pad,
        sg_t,
        sg_b,
        sg_c,
        sx_t,
        sx_b,
        sx_c,
        sw_k,
        sw_ci,
        sw_co,
        CG=CG,
        CX=CX,
        I64=I64,
        DTL=dtl,
        BTA=BTA,
        BCIA=BCIA,
        BCOA=BCOA,
        BTB=BTB,
        BCIB=BCIB,
        BCOB=BCOB,
        num_warps=4,
        num_stages=2,
    )

    return gi, gw, gb
