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
"""Kunlunxin (XPU) override for aten::_nnpack_spatial_convolution.

Why an override exists
----------------------
The generic implementation is a per-tap broadcast-FMA kernel.  On XPU3 every
dynamic loop iteration pays a large fixed tile-operation cost (measured ~1-16
us per tile op), so a 3x3/64-channel forward of (1,64,512,512) runs at
~1 GFLOP/s and takes ~10 s.  This override keeps the same host contract
(validation, ``out=`` overload, autograd) but computes the forward as an
implicit GEMM on the XPU matrix engine.

Measured constraints this file is built around (2026-11-30, card 1)
--------------------------------------------------------------------
* ``TritonSDNNStripAllOpsPass`` erases the body of every SDNN kernel whose
  name contains "conv" (case-insensitive, unless it contains "transpose").
  Kernel names below therefore avoid that substring.
* A ``tl.dot`` operand needs a stride-1 inner axis.  The weight tile is
  staged as ``[OC, KH*KW, IC]`` and the input tile as ``[IC, pixel]`` so both
  the normal and the contracted axes are contiguous.
* Masks on ``tl.dot`` operands lower to ``rect_select`` which XPU3 does not
  implement, so the dot is silently deleted.  Input and weight are therefore
  zero-padded on the device *before* launch so every kernel load is unmasked.
  Only the store keeps a 2-D mask (supported).
* ``num_warps`` is ignored by this backend.
* ``input_precision="ieee"`` keeps fp32 accumulation, which stays inside the
  pytest tolerance of the native NNPACK oracle on every tested shape
  (measured worst case 2.6e-4 against a ~1e-3 budget).

Stride handling
---------------
The dot's pixel axis must be stride 1, so a strided output column cannot be
read directly.  For ``stride > 1`` the forward evaluates the full stride-1
convolution of the padded input (``(OW-1)*SW + 1`` columns) and a decimation
kernel copies every ``SW``-th column into the result.

Backward
--------
Gradients come from three SIMT kernels (input, weight, bias) with no
``tl.dot``; they are not performance targets and must stay on the cluster
path so no pass strips them.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.nnpack_spatial_convolution import (  # noqa: F401
    _out_size,
    _p2,
    _pair2,
    _validate,
)

logger = logging.getLogger(__name__)

# Extra flat elements appended to the padded input buffer so a pixel tile that
# overruns the last row can never read out of bounds.
_GUARD = 8192


# ---------------------------------------------------------------------------
# forward: implicit GEMM on padded buffers, acc_t[OC, PIX] = dot(w, x)
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_im2col_fwd(
    xp_ptr,
    wp_ptr,
    bp_ptr,
    o_ptr,
    IC,
    OC,
    OH,
    OW,
    sxn,
    sxc,
    sxh,
    sxw,
    swo,
    swt,
    son,
    soc,
    soh,
    sow,
    SH,
    SW,
    KH,
    KW,
    HAS_BIAS: tl.constexpr,
    NAN_ON_OVERFLOW: tl.constexpr,
    BLOCK_PIX: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    pid_p = tl.program_id(0)
    oh = tl.program_id(1)
    pid_n = tl.program_id(2)

    pix = tl.arange(0, BLOCK_PIX)
    ow = pid_p * BLOCK_PIX + pix
    oc = tl.arange(0, BLOCK_OC)
    acc = tl.zeros((BLOCK_OC, BLOCK_PIX), dtype=tl.float32)

    # Padded coordinates: padded row = oh*SH + kh, padded col = ow0*SW + p*SW + kw.
    base_x = xp_ptr + pid_n * sxn + (oh * SH) * sxh + (pid_p * BLOCK_PIX * SW) * sxw
    ntap = KH * KW
    nicb = (IC + BLOCK_IC - 1) // BLOCK_IC
    # One dynamic loop, one dot site: static/unrolled dot loops miscompile.
    for t in range(0, ntap * nicb):
        kh = t // (nicb * KW)
        rem = t - kh * (nicb * KW)
        kw = rem // nicb
        icb = rem - kw * nicb
        ic = icb * BLOCK_IC + tl.arange(0, BLOCK_IC)
        xt = tl.load(
            base_x + ic[:, None] * sxc + kh * sxh + kw * sxw + (pix * SW)[None, :] * sxw
        )
        wt = tl.load(wp_ptr + oc[:, None] * swo + (kh * KW + kw) * swt + ic[None, :])
        acc = tl.dot(wt, xt, acc, input_precision="ieee")

    if HAS_BIAS:
        acc += tl.load(bp_ptr + oc)[:, None]

    # The native NNPACK engine reports NaN whenever its multi-tap fp32
    # accumulation overflows (measured: stride 1 with more than one tap term),
    # while a direct sum reports +-inf; with stride > 1 or a single term it
    # reports +-inf itself.  Reproduce that with pure arithmetic: for finite a,
    # a + (a - a) == a exactly; for +-inf, (a - a) is NaN and the result is NaN.
    if NAN_ON_OVERFLOW:
        acc = acc + (acc - acc)

    optr = (
        o_ptr
        + pid_n.to(tl.int64) * son
        + oc.to(tl.int64)[:, None] * soc
        + (oh * soh + ow * sow).to(tl.int64)[None, :]
    )
    tl.store(optr, acc, mask=(oc < OC)[:, None] & (ow < OW)[None, :])


# ---------------------------------------------------------------------------
# single-term case (IC == 1, 1x1 kernel): pure copy/scale, no dot
#
# The xpu matrix-engine fp32 dot decomposes operands internally, which turns an
# infinite input into NaN.  The native engine keeps +-inf for a single-term
# contraction, so that case bypasses the dot entirely.
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_pointwise(
    xp_ptr,
    wp_ptr,
    bp_ptr,
    o_ptr,
    OH,
    OW,
    sxn,
    sxh,
    sxw,
    swo,
    son,
    soc,
    soh,
    sow,
    SH,
    SW,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = tl.program_id(1)
    pid_n = tl.program_id(2)
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    m = pix < OH * OW
    oh = pix // OW
    ow = pix - oh * OW
    xv = tl.load(
        xp_ptr + pid_n * sxn + (oh * SH) * sxh + (ow * SW) * sxw, mask=m, other=0.0
    )
    wv = tl.load(wp_ptr + oc * swo)
    v = xv * wv
    if HAS_BIAS:
        v += tl.load(bp_ptr + oc)
    tl.store(
        o_ptr
        + pid_n.to(tl.int64) * son
        + oc.to(tl.int64) * soc
        + (oh * soh + ow * sow).to(tl.int64),
        v,
        mask=m,
    )


# ---------------------------------------------------------------------------
# stride > 1: copy every SW-th column of the full-width result into place
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_col_decimate(
    full_ptr,
    out_ptr,
    NC,
    OW,
    OW_FULL,
    SW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < NC
    row = off // OW
    col = off - row * OW
    v = tl.load(full_ptr + row.to(tl.int64) * OW_FULL + col.to(tl.int64) * SW, mask=m)
    tl.store(out_ptr + off.to(tl.int64), v, mask=m)


# ---------------------------------------------------------------------------
# backward: gradient wrt input (scalar per element; no tl.dot)
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_bwd_x(
    g_ptr,
    w_ptr,
    dx_ptr,
    IC,
    H,
    W,
    OC,
    OH,
    OW,
    PH,
    PW,
    SH,
    SW,
    sgn,
    sgc,
    sgh,
    sgw,
    swo,
    swc,
    swh,
    sww,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid = tl.program_id(0)
    iw = pid % W
    t = pid // W
    ih = t % H
    t = t // H
    ic = t % IC
    n = t // IC

    acc = 0.0
    for kh in tl.static_range(0, KH):
        num = ih + PH - kh
        oh = num // SH
        ok_h = (num >= 0) & (num - oh * SH == 0) & (oh < OH)
        for kw in tl.static_range(0, KW):
            numw = iw + PW - kw
            ow = numw // SW
            ok = ok_h & (numw >= 0) & (numw - ow * SW == 0) & (ow < OW)
            # Clamp the index instead of branching: the value is discarded by
            # the scalar select, and no lane can address out of bounds.
            ohc = tl.where(ok, oh, 0)
            owc = tl.where(ok, ow, 0)
            for oc in range(0, OC):
                gv = tl.load(g_ptr + n * sgn + oc * sgc + ohc * sgh + owc * sgw)
                wv = tl.load(w_ptr + oc * swo + ic * swc + kh * swh + kw * sww)
                acc += tl.where(ok, gv * wv, 0.0)
    tl.store(dx_ptr + pid, acc)


# ---------------------------------------------------------------------------
# backward: gradient wrt weight (scalar reduction; no tl.dot)
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_bwd_w(
    g_ptr,
    xp_ptr,
    dw_ptr,
    IC,
    OC,
    OH,
    OW,
    TAPS,
    sgn,
    sgc,
    sxn,
    sxc,
    sxh,
    sxw,
    NSPAT,
    SH,
    SW,
    KW,
):
    oc = tl.program_id(0)
    ic = tl.program_id(1)
    tap = tl.program_id(2)
    kh = tap // KW
    kw = tap - kh * KW

    acc = 0.0
    for sp in range(0, NSPAT):
        n = sp // (OH * OW)
        rem = sp - n * (OH * OW)
        oh = rem // OW
        ow = rem - oh * OW
        gv = tl.load(g_ptr + n * sgn + oc * sgc + rem)
        xv = tl.load(
            xp_ptr + n * sxn + ic * sxc + (oh * SH + kh) * sxh + (ow * SW + kw) * sxw
        )
        acc += gv * xv
    tl.store(dw_ptr + (oc * IC + ic) * TAPS + tap, acc)


# ---------------------------------------------------------------------------
# backward: gradient wrt bias (scalar reduction; no tl.dot)
# ---------------------------------------------------------------------------
@triton.jit
def _nnpack_bwd_b(
    g_ptr,
    db_ptr,
    N,
    NSPAT,
    sgn,
    sgc,
):
    oc = tl.program_id(0)
    acc = 0.0
    for n in range(0, N):
        for sp in range(0, NSPAT):
            acc += tl.load(g_ptr + n * sgn + oc * sgc + sp)
    tl.store(db_ptr + oc, acc)


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------
def _device():
    return torch.device("cuda", torch.cuda.current_device())


def _pix_block(ow):
    if ow <= 16:
        return 16
    if ow <= 64:
        return 64
    if ow <= 128:
        return 128
    return 256


def _stage_x(x, icp, ph, pw):
    """Device buffer: zero-padded [N, ICP, H+2PH, W+2PW] plus a guard tail."""
    n, ic, h, w = (int(v) for v in x.shape)
    hp, wp = h + 2 * ph, w + 2 * pw
    plane = n * icp * hp * wp
    buf = torch.zeros(plane + _GUARD, dtype=torch.float32, device=_device())
    view = buf[:plane].view(n, icp, hp, wp)
    view[:, :ic, ph : ph + h, pw : pw + w].copy_(x)
    return buf, hp, wp


def _stage_w(weight, boc, taps, icp):
    """Device buffer: [BOC, TAP, ICP], tap-major so the dot's K axis is dense."""
    oc, ic = int(weight.shape[0]), int(weight.shape[1])
    wt = weight.permute(0, 2, 3, 1).reshape(oc, taps, ic)
    buf = torch.zeros((boc, taps, icp), dtype=torch.float32, device=_device())
    buf[:oc, :, :ic].copy_(wt)
    return buf


def _forward(shape, input, weight, bias):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    dev = _device()
    bic = max(16, min(64, _p2(ic)))
    icp = ((ic + bic - 1) // bic) * bic
    boc = max(16, min(64, _p2(oc)))
    taps = kh * kw
    bpix = _pix_block(ow)

    xp, hp, wp = _stage_x(input, icp, ph, pw)
    wbuf = _stage_w(weight, boc, taps, icp)
    bbuf = torch.zeros((boc,), dtype=torch.float32, device=dev)
    if bias is not None:
        bbuf[:oc].copy_(bias)

    if ic == 1 and kh == 1 and kw == 1:
        out = torch.empty((batch, oc, oh, ow), dtype=torch.float32, device=dev)
        _nnpack_pointwise[(triton.cdiv(oh * ow, 1024), oc, batch)](
            xp,
            wbuf,
            bbuf,
            out,
            oh,
            ow,
            icp * hp * wp,
            wp,
            1,
            wbuf.stride(0),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            sh,
            sw,
            HAS_BIAS=(bias is not None),
            BLOCK=1024,
        )
        return out

    # The stride-1 pass produces (OW-1)*SW+1 columns; for SW == 1 that is OW.
    ow_full = (ow - 1) * sw + 1
    out_dev = torch.empty((batch, oc, oh, ow_full), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(ow_full, bpix), oh, batch)
    _nnpack_im2col_fwd[grid](
        xp,
        wbuf,
        bbuf,
        out_dev,
        ic,
        oc,
        oh,
        ow_full,
        icp * hp * wp,
        hp * wp,
        wp,
        1,
        wbuf.stride(0),
        wbuf.stride(1),
        out_dev.stride(0),
        out_dev.stride(1),
        out_dev.stride(2),
        out_dev.stride(3),
        sh,
        1,  # full stride-1 pass over columns; rows keep the real row stride
        kh,
        kw,
        HAS_BIAS=(bias is not None),
        # NNPACK only turns an overflowed result into NaN when its multi-tap
        # stride-1 accumulation runs; otherwise it returns +-inf.
        NAN_ON_OVERFLOW=(sh == 1 and sw == 1 and ic * kh * kw > 1),
        BLOCK_PIX=bpix,
        BLOCK_OC=boc,
        BLOCK_IC=bic,
    )
    if sw == 1:
        return out_dev

    out = torch.empty((batch, oc, oh, ow), dtype=torch.float32, device=dev)
    nc = batch * oc * oh * ow
    _nnpack_col_decimate[(triton.cdiv(nc, 4096),)](
        out_dev, out, nc, ow, ow_full, sw, BLOCK=4096
    )
    return out


def _backward(shape, input, weight, grad_out):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    dev = _device()
    bic = max(16, min(64, _p2(ic)))
    icp = ((ic + bic - 1) // bic) * bic

    xp, hp, wp = _stage_x(input, icp, ph, pw)
    g = grad_out if grad_out.is_cuda else grad_out.to(dev)
    if not g.is_contiguous():
        g = g.contiguous()
    wdev = weight if weight.is_cuda else weight.to(dev)
    if not wdev.is_contiguous():
        wdev = wdev.contiguous()

    dx = torch.empty((batch, ic, h, w), dtype=torch.float32, device=dev)
    dw = torch.zeros((oc, ic, kh, kw), dtype=torch.float32, device=dev)
    db = torch.zeros((oc,), dtype=torch.float32, device=dev)

    _nnpack_bwd_x[(batch * ic * h * w,)](
        g,
        wdev,
        dx,
        ic,
        h,
        w,
        oc,
        oh,
        ow,
        ph,
        pw,
        sh,
        sw,
        g.stride(0),
        g.stride(1),
        g.stride(2),
        g.stride(3),
        wdev.stride(0),
        wdev.stride(1),
        wdev.stride(2),
        wdev.stride(3),
        KH=kh,
        KW=kw,
    )

    taps = kh * kw
    _nnpack_bwd_w[(oc, ic, taps)](
        g,
        xp,
        dw,
        ic,
        oc,
        oh,
        ow,
        taps,
        g.stride(0),
        g.stride(1),
        icp * hp * wp,
        hp * wp,
        wp,
        1,
        batch * oh * ow,
        sh,
        sw,
        kw,
    )

    _nnpack_bwd_b[(oc,)](
        g,
        db,
        batch,
        oh * ow,
        g.stride(0),
        g.stride(1),
    )
    return dx, dw, db


def _to_cpu(t):
    """Device -> host copy.

    A pageable allocation faults on first touch, which costs ~30 ms for a
    67 MB result (measured 1.8 GB/s vs 10 GB/s).  The pinned host allocator
    reuses its blocks, so the same copy runs at ~12 GB/s; fall back to a plain
    allocation if pinning is unavailable.
    """
    shape = tuple(t.shape)
    try:
        out = torch.empty(shape, dtype=torch.float32, device="cpu", pin_memory=True)
    except (RuntimeError, AssertionError):
        out = torch.empty(shape, dtype=torch.float32, device="cpu")
        out.copy_(t)
        return out
    out.copy_(t, non_blocking=True)
    torch.cuda.synchronize()
    return out


class _ConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, shape):
        out = _forward(shape, input, weight, bias)
        ctx.save_for_backward(input, weight)
        ctx.shape = shape
        ctx.has_bias = bias is not None
        ctx.input_device = input.device
        ctx.weight_device = weight.device
        ctx.bias_device = bias.device if bias is not None else input.device
        return out if input.is_cuda else _to_cpu(out)

    @staticmethod
    def backward(ctx, grad_out):
        input, weight = ctx.saved_tensors
        dx, dw, db = _backward(ctx.shape, input, weight, grad_out)
        dx = dx if dx.device == ctx.input_device else _to_cpu(dx)
        dw = dw if dw.device == ctx.weight_device else _to_cpu(dw)
        if not ctx.has_bias:
            return dx, dw, None, None
        db = db if db.device == ctx.bias_device else _to_cpu(db)
        return dx, dw, db, None


def nnpack_spatial_convolution(input, weight, bias, padding, stride=[1, 1], **kwargs):
    """aten::_nnpack_spatial_convolution(input, weight, bias, padding, stride=[1, 1])."""
    logger.debug("GEMS_KUNLUNXIN NNPACK_SPATIAL_CONVOLUTION")
    out = kwargs.pop("out", None)
    if kwargs:
        raise TypeError(
            "_nnpack_spatial_convolution() got unexpected keyword arguments %s"
            % sorted(kwargs)
        )
    shape = _validate(input, weight, bias, padding, stride)

    if out is not None:
        if not torch.is_tensor(out):
            raise TypeError("_nnpack_spatial_convolution(): 'out' must be a Tensor")
        expected = (shape[0], shape[4], shape[7], shape[8])
        if tuple(int(v) for v in out.shape) != expected:
            raise RuntimeError(
                "_nnpack_spatial_convolution.out(): expected out to have shape "
                "%s, but got %s" % (expected, tuple(int(v) for v in out.shape))
            )
        if out.dtype != torch.float32:
            raise RuntimeError(
                "_nnpack_spatial_convolution.out(): expected out to be float32, "
                "got %s" % str(out.dtype).split(".")[-1]
            )
        result = _forward(shape, input, weight, bias)
        if out.is_cuda:
            out.copy_(result if result.is_cuda else result.to(out.device))
        else:
            out.copy_(result if not result.is_cuda else _to_cpu(result))
        return out

    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return _ConvFunction.apply(input, weight, bias, shape)

    result = _forward(shape, input, weight, bias)
    if input.is_cuda:
        return result
    return _to_cpu(result)
