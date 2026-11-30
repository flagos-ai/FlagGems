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

"""Implementation of aten::_nnpack_spatial_convolution.

The backward kernels accumulate with rank-2 FMA outer products and zero masked
out-of-bounds lanes explicitly with ``tl.where``. Forward, host validation and
the autograd Function are reused from the generic implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.nnpack_spatial_convolution import _forward, _p2, _to_dev, _validate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# backward: gradient wrt the weight (reduction over (n, oh, ow))
# ---------------------------------------------------------------------------
@triton.jit
def _conv_bwd_w_kernel(
    g_ptr,
    x_ptr,
    dw_ptr,
    N,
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
    KH,
    KW,
    sgn,
    sgc,
    sgh,
    sgw,
    sxn,
    sxc,
    sxh,
    sxw,
    BLOCK_OC: tl.constexpr,
    BLOCK_IC: tl.constexpr,
):
    kh = tl.program_id(0)
    kw = tl.program_id(1)

    nspatial = N * OH * OW

    oc = tl.arange(0, BLOCK_OC)
    ic = tl.arange(0, BLOCK_IC)
    oc_valid = oc < OC
    ic_valid = ic < IC
    acc = tl.zeros((BLOCK_OC, BLOCK_IC), dtype=tl.float32)
    # Rank-2 FMA outer-product accumulation over spatial positions (one program
    # per (kh, kw)), matching the forward kernel's rank-2 formulation.
    for sp in range(0, nspatial):
        n = sp // (OH * OW)
        rem = sp - n * (OH * OW)
        oh = rem // OW
        ow = rem - oh * OW
        ih = oh * SH - PH + kh
        iw = ow * SW - PW + kw
        valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        ih_c = tl.where(valid, ih, 0)
        iw_c = tl.where(valid, iw, 0)
        gcol = tl.load(
            g_ptr + n * sgn + oc * sgc + (oh * sgh + ow * sgw),
            mask=oc_valid,
            other=0.0,
        )
        xcol = tl.load(
            x_ptr + n * sxn + ic * sxc + (ih_c * sxh + iw_c * sxw),
            mask=ic_valid,
            other=0.0,
        )
        acc += (gcol[:, None] * xcol[None, :]) * valid.to(tl.float32)

    tl.store(
        dw_ptr
        + oc[:, None] * (IC * KH * KW)
        + ic[None, :] * (KH * KW)
        + (kh * KW + kw),
        acc,
        mask=oc_valid[:, None] & ic_valid[None, :],
    )


# ---------------------------------------------------------------------------
# backward: gradient wrt the input (transposed conv over OC)
# ---------------------------------------------------------------------------
@triton.jit
def _conv_bwd_x_kernel(
    g_ptr,
    w_ptr,
    dx_ptr,
    N,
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
    sdn,
    sdc,
    sdh,
    sdw,
    BLOCK_W: tl.constexpr,
    BLOCK_IC: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid_w = tl.program_id(0)
    ih = tl.program_id(1)
    pid_n = tl.program_id(2)
    col = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    col_valid = col < W
    ic = tl.arange(0, BLOCK_IC)
    ic_valid = ic < IC
    acc = tl.zeros((BLOCK_W, BLOCK_IC), dtype=tl.float32)
    g_n = g_ptr + pid_n * sgn
    # dx[col, ic] = sum_oc g[oc, col] * w[oc, ic] per (kh, kw), accumulated as a
    # rank-2 outer product; masked/OOB lanes are zeroed with tl.where.
    for kh_i in tl.static_range(0, KH):
        num = ih + PH - kh_i
        oh = num // SH
        ok_h = (num >= 0) & (num - oh * SH == 0) & (oh < OH)
        oh_c = tl.where(ok_h, oh, 0)
        for kw_i in tl.static_range(0, KW):
            numw = col + PW - kw_i
            ow = numw // SW
            ok_w = col_valid & (numw >= 0) & (numw - ow * SW == 0) & (ow < OW)
            m = ok_h & ok_w
            ow_c = tl.where(ok_w, ow, 0)
            for oc_i in range(0, OC):
                gvr = tl.load(
                    g_n + oc_i * sgc + (oh_c * sgh + ow_c * sgw), mask=m, other=0.0
                )
                gvr = tl.where(m, gvr, 0.0)
                wvr = tl.load(
                    w_ptr + oc_i * swo + ic * swc + (kh_i * swh + kw_i * sww),
                    mask=ic_valid,
                    other=0.0,
                )
                acc += gvr[:, None] * wvr[None, :]
    tl.store(
        dx_ptr + pid_n * sdn + ic[None, :] * sdc + (ih * sdh + col * sdw)[:, None],
        acc,
        mask=col_valid[:, None] & ic_valid[None, :],
    )


# ---------------------------------------------------------------------------
# backward: gradient wrt the bias (reduction over (n, oh, ow)), single program
# ---------------------------------------------------------------------------
@triton.jit
def _conv_bwd_b_kernel(
    g_ptr,
    db_ptr,
    N,
    OC,
    OH,
    OW,
    sgn,
    sgc,
    sgh,
    sgw,
    BLOCK_SP: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    nspatial = N * OH * OW
    oc = tl.arange(0, BLOCK_OC)
    oc_valid = oc < OC
    offs = tl.arange(0, BLOCK_SP)
    acc = tl.zeros((BLOCK_OC,), dtype=tl.float32)
    s = 0
    while s < nspatial:
        sp = s + offs
        spm = sp < nspatial
        # Clamp padding lanes to a valid index so the load never addresses out
        # of bounds; they are zeroed explicitly below.
        sp_c = tl.where(spm, sp, 0)
        n = sp_c // (OH * OW)
        rem = sp_c - n * (OH * OW)
        oh = rem // OW
        ow = rem - oh * OW
        gv = tl.load(
            g_ptr + n * sgn + oc[:, None] * sgc + (oh * sgh + ow * sgw)[None, :],
            mask=oc_valid[:, None],
            other=0.0,
        )
        # Zero masked padding lanes explicitly.
        gv = tl.where(spm[None, :], gv, 0.0)
        acc += tl.sum(gv, axis=1)
        s += BLOCK_SP
    tl.atomic_add(db_ptr + oc, acc, mask=oc_valid)


def _backward(shape, input, weight, grad_out):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    x = _to_dev(input)
    wt = _to_dev(weight)
    g = _to_dev(grad_out)
    dx = torch.zeros((batch, ic, h, w), dtype=torch.float32, device=x.device)
    dw = torch.zeros((oc, ic, kh, kw), dtype=torch.float32, device=x.device)
    db = torch.zeros((oc,), dtype=torch.float32, device=x.device)

    if dx.numel() > 0:
        block_ic = max(16, _p2(ic))
        block_w = max(16, min(64, _p2(w)))
        grid = (triton.cdiv(w, block_w), h, batch)
        _conv_bwd_x_kernel[grid](
            g,
            wt,
            dx,
            batch,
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
            wt.stride(0),
            wt.stride(1),
            wt.stride(2),
            wt.stride(3),
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            dx.stride(3),
            BLOCK_W=block_w,
            BLOCK_IC=block_ic,
            BLOCK_OC=max(16, _p2(oc)),
            KH=kh,
            KW=kw,
            num_warps=4,
        )
    if dw.numel() > 0:
        _conv_bwd_w_kernel[(kh, kw)](
            g,
            x,
            dw,
            batch,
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
            kh,
            kw,
            g.stride(0),
            g.stride(1),
            g.stride(2),
            g.stride(3),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            BLOCK_OC=max(16, _p2(oc)),
            BLOCK_IC=max(16, _p2(ic)),
            num_warps=4,
        )
    if db.numel() > 0:
        _conv_bwd_b_kernel[(1,)](
            g,
            db,
            batch,
            oc,
            oh,
            ow,
            g.stride(0),
            g.stride(1),
            g.stride(2),
            g.stride(3),
            BLOCK_SP=64,
            BLOCK_OC=max(16, _p2(oc)),
            num_warps=4,
        )
    return dx, dw, db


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
        return out if input.is_cuda else out.to(input.device)

    @staticmethod
    def backward(ctx, grad_out):
        input, weight = ctx.saved_tensors
        dx, dw, db = _backward(ctx.shape, input, weight, grad_out)
        dx = dx.to(ctx.input_device)
        dw = dw.to(ctx.weight_device)
        if not ctx.has_bias:
            return dx, dw, None, None
        return dx, dw, db.to(ctx.bias_device), None


def nnpack_spatial_convolution(input, weight, bias, padding, stride=[1, 1], **kwargs):
    """aten::_nnpack_spatial_convolution(input, weight, bias, padding, stride=[1, 1])."""
    logger.debug("GEMS NNPACK_SPATIAL_CONVOLUTION")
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
        out.copy_(result if out.is_cuda else result.to(out.device))
        return out

    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return _ConvFunction.apply(input, weight, bias, shape)

    result = _forward(shape, input, weight, bias)
    if input.is_cuda:
        return result
    return result.to(input.device)
