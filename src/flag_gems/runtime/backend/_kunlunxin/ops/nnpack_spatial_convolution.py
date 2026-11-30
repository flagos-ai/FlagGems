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

Every load in this file addresses the tensor through clamped coordinates and
zeroes its out-of-bounds lanes explicitly with ``tl.where``, so no kernel here
relies on a load's ``other`` fill under an arbitrary per-element mask. Only
affine ``i < N`` masks (which lower to a suffix length) are passed to a load.
The backward kernels additionally accumulate with rank-2 FMA outer products.
Host validation and the autograd Function are reused from the generic
implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.nnpack_spatial_convolution import _p2, _to_dev, _validate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# forward: compensated fp32 cross-correlation over one output row tile
# ---------------------------------------------------------------------------
@triton.jit
def _conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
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
    sxn,
    sxc,
    sxh,
    sxw,
    swo,
    swc,
    swh,
    sww,
    son,
    soc,
    soh,
    sow,
    HAS_BIAS: tl.constexpr,
    COMPENSATE: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_nh = tl.program_id(2)
    pid_n = pid_nh // OH
    oh = pid_nh - pid_n * OH

    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    ow_valid = ow < OW
    oc = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    oc_valid = oc < OC
    oc_c = tl.minimum(oc, OC - 1)

    # s holds the running sum, c the Neumaier correction.
    s = tl.zeros((BLOCK_W, BLOCK_OC), dtype=tl.float32)
    c = tl.zeros((BLOCK_W, BLOCK_OC), dtype=tl.float32)

    x_n = x_ptr + pid_n * sxn
    w_oc = w_ptr + oc_c * swo

    for ic_i in range(0, IC):
        for kh_i in tl.static_range(0, KH):
            ih = oh * SH - PH + kh_i
            ih_c = tl.minimum(tl.maximum(ih, 0), H - 1)
            for kw_i in tl.static_range(0, KW):
                iw = ow * SW - PW + kw_i
                m = ow_valid & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                # The padding lanes carry a genuinely per-element predicate, so
                # they are zeroed with tl.where rather than the load's `other`:
                # clamping the coordinates keeps every address inside the
                # tensor, which lets the load run unmasked.
                iw_c = tl.minimum(tl.maximum(iw, 0), W - 1)
                xv = tl.load(x_n + ic_i * sxc + ih_c * sxh + iw_c * sxw)
                xv = tl.where(m, xv, 0.0)
                wv = tl.load(w_oc + ic_i * swc + (kh_i * swh + kw_i * sww))
                wv = tl.where(oc_valid, wv, 0.0)
                v = xv[:, None] * wv[None, :]
                t = s + v
                if COMPENSATE:
                    # Neumaier step: capture the rounding error of this addition
                    # that the running sum does not recover.
                    cc = tl.where(tl.abs(s) >= tl.abs(v), (s - t) + v, (v - t) + s)
                    c += cc
                s = t

    acc = s + c if COMPENSATE else s
    if HAS_BIAS:
        bv = tl.load(b_ptr + oc_c)
        acc += tl.where(oc_valid, bv, 0.0)[None, :]

    # Element offsets are int64: the 1x1x32768x32768 timed workload exceeds the
    # int32 element index range.
    optr = (
        o_ptr
        + pid_n.to(tl.int64) * son
        + (oh * soh + ow * sow).to(tl.int64)[:, None]
        + oc.to(tl.int64)[None, :] * soc
    )
    tl.store(optr, acc, mask=ow_valid[:, None] & oc_valid[None, :])


@triton.jit
def _conv_fwd_channel_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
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
    sxn,
    sxc,
    sxh,
    sxw,
    swo,
    swc,
    swh,
    sww,
    son,
    soc,
    soh,
    sow,
    HAS_BIAS: tl.constexpr,
    COMPENSATE: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NUM_W_TILES: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    pid_oc_w = tl.program_id(0)
    pid_nh = tl.program_id(1)
    pid_oc = pid_oc_w // NUM_W_TILES
    pid_w = pid_oc_w - pid_oc * NUM_W_TILES
    oc = pid_oc
    pid_n = pid_nh // OH
    oh = pid_nh - pid_n * OH

    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    ow_valid = ow < OW
    s = tl.zeros((BLOCK_W,), dtype=tl.float32)
    c = tl.zeros((BLOCK_W,), dtype=tl.float32)

    x_n = x_ptr + pid_n * sxn
    w_oc = w_ptr + oc * swo
    for ic_i in range(0, IC):
        for kh_i in tl.static_range(0, KH):
            ih = oh * SH - PH + kh_i
            ih_c = tl.minimum(tl.maximum(ih, 0), H - 1)
            for kw_i in tl.static_range(0, KW):
                iw = ow * SW - PW + kw_i
                m = ow_valid & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                iw_c = tl.minimum(tl.maximum(iw, 0), W - 1)
                xv = tl.load(x_n + ic_i * sxc + ih_c * sxh + iw_c * sxw)
                xv = tl.where(m, xv, 0.0)
                wv = tl.load(w_oc + ic_i * swc + (kh_i * swh + kw_i * sww))
                v = xv * wv
                t = s + v
                if COMPENSATE:
                    cc = tl.where(tl.abs(s) >= tl.abs(v), (s - t) + v, (v - t) + s)
                    c += cc
                s = t

    acc = s + c if COMPENSATE else s
    if HAS_BIAS:
        acc += tl.load(b_ptr + oc)

    optr = (
        o_ptr
        + pid_n.to(tl.int64) * son
        + (oh * soh + ow * sow).to(tl.int64)
        + oc.to(tl.int64) * soc
    )
    tl.store(optr, acc, mask=ow_valid)


def _forward(shape, input, weight, bias):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    x = _to_dev(input)
    wt = _to_dev(weight)
    bdev = _to_dev(bias)
    out = torch.empty((batch, oc, oh, ow), dtype=torch.float32, device=x.device)
    if out.numel() == 0:
        return out

    # A program's tile stays inside one output row, so BLOCK_W never exceeds OW
    # and no store straddles a row boundary.
    if ow >= 64:
        block_w = 64
    else:
        block_w = max(8, min(32, _p2(ow)))
    block_oc = min(32, _p2(oc))
    num_warps = 8 if (ow >= 64 and ic * kh * kw > 1) else 4

    # The XPU compiler's older channel-tile lowering is unreliable for wide
    # output-channel tensors. Use a genuinely one-dimensional kernel for this
    # path so channel indexing never participates in a broadcast or 2-D store.
    if oc > 32:
        num_w_tiles = triton.cdiv(ow, block_w)
        grid = (num_w_tiles * oc, batch * oh)
        _conv_fwd_channel_kernel[grid](
            x,
            wt,
            bdev if bdev is not None else wt,
            out,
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
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            wt.stride(0),
            wt.stride(1),
            wt.stride(2),
            wt.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            HAS_BIAS=(bdev is not None),
            COMPENSATE=(sh == 1 and sw == 1 and ic * kh * kw > 1),
            BLOCK_W=block_w,
            NUM_W_TILES=num_w_tiles,
            KH=kh,
            KW=kw,
            num_warps=num_warps,
        )
        return out

    grid = (triton.cdiv(ow, block_w), triton.cdiv(oc, block_oc), batch * oh)
    _conv_fwd_kernel[grid](
        x,
        wt,
        bdev if bdev is not None else wt,
        out,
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
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        wt.stride(0),
        wt.stride(1),
        wt.stride(2),
        wt.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        HAS_BIAS=(bdev is not None),
        COMPENSATE=(sh == 1 and sw == 1 and ic * kh * kw > 1),
        BLOCK_W=block_w,
        BLOCK_OC=block_oc,
        KH=kh,
        KW=kw,
        num_warps=num_warps,
    )
    return out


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
    SINGLE_OC: tl.constexpr,
    SPLITS: tl.constexpr,
):
    kh = tl.program_id(0)
    kw = tl.program_id(1)
    nspatial = N * OH * OW
    if SPLITS == 1:
        split = 0
        start = 0
        stop = nspatial
    else:
        # Give the first remainder splits one extra position each.
        split = tl.program_id(2)
        chunk = nspatial // SPLITS
        remainder = nspatial % SPLITS
        start = split * chunk + tl.minimum(split, remainder)
        stop = start + chunk + (split < remainder).to(tl.int32)

    oc = tl.arange(0, BLOCK_OC)
    ic = tl.arange(0, BLOCK_IC)
    oc_valid = oc < OC
    ic_valid = ic < IC
    acc = tl.zeros((BLOCK_OC, BLOCK_IC), dtype=tl.float32)
    if SINGLE_OC:
        # A single output channel makes the clamped oc_c gather degenerate and
        # trips the XPU Legalize pass; load grad_out as a scalar instead.  The
        # flag is constexpr so the two formulations never coexist in one IR
        # region (a runtime branch here also fails to lower).
        for sp in range(start, stop):
            n = sp // (OH * OW)
            rem = sp - n * (OH * OW)
            oh = rem // OW
            ow = rem - oh * OW
            ih = oh * SH - PH + kh
            iw = ow * SW - PW + kw
            valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            ih_c = tl.where(valid, ih, 0)
            iw_c = tl.where(valid, iw, 0)
            gv = tl.load(g_ptr + n * sgn + (oh * sgh + ow * sgw))
            xcol = tl.load(
                x_ptr + n * sxn + ic * sxc + (ih_c * sxh + iw_c * sxw),
                mask=ic_valid,
                other=0.0,
            )
            row = gv * valid.to(tl.float32) * xcol
            acc += row[None, :]
    else:
        oc_c = tl.minimum(oc, OC - 1)
        ic_c = tl.minimum(ic, IC - 1)
        # Each (kh, kw, split) computes one rank-2 partial outer product.
        for sp in range(start, stop):
            n = sp // (OH * OW)
            rem = sp - n * (OH * OW)
            oh = rem // OW
            ow = rem - oh * OW
            ih = oh * SH - PH + kh
            iw = ow * SW - PW + kw
            valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            ih_c = tl.where(valid, ih, 0)
            iw_c = tl.where(valid, iw, 0)
            gcol = tl.load(g_ptr + n * sgn + oc_c * sgc + (oh * sgh + ow * sgw))
            gcol = tl.where(oc_valid, gcol, 0.0)
            xcol = tl.load(x_ptr + n * sxn + ic_c * sxc + (ih_c * sxh + iw_c * sxw))
            xcol = tl.where(ic_valid, xcol, 0.0)
            acc += (gcol[:, None] * xcol[None, :]) * valid.to(tl.float32)

    weight = oc[:, None] * (IC * KH * KW) + ic[None, :] * (KH * KW) + (kh * KW + kw)
    tl.store(
        dw_ptr + weight * SPLITS + split,
        acc,
        mask=oc_valid[:, None] & ic_valid[None, :],
    )


@triton.jit
def _conv_bwd_w_reduce_kernel(partials, dw, SPLITS: tl.constexpr):
    weight = tl.program_id(0)
    offsets = weight * SPLITS + tl.arange(0, SPLITS)
    tl.store(dw + weight, tl.sum(tl.load(partials + offsets), axis=0))


def _weight_grad(shape, x, g, dw):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    # Aim for at most 256 serial additions per partial. Short reductions
    # write dw directly to avoid the extra allocation and kernel launch.
    nspatial = batch * oh * ow
    splits = 1
    if nspatial > 512:
        # Keep the rank-1 reduction width a power of two and the workspace
        # within 16 MiB, even for large channel counts.
        workspace_elems = (16 * 1024 * 1024) // dw.element_size()
        max_splits = max(1, workspace_elems // _p2(dw.numel()))
        splits = min(4096, max_splits, _p2(triton.cdiv(nspatial, 256)))
    partials = dw
    if splits > 1:
        partials = torch.empty((dw.numel(), splits), dtype=dw.dtype, device=dw.device)
    _conv_bwd_w_kernel[(kh, kw, splits)](
        g,
        x,
        partials,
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
        *g.stride(),
        *x.stride(),
        BLOCK_OC=max(16, _p2(oc)),
        BLOCK_IC=max(16, _p2(ic)),
        SINGLE_OC=(oc == 1),
        SPLITS=splits,
        num_warps=4,
    )
    if splits > 1:
        _conv_bwd_w_reduce_kernel[(dw.numel(),)](partials, dw, SPLITS=splits)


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
    ic_c = tl.minimum(ic, IC - 1)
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
                # Clamped coordinates keep the address in range so the load
                # needs no per-element mask; the invalid lanes are zeroed below.
                gvr = tl.load(g_n + oc_i * sgc + (oh_c * sgh + ow_c * sgw))
                gvr = tl.where(m, gvr, 0.0)
                wvr = tl.load(
                    w_ptr + oc_i * swo + ic_c * swc + (kh_i * swh + kw_i * sww)
                )
                wvr = tl.where(ic_valid, wvr, 0.0)
                acc += gvr[:, None] * wvr[None, :]
    tl.store(
        dx_ptr + pid_n * sdn + ic[None, :] * sdc + (ih * sdh + col * sdw)[:, None],
        acc,
        mask=col_valid[:, None] & ic_valid[None, :],
    )


# ---------------------------------------------------------------------------
# backward: gradient wrt the bias, one program per output channel
# ---------------------------------------------------------------------------
@triton.jit
def _conv_bwd_b_kernel(
    g_ptr,
    db_ptr,
    N,
    SPATIAL,
    sgn,
    sgc,
    BLOCK_SP: tl.constexpr,
):
    oc = tl.program_id(0)
    # _to_dev makes each (n, oc) plane contiguous. Decode the batch once
    # per tile, so the load only needs an affine mask at the plane tail.
    tiles = tl.cdiv(SPATIAL, BLOCK_SP)
    offs = tl.arange(0, BLOCK_SP)
    # A single rank-1 loop avoids nested loop slicing in XPU UnrollControl.
    # Reduce only after the loop to keep the accumulator layout unchanged.
    acc = tl.zeros((BLOCK_SP,), dtype=tl.float32)
    for tile in range(N * tiles):
        n = tile // tiles
        sp = (tile - n * tiles) * BLOCK_SP + offs
        acc += tl.load(g_ptr + n * sgn + oc * sgc + sp, mask=sp < SPATIAL, other=0.0)
    tl.store(db_ptr + oc, tl.sum(acc, axis=0))


def _backward(shape, input, weight, grad_out):
    batch, ic, h, w, oc, kh, kw, oh, ow, ph, pw, sh, sw = shape
    x = _to_dev(input)
    wt = _to_dev(weight)
    g = _to_dev(grad_out)
    dx = torch.zeros((batch, ic, h, w), dtype=torch.float32, device=x.device)
    dw = torch.zeros((oc, ic, kh, kw), dtype=torch.float32, device=x.device)
    db = torch.empty((oc,), dtype=torch.float32, device=x.device)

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
        _weight_grad(shape, x, g, dw)
    if db.numel() > 0:
        _conv_bwd_b_kernel[(oc,)](
            g,
            db,
            batch,
            oh * ow,
            g.stride(0),
            g.stride(1),
            BLOCK_SP=64,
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
    logger.debug("GEMS_KUNLUNXIN NNPACK_SPATIAL_CONVOLUTION")
    out = kwargs.pop("out", None)
    if kwargs:
        raise TypeError(
            "_nnpack_spatial_convolution() got unexpected keyword arguments %s"
            % sorted(kwargs)
        )
    shape = _validate(input, weight, bias, padding, stride)
    if shape[1] == 0:
        raise RuntimeError(
            "_nnpack_spatial_convolution(): input has zero input channels"
        )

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

    if torch.is_grad_enabled() and (
        input.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return _ConvFunction.apply(input, weight, bias, shape)

    result = _forward(shape, input, weight, bias)
    if input.is_cuda:
        return result
    return result.to(input.device)
