# Copyright 2026, The FlagOS Contributors.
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
"""Kunlunxin (XPU) implementation of ``multilabel_margin_loss``.

The generic module builds a two-dimensional ``[BLOCK_J, BLOCK_C]`` broadcast
tile and reduces it on both axes.  The XPU backend rejects that lowering
(``TritonXPUCoreTiling``/``Legalize`` failures), so this module keeps every
tensor 1D:

* ``_prep_*``: find the active target prefix length, materialise ``y[j] =
  1 - x[target[j]]`` and the class id list into padded row buffers, and record
  per-row prefix lengths.
* ``_pair_kernel``: one program per (row, class tile) accumulates the hinge
  sum over all classes, then multiplies by a non-target mask built from the
  class ids in the same loop.
* ``_reduce_*``: fold the class-tile partials into the requested reduction.
* backward kernels compute the multiplicity, the non-target count and the
  target-side count in separate vectorised passes, then combine them.

The forward hinge is evaluated in fp32 (the XPU native reference widens the
expression to float before accumulating, so 1 - x[target] + x[d] is not rounded
to the input type per operation), while the backward hinge masks use bit-level
round-to-nearest-even to the input element type (since XPU casts are not
reliable for bf16); both accumulate in fp32.
"""

import logging
import sys

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

_REDUCE_ROWS_BLOCK = 128
_PREP_LOOP_BLOCK = 1024
_BACK_PREP_BLOCK = 128
_BACK_BJ = 8


@triton.jit
def _rne_in(x_f32, DT: tl.constexpr):
    """Round an fp32 value to the input element type (RNE) and back to fp32."""
    if DT == 0:
        return x_f32
    elif DT == 1:
        u = x_f32.to(tl.uint32, bitcast=True)
        r = u + 0x00000FFF + ((u >> 13) & 1)
        return (r & 0xFFFFE000).to(tl.float32, bitcast=True)
    else:
        u = x_f32.to(tl.uint32, bitcast=True)
        r = u + 0x00007FFF + ((u >> 16) & 1)
        return (r & 0xFFFF0000).to(tl.float32, bitcast=True)


# ---------------------------------------------------------------------------
# forward kernels
# ---------------------------------------------------------------------------
@libentry()
@triton.jit(do_not_specialize=["C", "tpad"])
def _prep_single_kernel(
    x_ptr,
    t_ptr,
    ybuf_ptr,
    idbuf_ptr,
    stop_ptr,
    C,
    tpad,
    trs,
    tcs,
    srs,
    scs,
    DT: tl.constexpr,
    BS: tl.constexpr,
):
    """Single-chunk prep for C <= BS: scan prefix length, y and class ids."""
    row = tl.program_id(0)
    ar = tl.arange(0, BS)
    mt = ar < C
    safe_ar = tl.where(mt, ar, 0)
    tb = tl.load(t_ptr + row * trs + safe_ar * tcs)
    tb = tl.where(mt, tb, -1)
    stop = tl.min(tl.where(mt & (tb < 0), ar, C), axis=0)
    tl.store(stop_ptr + row, stop)
    valid = mt & (ar < stop) & (tb >= 0) & (tb < C)
    safe = tl.where(valid, tb.to(tl.int32), 0)
    xv = tl.load(x_ptr + row * srs + safe * scs, mask=valid, other=0.0).to(tl.float32)
    y = _rne_in(1.0 - xv, DT)
    idv = tl.where(valid, safe, -1)
    tl.store(ybuf_ptr + row * tpad + ar, y)
    tl.store(idbuf_ptr + row * tpad + ar, idv)


@libentry()
@triton.jit(do_not_specialize=["C", "tpad"])
def _prep_loop_kernel(
    x_ptr,
    t_ptr,
    ybuf_ptr,
    idbuf_ptr,
    stop_ptr,
    C,
    tpad,
    trs,
    tcs,
    srs,
    scs,
    DT: tl.constexpr,
    BS: tl.constexpr,
):
    """Chunked prep for wide rows (C > BS)."""
    row = tl.program_id(0)
    ar = tl.arange(0, BS)
    best = tl.full([BS], C, dtype=tl.int32)
    for t0 in range(0, C, BS):
        ot = t0 + ar
        mt = ot < C
        safe_ot = tl.where(mt, ot, 0)
        tb = tl.load(t_ptr + row * trs + safe_ot * tcs)
        tb = tl.where(mt, tb, -1)
        best = tl.minimum(best, tl.where(mt & (tb < 0), ot, C))
    stop = tl.min(best, axis=0)
    tl.store(stop_ptr + row, stop)
    for t0 in range(0, stop, BS):
        ot = t0 + ar
        mt = ot < C
        act = mt & (ot < stop)
        safe_ot = tl.where(mt, ot, 0)
        tb = tl.load(t_ptr + row * trs + safe_ot * tcs)
        tb = tl.where(mt, tb, -1)
        valid = act & (tb >= 0) & (tb < C)
        safe = tl.where(valid, tb.to(tl.int32), 0)
        xv = tl.load(x_ptr + row * srs + safe * scs, mask=valid, other=0.0).to(
            tl.float32
        )
        y = _rne_in(1.0 - xv, DT)
        idv = tl.where(valid, safe, -1)
        tl.store(ybuf_ptr + row * tpad + ot, y)
        tl.store(idbuf_ptr + row * tpad + ot, idv)


@libentry()
@triton.jit(do_not_specialize=["C", "n_ct", "tpad"])
def _pair_kernel(
    x_ptr,
    ybuf_ptr,
    idbuf_ptr,
    stop_ptr,
    part_ptr,
    C,
    n_ct,
    tpad,
    srs,
    scs,
    DT: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % n_ct
    row = pid // n_ct
    offs = tile * BC + tl.arange(0, BC)
    cm = offs < C
    safe_offs = tl.where(cm, offs, 0)
    xd = tl.load(x_ptr + row * srs + safe_offs * scs).to(tl.float32)
    xd = tl.where(cm, xd, 0.0)
    stop = tl.load(stop_ptr + row).to(tl.int32)
    ntf = tl.where(cm, 1.0, 0.0)
    acc = tl.zeros([BC], dtype=tl.float32)
    for j in range(0, stop):
        y = tl.load(ybuf_ptr + row * tpad + j)
        idj = tl.load(idbuf_ptr + row * tpad + j)
        marg = _rne_in(y + xd, DT)
        validj = idj >= 0
        acc += tl.where(validj & (marg > 0.0), marg, 0.0)
        ntf = ntf * tl.where(offs == idj, 0.0, 1.0)
    acc = tl.where(ntf > 0.0, acc, 0.0)
    s = tl.sum(acc, axis=0)
    tl.store(part_ptr + row * n_ct + tile, s)


@libentry()
@triton.jit(do_not_specialize=["rows", "n_ct", "C"])
def _reduce_rows_kernel(
    part_ptr,
    out_ptr,
    rows,
    n_ct,
    C,
    EXACT: tl.constexpr,
    BC: tl.constexpr,
):
    p = tl.program_id(0)
    rowoffs = p * BC + tl.arange(0, BC)
    rm = rowoffs < rows
    res = tl.zeros([BC], dtype=tl.float32)
    for t in range(0, n_ct):
        safe_r = tl.where(rm, rowoffs, 0)
        v = tl.load(part_ptr + safe_r * n_ct + t)
        res += tl.where(rm, v, 0.0)
    res = res / C
    if EXACT:
        safe_r = tl.where(rm, rowoffs, 0)
        tl.store(
            out_ptr + safe_r,
            res.to(out_ptr.dtype.element_ty),
            mask=rm,
        )
    else:
        tl.store(out_ptr + rowoffs, res.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["rows", "n_ct", "C"])
def _reduce_scalar_kernel(
    part_ptr,
    out_ptr,
    rows,
    n_ct,
    C,
    MEAN: tl.constexpr,
    BC: tl.constexpr,
):
    rowoffs = tl.arange(0, BC)
    rm = rowoffs < rows
    res = tl.zeros([BC], dtype=tl.float32)
    safe_r = tl.where(rm, rowoffs, 0)
    for t in range(0, n_ct):
        v = tl.load(part_ptr + safe_r * n_ct + t)
        res += tl.where(rm, v, 0.0)
    total = tl.sum(res, axis=0) / C
    if MEAN:
        total = total / rows
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["rows", "n_ct"])
def _rows_f32_kernel(
    part_ptr,
    rowbuf_ptr,
    rows,
    n_ct,
    BC: tl.constexpr,
):
    p = tl.program_id(0)
    rowoffs = p * BC + tl.arange(0, BC)
    rm = rowoffs < rows
    res = tl.zeros([BC], dtype=tl.float32)
    safe_r = tl.where(rm, rowoffs, 0)
    for t in range(0, n_ct):
        v = tl.load(part_ptr + safe_r * n_ct + t)
        res += tl.where(rm, v, 0.0)
    tl.store(rowbuf_ptr + rowoffs, res)


@libentry()
@triton.jit(do_not_specialize=["rows"])
def _sum_rows_kernel(
    rowbuf_ptr,
    out_ptr,
    rows,
    C,
    MEAN: tl.constexpr,
    BC: tl.constexpr,
):
    acc = tl.zeros([BC], dtype=tl.float32)
    for r0 in range(0, rows, BC):
        ro = r0 + tl.arange(0, BC)
        rm = ro < rows
        safe_r = tl.where(rm, ro, 0)
        v = tl.load(rowbuf_ptr + safe_r)
        acc += tl.where(rm, v, 0.0)
    total = tl.sum(acc, axis=0) / C
    if MEAN:
        total = total / rows
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# backward kernels
# ---------------------------------------------------------------------------
@libentry()
@triton.jit(do_not_specialize=["C", "Cpad", "n_ct"])
def _grad_mult_kernel(
    idbuf_ptr,
    stop_ptr,
    out_ptr,
    C,
    Cpad,
    n_ct,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % n_ct
    row = pid // n_ct
    offs = tile * BC + tl.arange(0, BC)
    stop = tl.load(stop_ptr + row).to(tl.int32)
    mult = tl.zeros([BC], dtype=tl.float32)
    for j in range(0, stop):
        idj = tl.load(idbuf_ptr + row * Cpad + j)
        mult += tl.where(offs == idj, 1.0, 0.0)
    s = tl.sum(mult, axis=0)
    mult = mult + s * 0.0
    tl.store(out_ptr + row * Cpad + offs, mult)


@libentry()
@triton.jit(do_not_specialize=["C", "Cpad", "n_ct"])
def _grad_cntn_kernel(
    x_ptr,
    ybuf_ptr,
    idbuf_ptr,
    stop_ptr,
    out_ptr,
    C,
    Cpad,
    n_ct,
    srs,
    scs,
    DT: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % n_ct
    row = pid // n_ct
    offs = tile * BC + tl.arange(0, BC)
    cm = offs < C
    safe_offs = tl.where(cm, offs, 0)
    xd = tl.load(x_ptr + row * srs + safe_offs * scs).to(tl.float32)
    xd = tl.where(cm, xd, 0.0)
    stop = tl.load(stop_ptr + row).to(tl.int32)
    cnt = tl.zeros([BC], dtype=tl.float32)
    for j in range(0, stop):
        idj = tl.load(idbuf_ptr + row * Cpad + j)
        y = tl.load(ybuf_ptr + row * Cpad + j)
        marg = _rne_in(y + xd, DT)
        validj = idj >= 0
        cnt += tl.where(validj & (marg > 0.0), 1.0, 0.0)
    s = tl.sum(cnt, axis=0)
    cnt = cnt + s * 0.0
    tl.store(out_ptr + row * Cpad + offs, cnt)


@libentry()
@triton.jit(do_not_specialize=["C", "Cpad", "n_ct"])
def _grad_cntt_kernel(
    x_ptr,
    mult_ptr,
    out_ptr,
    C,
    Cpad,
    n_ct,
    srs,
    scs,
    DT: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % n_ct
    row = pid // n_ct
    offs = tile * BC + tl.arange(0, BC)
    cm = offs < C
    safe_offs = tl.where(cm, offs, 0)
    xd = tl.load(x_ptr + row * srs + safe_offs * scs).to(tl.float32)
    xd = tl.where(cm, xd, 0.0)
    xc = _rne_in(1.0 - xd, DT)
    cnt = tl.zeros([BC], dtype=tl.float32)
    for k in range(0, C):
        xk = tl.load(x_ptr + row * srs + k * scs).to(tl.float32)
        mk = tl.load(mult_ptr + row * Cpad + k)
        v = _rne_in(xc + xk, DT)
        cnt += tl.where((mk <= 0.0) & (v > 0.0), 1.0, 0.0)
    s = tl.sum(cnt, axis=0)
    cnt = cnt + s * 0.0
    tl.store(out_ptr + row * Cpad + offs, cnt)


@libentry()
@triton.jit(do_not_specialize=["C", "Cpad", "n_ct", "n_mean", "gos"])
def _grad_combine_kernel(
    mult_ptr,
    cntn_ptr,
    cntt_ptr,
    go_ptr,
    g_ptr,
    C,
    Cpad,
    n_ct,
    n_mean,
    gos,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid % n_ct
    row = pid // n_ct
    offs = tile * BC + tl.arange(0, BC)
    cm = offs < C
    mult = tl.load(mult_ptr + row * Cpad + offs)
    cn = tl.load(cntn_ptr + row * Cpad + offs)
    ct = tl.load(cntt_ptr + row * Cpad + offs)
    factor = tl.load(go_ptr + row * gos).to(tl.float32)
    scale = 1.0 / (C.to(tl.float32) * n_mean.to(tl.float32))
    g = tl.where(mult > 0.0, -mult * ct, cn) * (scale * factor)
    safe_offs = tl.where(cm, offs, 0)
    tl.store(g_ptr + row * C + safe_offs, g.to(g_ptr.dtype.element_ty), mask=cm)


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------
def _strides2d(t):
    if t.dim() == 0:
        return 1, 1
    if t.dim() == 1:
        return 0, t.stride(0)
    return t.stride(0), t.stride(1)


def _row_col(t):
    if t.dim() == 0:
        return 1, 1
    if t.dim() == 1:
        return 1, int(t.shape[0])
    return int(t.shape[0]), int(t.shape[1])


def _result_shape(rows, reduction, rank_leq_1):
    if rows == 0:
        return (0,)
    if reduction == 0 and not rank_leq_1:
        return (rows,)
    return ()


def _dtype_code(dtype):
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    return 0


def _block_c(C):
    p = triton.next_power_of_2(C)
    if p < 128:
        return 128
    if p > 1024:
        return 1024
    return p


def _prep_block(C):
    bs = triton.next_power_of_2(C)
    if bs == 256:
        bs = 512
    return bs


def _launch_forward(x, target, reduction, dest, exact):
    rows, C = _row_col(x)
    srs, scs = _strides2d(x)
    trs, tcs = _strides2d(target)
    bc = _block_c(C)
    n_ct = (C + bc - 1) // bc
    bs = _prep_block(C) if C <= _PREP_LOOP_BLOCK else _PREP_LOOP_BLOCK
    tpad = max(n_ct * bc, bs)
    device = x.device
    with torch_device_fn.device(device):
        stop = torch.empty(rows, dtype=torch.int32, device=device)
        ybuf = torch.empty(rows * tpad, dtype=torch.float32, device=device)
        idbuf = torch.empty(rows * tpad, dtype=torch.int32, device=device)
        if C <= _PREP_LOOP_BLOCK:
            _prep_single_kernel[(rows,)](
                x,
                target,
                ybuf,
                idbuf,
                stop,
                C,
                tpad,
                trs,
                tcs,
                srs,
                scs,
                DT=0,
                BS=bs,
            )
        else:
            _prep_loop_kernel[(rows,)](
                x,
                target,
                ybuf,
                idbuf,
                stop,
                C,
                tpad,
                trs,
                tcs,
                srs,
                scs,
                DT=0,
                BS=_PREP_LOOP_BLOCK,
            )
        part = torch.empty(rows * n_ct, dtype=torch.float32, device=device)
        _pair_kernel[(rows * n_ct,)](
            x,
            ybuf,
            idbuf,
            stop,
            part,
            C,
            n_ct,
            tpad,
            srs,
            scs,
            DT=0,
            BC=bc,
        )
        rbc = _REDUCE_ROWS_BLOCK
        if reduction == 0 and x.dim() > 1:
            n_rb = (rows + rbc - 1) // rbc
            _reduce_rows_kernel[(n_rb,)](
                part,
                dest,
                rows,
                n_ct,
                C,
                EXACT=exact,
                BC=rbc,
            )
        else:
            if rows <= rbc:
                _reduce_scalar_kernel[(1,)](
                    part,
                    dest,
                    rows,
                    n_ct,
                    C,
                    MEAN=(reduction == 1),
                    BC=rbc,
                )
            else:
                n_rb = (rows + rbc - 1) // rbc
                rowbuf = torch.empty(n_rb * rbc, dtype=torch.float32, device=device)
                _rows_f32_kernel[(n_rb,)](part, rowbuf, rows, n_ct, BC=rbc)
                _sum_rows_kernel[(1,)](
                    rowbuf,
                    dest,
                    rows,
                    C,
                    MEAN=(reduction == 1),
                    BC=rbc,
                )


def _launch_backward(x, target, reduction, grad_out):
    rows, C = _row_col(x)
    dt = _dtype_code(x.dtype)
    srs, scs = _strides2d(x)
    trs, tcs = _strides2d(target)
    bc = _block_c(C)
    n_ct = (C + bc - 1) // bc
    bs = _prep_block(C) if C <= _PREP_LOOP_BLOCK else _PREP_LOOP_BLOCK
    cpad = max(n_ct * bc, bs)
    device = x.device
    g = torch.empty((rows, C), dtype=x.dtype, device=device)
    if rows == 0:
        return g.reshape(x.shape)
    n_mean = rows if reduction == 1 else 1
    gos = grad_out.stride(0) if grad_out.dim() == 1 else 0
    with torch_device_fn.device(device):
        stop = torch.empty(rows, dtype=torch.int32, device=device)
        ybuf = torch.empty(rows * cpad, dtype=torch.float32, device=device)
        idbuf = torch.empty(rows * cpad, dtype=torch.int32, device=device)
        if C <= _PREP_LOOP_BLOCK:
            _prep_single_kernel[(rows,)](
                x,
                target,
                ybuf,
                idbuf,
                stop,
                C,
                cpad,
                trs,
                tcs,
                srs,
                scs,
                DT=dt,
                BS=bs,
            )
        else:
            _prep_loop_kernel[(rows,)](
                x,
                target,
                ybuf,
                idbuf,
                stop,
                C,
                cpad,
                trs,
                tcs,
                srs,
                scs,
                DT=dt,
                BS=_PREP_LOOP_BLOCK,
            )
        mult = torch.empty(rows * cpad, dtype=torch.float32, device=device)
        cntn = torch.empty(rows * cpad, dtype=torch.float32, device=device)
        cntt = torch.empty(rows * cpad, dtype=torch.float32, device=device)
        grid = (rows * n_ct,)
        _grad_mult_kernel[grid](
            idbuf,
            stop,
            mult,
            C,
            cpad,
            n_ct,
            BC=bc,
        )
        _grad_cntn_kernel[grid](
            x,
            ybuf,
            idbuf,
            stop,
            cntn,
            C,
            cpad,
            n_ct,
            srs,
            scs,
            DT=dt,
            BC=bc,
        )
        _grad_cntt_kernel[grid](
            x,
            mult,
            cntt,
            C,
            cpad,
            n_ct,
            srs,
            scs,
            DT=dt,
            BC=bc,
        )
        _grad_combine_kernel[grid](
            mult,
            cntn,
            cntt,
            grad_out,
            g,
            C,
            cpad,
            n_ct,
            n_mean,
            gos,
            BC=bc,
        )
    return g.reshape(x.shape)


class _MMLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, reduction):
        rows, _ = _row_col(x)
        shape = _result_shape(rows, reduction, x.dim() <= 1)
        result = torch.empty(shape, dtype=x.dtype, device=x.device)
        if rows != 0:
            _launch_forward(x, target, reduction, result, exact=True)
        ctx.reduction = reduction
        ctx.save_for_backward(x, target)
        return result

    @staticmethod
    def backward(ctx, grad_out):
        x, target = ctx.saved_tensors
        return _launch_backward(x, target, ctx.reduction, grad_out), None, None


def multilabel_margin_loss(self, target, reduction=1, out=None):
    logger.debug("GEMS_KUNLUNXIN MULTILABEL_MARGIN_LOSS")
    if isinstance(reduction, bool) or not isinstance(reduction, int):
        raise RuntimeError(
            "multilabel_margin_loss: reduction must be an integer (0, 1 or 2)"
        )
    if reduction not in (0, 1, 2):
        reduction = 2

    ndim = self.dim()
    if ndim > 2:
        raise RuntimeError("multilabel_margin_loss: input must be scalar, 1D or 2D")
    if tuple(self.shape) != tuple(target.shape):
        raise RuntimeError(
            "multilabel_margin_loss: target shape must exactly match input shape"
        )
    if self.device != target.device:
        raise RuntimeError(
            "multilabel_margin_loss: input and target must be on the same device"
        )
    if target.dtype != torch.int64:
        raise RuntimeError("multilabel_margin_loss: target must have dtype int64")
    if self.dtype not in _FLOAT_DTYPES:
        raise RuntimeError(
            "multilabel_margin_loss: input must have a floating point dtype"
        )

    rows, n_classes = _row_col(self)
    if n_classes == 0:
        raise RuntimeError("multilabel_margin_loss: class dimension must be non-empty")

    rank_leq_1 = ndim <= 1
    shape = _result_shape(rows, reduction, rank_leq_1)

    if out is not None:
        if out.device != self.device:
            raise RuntimeError(
                "multilabel_margin_loss: out must be on the same device as input"
            )
        if out.dtype not in _FLOAT_DTYPES:
            raise RuntimeError(
                "multilabel_margin_loss: out must have a floating point dtype"
            )
        if tuple(out.shape) != tuple(shape):
            out.resize_(shape)
        if rows != 0:
            _launch_forward(self, target, reduction, out, exact=True)
        return out

    if rows == 0:
        return torch.empty((0,), dtype=self.dtype, device=self.device)

    if self.requires_grad and torch.is_grad_enabled():
        return _MMLFunction.apply(self, target, reduction)

    if reduction == 0 and not rank_leq_1:
        padded = ((rows + _REDUCE_ROWS_BLOCK - 1) // _REDUCE_ROWS_BLOCK) * (
            _REDUCE_ROWS_BLOCK
        )
        res_pad = torch.empty(padded, dtype=self.dtype, device=self.device)
        _launch_forward(self, target, reduction, res_pad, exact=False)
        return res_pad[:rows]

    result = torch.empty(shape, dtype=self.dtype, device=self.device)
    _launch_forward(self, target, reduction, result, exact=True)
    return result


_generic_ops_module = sys.modules.get("flag_gems.ops")
if _generic_ops_module is not None:
    setattr(
        _generic_ops_module,
        "multilabel_margin_loss",
        multilabel_margin_loss,
    )
