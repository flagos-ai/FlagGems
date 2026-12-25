# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Kunlunxin ger specialization.

The generic backward kernels use a 2-D masked load for each reduction.  The
XPU3 lowering of that pattern can lose the reduction-axis tail mask.  These
kernels assign one output element to each program and use only 1-D masks.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.ger import _launch as _generic_launch
from flag_gems.ops.ger import run as _generic_ger

logger = logging.getLogger(__name__)

_BLOCK_R = 16


@triton.jit
def _ger_bwd_real_a(
    g_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    sgm,
    sgn,
    sb,
    HIGH: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float64 if HIGH else tl.float32)
    for start in range(0, N, BLOCK_R):
        r = start + tl.arange(0, BLOCK_R)
        mask = r < N
        safe_r = tl.where(mask, r, 0)
        g = tl.load(g_ptr + row * sgm + safe_r * sgn, mask=mask, other=0.0)
        b = tl.load(b_ptr + safe_r * sb, mask=mask, other=0.0)
        acc += tl.sum(tl.where(mask, g.to(acc.dtype) * b.to(acc.dtype), 0.0))
    tl.store(out_ptr + row, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _ger_bwd_real_b(
    g_ptr,
    a_ptr,
    out_ptr,
    M,
    N,
    sgm,
    sgn,
    sa,
    HIGH: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    acc = tl.zeros((), dtype=tl.float64 if HIGH else tl.float32)
    for start in range(0, M, BLOCK_R):
        r = start + tl.arange(0, BLOCK_R)
        mask = r < M
        safe_r = tl.where(mask, r, 0)
        g = tl.load(g_ptr + safe_r * sgm + col * sgn, mask=mask, other=0.0)
        a = tl.load(a_ptr + safe_r * sa, mask=mask, other=0.0)
        acc += tl.sum(tl.where(mask, g.to(acc.dtype) * a.to(acc.dtype), 0.0))
    tl.store(out_ptr + col, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _ger_bwd_complex_a(
    g_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    sgm,
    sgn,
    sb,
    BLOCK_R: tl.constexpr,
):
    row = tl.program_id(0)
    acc_re = tl.zeros((), dtype=tl.float32)
    acc_im = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_R):
        r = start + tl.arange(0, BLOCK_R)
        mask = r < N
        safe_r = tl.where(mask, r, 0)
        base = row * sgm + safe_r * sgn
        gr = tl.load(g_ptr + base, mask=mask, other=0.0)
        gi = tl.load(g_ptr + base + 1, mask=mask, other=0.0)
        br = tl.load(b_ptr + safe_r * sb, mask=mask, other=0.0)
        bi = tl.load(b_ptr + safe_r * sb + 1, mask=mask, other=0.0)
        acc_re += tl.sum(tl.where(mask, gr * br + gi * bi, 0.0))
        acc_im += tl.sum(tl.where(mask, gi * br - gr * bi, 0.0))
    tl.store(out_ptr + row * 2, acc_re)
    tl.store(out_ptr + row * 2 + 1, acc_im)


@triton.jit
def _ger_bwd_complex_b(
    g_ptr,
    a_ptr,
    out_ptr,
    M,
    N,
    sgm,
    sgn,
    sa,
    BLOCK_R: tl.constexpr,
):
    col = tl.program_id(0)
    acc_re = tl.zeros((), dtype=tl.float32)
    acc_im = tl.zeros((), dtype=tl.float32)
    for start in range(0, M, BLOCK_R):
        r = start + tl.arange(0, BLOCK_R)
        mask = r < M
        safe_r = tl.where(mask, r, 0)
        base = safe_r * sgm + col * sgn
        gr = tl.load(g_ptr + base, mask=mask, other=0.0)
        gi = tl.load(g_ptr + base + 1, mask=mask, other=0.0)
        ar = tl.load(a_ptr + safe_r * sa, mask=mask, other=0.0)
        ai = tl.load(a_ptr + safe_r * sa + 1, mask=mask, other=0.0)
        acc_re += tl.sum(tl.where(mask, gr * ar + gi * ai, 0.0))
        acc_im += tl.sum(tl.where(mask, gi * ar - gr * ai, 0.0))
    tl.store(out_ptr + col * 2, acc_re)
    tl.store(out_ptr + col * 2 + 1, acc_im)


def _backward(a, b, grad_out, da, db):
    M, N = a.shape[0], b.shape[0]
    if a.is_complex():
        gv = torch.view_as_real(grad_out)
        av = torch.view_as_real(a)
        bv = torch.view_as_real(b)
        dav = torch.view_as_real(da)
        dbv = torch.view_as_real(db)
        _ger_bwd_complex_a[(M,)](
            gv,
            bv,
            dav,
            M,
            N,
            gv.stride(0),
            gv.stride(1),
            bv.stride(0),
            BLOCK_R=_BLOCK_R,
        )
        _ger_bwd_complex_b[(N,)](
            gv,
            av,
            dbv,
            M,
            N,
            gv.stride(0),
            gv.stride(1),
            av.stride(0),
            BLOCK_R=_BLOCK_R,
        )
        return da, db

    high = a.dtype == torch.float64
    _ger_bwd_real_a[(M,)](
        grad_out,
        b,
        da,
        M,
        N,
        grad_out.stride(0),
        grad_out.stride(1),
        b.stride(0),
        HIGH=high,
        BLOCK_R=_BLOCK_R,
    )
    _ger_bwd_real_b[(N,)](
        grad_out,
        a,
        db,
        M,
        N,
        grad_out.stride(0),
        grad_out.stride(1),
        a.stride(0),
        HIGH=high,
        BLOCK_R=_BLOCK_R,
    )
    return da, db


class _KunlunxinGer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        out = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
        _generic_launch(a, b, out)
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        da = torch.empty_like(a)
        db = torch.empty_like(b)
        _backward(a, b, grad_out.contiguous(), da, db)
        return da, db


def ger(self, vec2, out=None):
    logger.debug("GEMS_KUNLUNXIN GER")
    if not isinstance(self, torch.Tensor) or not isinstance(vec2, torch.Tensor):
        raise TypeError("ger: expected Tensor arguments")
    if self.dim() != 1:
        raise ValueError("ger: Expected 1-D argument self")
    if vec2.dim() != 1:
        raise ValueError("ger: Expected 1-D argument vec2")

    dtype = torch.result_type(self, vec2)
    if out is not None:
        return _generic_ger(self, vec2, out=out)
    if self.requires_grad or vec2.requires_grad:
        return _KunlunxinGer.apply(self.to(dtype), vec2.to(dtype))
    return _generic_ger(self, vec2)
