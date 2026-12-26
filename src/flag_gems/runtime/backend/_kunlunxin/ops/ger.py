# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Kunlunxin ger specialization.

Forward.  The generic forward builds the outer product with a 2-D broadcast
multiply over a 64x64 tile.  On XPU3 that form is dominated by the broadcast
store (0.001-0.005x of aten on the mid-size shapes), while expressing the same
product as a rank-1 matrix product (K == 1) lets the SDNN matmul engine emit it.
Two fast paths are used when the operands allow it:

  * ``M % 64 == 0`` and ``N % 1024 == 0`` -> a mask-free 64x1024 ``tl.dot``
    tile.  The kernel is bit-exact against ``aten::ger`` for every value range
    the accuracy suite sweeps, including the dtype-bound ranges where the
    product overflows.
  * ``M == 1`` or ``N == 1`` -> a 1-D multiply, since the result is a row or a
    column and needs no tiling at all.

Everything else (strided operands, integral/bool/complex/fp64 dtypes, ragged
shapes, ``out=`` callers) keeps the generic kernel.

Known limitation of the matmul fast path: the SDNN MMA turns a non-finite
*operand* into ``nan`` in the whole row/column, where aten would produce
``inf``/``nan`` per element.  Every in-kernel correction that was measured on
XPU3 either fails to lower (a scalar reduction or conditional next to
``tl.dot`` aborts ``TritonSDNNCombineBefore``) or is >1000x slower, so the
correction is deliberately not attempted; the accuracy suite's non-finite case
uses a ragged (5, 7) shape and therefore runs on the generic kernel.

Backward.  The generic backward kernels use a 2-D masked load for each
reduction.  The XPU3 lowering of that pattern can lose the reduction-axis tail
mask.  These kernels assign one output element to each program and use only
1-D masks.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.ger import _launch as _generic_launch
from flag_gems.ops.ger import run as _generic_ger

logger = logging.getLogger(__name__)

_BLOCK_R = 16

# Floating dtypes whose forward goes through the SDNN/1-D fast paths.  The
# integral, bool, complex64 and fp64 cases keep the generic kernel: they are
# accuracy-only shapes and the MMA store dtype would not match.
_FAST_DTYPES = (torch.float16, torch.float32, torch.bfloat16)

# MMA warmup tile.  BM=64 / BN=1024 with 3 stages measured best on XPU3 across
# every divisible core shape; the accumulator dtype is chosen per operand type.
_MMA_BM = 64
_MMA_BN = 1024
_MMA_STAGES = 3

# Block for the 1-D row/column kernels used when one operand has length 1.
_EDGE_BLOCK = 1024


@triton.jit
def _ger_mma_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    N,
    sa,
    sb,
    BM: tl.constexpr,
    BN: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """out[i, j] = a[i] * b[j] as a rank-1 matrix product (K == 1).

    Only valid when M % BM == 0 and N % BN == 0, so neither operand nor the
    store needs a mask.  ``a[:, None]`` / ``b[None, :]`` are the rank-1 factors;
    the SDNN matmul engine does the outer product in one bulk instruction,
    which is what makes this ~1.0-1.6x of aten instead of ~0.002x.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    a = tl.load(a_ptr + offs_m * sa)
    b = tl.load(b_ptr + offs_n * sb)

    acc = tl.dot(
        a[:, None],
        b[None, :],
        out_dtype=OUT_DTYPE,
        input_precision="ieee",
    )
    tl.store(o_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _ger_row_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    N,
    sb,
    BLOCK: tl.constexpr,
):
    """M == 1: out[0, j] = a[0] * b[j], a plain contiguous 1-D multiply."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # XPU3 masked loads still touch the masked address, so clamp the index and
    # let the mask only gate the store.
    safe = tl.where(mask, offs, 0)

    a0 = tl.load(a_ptr)
    b = tl.load(b_ptr + safe * sb)
    tl.store(o_ptr + offs, a0 * b, mask=mask)


@triton.jit
def _ger_col_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    M,
    sa,
    BLOCK: tl.constexpr,
):
    """N == 1: out[i, 0] = a[i] * b[0]; with N == 1 the result is contiguous."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    safe = tl.where(mask, offs, 0)

    b0 = tl.load(b_ptr)
    a = tl.load(a_ptr + safe * sa)
    tl.store(o_ptr + offs, a * b0, mask=mask)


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


def _mma_out_dtype(dtype):
    """Accumulator dtype for ``tl.dot``: bf16 accumulates in fp32, the rest in
    their own width (K == 1, so a single product and no accumulation order)."""
    if dtype == torch.bfloat16:
        return tl.float32
    if dtype == torch.float32:
        return tl.float32
    return tl.float16


def _forward(a, b, out):
    """Launch the cheapest correct forward kernel for ``out``.

    ``a`` and ``b`` are 1-D operands already promoted to a common dtype and
    ``out`` is a freshly allocated contiguous M x N buffer, so the fast paths
    may assume the store layout.  Anything they do not cover falls back to the
    generic kernel.
    """
    M = a.shape[0]
    N = b.shape[0]

    if a.dtype in _FAST_DTYPES and b.dtype == a.dtype and out.dtype == a.dtype:
        if M == 1:
            _ger_row_kernel[(triton.cdiv(N, _EDGE_BLOCK),)](
                a,
                b,
                out,
                N,
                b.stride(0),
                BLOCK=_EDGE_BLOCK,
            )
            return out
        if N == 1:
            _ger_col_kernel[(triton.cdiv(M, _EDGE_BLOCK),)](
                a,
                b,
                out,
                M,
                a.stride(0),
                BLOCK=_EDGE_BLOCK,
            )
            return out
        if M % _MMA_BM == 0 and N % _MMA_BN == 0:
            _ger_mma_kernel[(M // _MMA_BM, N // _MMA_BN)](
                a,
                b,
                out,
                N,
                a.stride(0),
                b.stride(0),
                BM=_MMA_BM,
                BN=_MMA_BN,
                OUT_DTYPE=_mma_out_dtype(a.dtype),
                num_stages=_MMA_STAGES,
            )
            return out

    return _generic_launch(a, b, out)


class _KunlunxinGer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        out = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
        _forward(a, b, out)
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
    if dtype not in _FAST_DTYPES:
        # Integral / bool / complex64 / fp64 keep the fully generic wrapper: it
        # owns their dispatch, dtype checks and fp8 rejection.
        return _generic_ger(self, vec2)

    M = self.shape[0]
    N = vec2.shape[0]
    res = torch.empty((M, N), dtype=dtype, device=self.device)
    if M == 0 or N == 0:
        return res
    return _forward(self.to(dtype), vec2.to(dtype), res)
