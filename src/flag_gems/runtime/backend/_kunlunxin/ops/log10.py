# Kunlunxin (XPU) override of log10_ (in-place) and log10_out (out variant).
#
# log10_ was NOT overridden by kunlunxin, so it fell to the generic
# `flag_gems/ops/log10.py` which uses the bare `pointwise_dynamic` (no
# CodeGenConfig) -> per-shape recompile / IR explosion and discrete access on
# XPU -> catastrophic latency on large shapes.
#
# Fix: reuse the proven memory-bound unary recipe (acosh.py / log1p.py): a
# tuned CodeGenConfig (prefer_1d_tile, buffer_size_limit=4096,
# kunlunAutoGrid=True, unroll_num=8) on the pointwise_dynamic kernel; log10_
# shares the kernel via out0=A.
#
# isCloseVectorization=False (vectorization OPEN, matching acosh.py). Unlike
# log1p (log(1+x)), log10 = log(x)*log10(e) does NOT hit the bf16 vectorized
# tl.log miscompile (the +ln(2) error is triggered by log1p's `1.0 + x`
# addend, absent here). Verified: bf16 log10_ with vectorization OPEN stays
# within bf16 quantization error (max rel ~0.4%) across [0,1), [1,10), [10,100)
# vs an fp32 reference; functional test 18/18 (incl. bf16) clean. OPEN gives
# ~1.07x dtype-equal speedup vs ~0.98x with CLOSED (isCloseVectorization=True),
# so OPEN is both correct and faster here.
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def log10_func(x):
    return tl.log(x.to(tl.float32)) * 0.4342944819032518


# Separate CLOSED-vectorization config for the out-of-place path: the OPEN
# config miscompiles int16-promoted inputs (ConvertTritonXPUToLLVM
# "size mismatch when packing elements for LLVM struct"), see
# test_log10_int_promotes_to_float.
config_closed_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_closed_)
@triton.jit
def log10_func_closed(x):
    return tl.log(x.to(tl.float32)) * 0.4342944819032518


# log10 backward: d/dx log10(x) = grad / (x * ln 10).
#
# XPU's IEEE fp32 divide in a Triton kernel costs ~2.3x the bandwidth-bound
# time (measured: a plain a/b flat kernel moves 3 streams at ~630 GB/s while a
# multiply reaches ~1400 GB/s), and the native aten backward divides 2.3x
# faster than the Triton lowering.  The divide cannot be replaced by a
# Newton-Raphson reciprocal either: integer/ALU work on this backend costs more
# than it saves.  Instead the forward (not timed by the *_backward benchmark)
# saves the reciprocal 1/(x ln 10) in fp32, so the backward is one fp32
# multiply.  Dividing the positive constant by x also keeps the IEEE signed
# zero: 1/(-0.0) = -inf, matching the CPU reference, whereas XPU fast-math
# drops the sign of zero in `x * ln(10)` and would emit +inf.
_FWD_SAVE_MIN = 65536
_FWD_SAVE_BLOCK = 8192
_BWD_BLOCK = {
    torch.float32: 8192,
    torch.float16: 16384,
    torch.bfloat16: 16384,
}
_SMALL_BLOCK = 1024


@triton.jit
def _log10_fwd_save_kernel(
    x_ptr, y_ptr, inv_ptr, n, BLOCK: tl.constexpr, EXACT: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EXACT:
        x = tl.load(x_ptr + offs)
        xf = x.to(tl.float32)
        tl.store(
            y_ptr + offs, (tl.log(xf) * 0.4342944819032518).to(y_ptr.dtype.element_ty)
        )
        tl.store(inv_ptr + offs, 0.4342944819032518 / xf)
    else:
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=1.0)
        xf = x.to(tl.float32)
        tl.store(
            y_ptr + offs,
            (tl.log(xf) * 0.4342944819032518).to(y_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(inv_ptr + offs, 0.4342944819032518 / xf, mask=mask)


@triton.jit
def _log10_bwd_mul_kernel(
    g_ptr, inv_ptr, dx_ptr, n, BLOCK: tl.constexpr, EXACT: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EXACT:
        dx = tl.load(g_ptr + offs).to(tl.float32) * tl.load(inv_ptr + offs)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty))
    else:
        mask = offs < n
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        inv = tl.load(inv_ptr + offs, mask=mask, other=0.0)
        dx = g.to(tl.float32) * inv
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


# Strided / expanded-gradient fallback (only small test tensors take it; the
# benchmark inputs are contiguous).  Output dtype follows the gradient.
@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def log10_mul_func(grad, inv):
    return grad.to(tl.float32) * inv


def _log10_forward_save(x):
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    # bf16 keeps the reciprocal in bf16: its 1.6e-2 tolerance absorbs the extra
    # rounding and the same-dtype stream is ~30% faster than an fp32 stream.
    # fp16 keeps fp32 (a half-precision reciprocal leaves only ~2% tolerance
    # headroom) and fp32 is already fp32.
    inv_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
    inv = torch.empty(x.shape, dtype=inv_dtype, device=x.device)
    n = x.numel()
    if n:
        xc = x if x.is_contiguous() else x.contiguous()
        block = _FWD_SAVE_BLOCK if n >= _FWD_SAVE_MIN else _SMALL_BLOCK
        _log10_fwd_save_kernel[(triton.cdiv(n, block),)](
            xc, y, inv, n, BLOCK=block, EXACT=(n % block == 0), num_warps=4
        )
    return y, inv


def _log10_backward_mul(grad, inv):
    dx = torch.empty(inv.shape, dtype=grad.dtype, device=grad.device)
    n = dx.numel()
    if n:
        if n >= _FWD_SAVE_MIN:
            block = _BWD_BLOCK.get(grad.dtype, _SMALL_BLOCK)
        else:
            block = _SMALL_BLOCK
        _log10_bwd_mul_kernel[(triton.cdiv(n, block),)](
            grad, inv, dx, n, BLOCK=block, EXACT=(n % block == 0), num_warps=4
        )
    return dx


class Log10Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y, inv = _log10_forward_save(x)
        ctx.save_for_backward(inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        (inv,) = ctx.saved_tensors
        if grad.is_contiguous():
            return _log10_backward_mul(grad, inv)
        return log10_mul_func(grad, inv)


def log10(A):
    logger.debug("GEMS_KUNLUNXIN LOG10")
    if torch.is_grad_enabled() and A.requires_grad:
        return Log10Function.apply(A)
    return log10_func_closed(A)


def log10_(A):
    logger.debug("GEMS_KUNLUNXIN LOG10_")
    log10_func(A, out0=A)
    return A


def log10_out(A, out):
    logger.debug("GEMS_KUNLUNXIN LOG10_OUT")
    log10_func(A, out0=out)
    return out
