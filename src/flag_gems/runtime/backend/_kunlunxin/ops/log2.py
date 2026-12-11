# Kunlunxin (XPU) override of log2 / log2_.
#
# log2 was NOT overridden by kunlunxin, so it fell to the generic KernelGen
# ops/log2.py, whose kernel body is `tl.log2(x.to(tl.float32))`. On triton-XPU
# the tl.log2 intrinsic is mis-lowered and the log2 conversion factor gets
# dropped: the kernel computes natural log instead of log2,
#     log2(2.0) -> 0.693147 (ln 2) instead of 1.0,
# i.e. every result is off by exactly ln(2) (res/log(x) == 1.0, verified for
# fp32/fp16/bf16 on [1024], [37,91], [2,19,7]; 36/36 test_log2 cases failed
# with relative error ~0.307). Special values themselves are right
# (0 -> -inf, -0 -> -inf, x<0 -> NaN, +inf -> +inf, NaN -> NaN).
#
# Fix: compute log2 in terms of the (correct) tl.log intrinsic with an explicit
# literal multiplier:
#     log2(x) = log(x) * (1/ln 2) = log(x) * 1.4426950408889634
# (exact same recipe as the sibling log1p.py: tuned CodeGenConfig +
# isCloseVectorization=True, which is REQUIRED for the log family -- with
# isCloseVectorization=False the vectorized log miscompiles bf16, ~1.6% of
# elements off by exactly +ln(2), see log1p.py).
#
# Both ("log2", log2) and ("log2_", log2_) are already present in the generic
# _FULL_CONFIG, so registering these two functions here (and exporting them
# from ops/__init__.py) is enough for SpecOpRegistrar to replace the generic
# ones -- no _install_register_config_patch entry needed (unlike atanh_).
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# 1 / ln(2) = 1.4426950408889634 (fp32 rel. error ~1.2e-7, far below the test
# rtol of 1.3e-6 for fp32 / 1e-3 for fp16/bf16). Inlined literal: triton jit
# only allows constexpr globals.

config_ = CodeGenConfig(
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


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")], config=config_)
@triton.jit
def log2_func(x):
    # log2(x) = ln(x) * (1/ln 2), computed in fp32 for precision.
    # NOTE: no trailing .to(x.dtype) on purpose -- the output tensor store
    # performs the final conversion (sibling exp/arcsinh/atanh follow the
    # same pattern).
    return tl.log(x.to(tl.float32)) * 1.4426950408889634


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_)
@triton.jit
def log2_grad_func(grad, x):
    denominator = (x.to(tl.float32) * 0.6931471805599453).to(x.dtype)
    return grad.to(tl.float32) / denominator.to(tl.float32)


# Bandwidth-bound large-tensor variant.  Doubling the unroll lets each CTA
# keep more independent loads in flight; at 16.7M elements on P800 the auto
# grid with unroll_num=8 (config_) measured 196.6us fp32 / 236.7us bf16 and
# this setting 181.4us / 227.2us (fp16 273.9us / 293.4us).  Kept separate from
# config_ so the forward kernel and the strided fallback keep their existing
# tuning.
config_grad_large_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=16,
)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_grad_large_)
@triton.jit
def log2_grad_func_large(grad, x):
    denominator = (x.to(tl.float32) * 0.6931471805599453).to(x.dtype)
    return grad.to(tl.float32) / denominator.to(tl.float32)


# Launch-bound fast path for the contiguous case autograd actually produces.
# ``log2_grad_func`` pays the generic codegen overhead on every call: shape /
# promotion analysis, StridedBuffer wrappers and tile-geometry recomputation
# are all Python.  For a 64x64 gradient that Python cost (measured ~36us end
# to end through autograd.grad) dwarfs the ~5us kernel and dominates the
# backward benchmark.  A plain element-per-lane kernel with a precomputed grid
# removes it (~5.4us).  The tuned pointwise schedule still wins on large
# tensors, where its 12-CTA vectorized grid-stride loop streams memory far
# better than a naive one-element-per-lane launch, so only inputs up to
# ``_DIRECT_MAX_NUMEL`` take the direct path (measured crossover: direct is
# ~5% faster at 256K elements and ~5% slower at 1M).
_DIRECT_MAX_NUMEL = 262144


@triton.jit
def _log2_backward_direct_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    EVEN_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if EVEN_N:
        grad = tl.load(grad_ptr + offsets)
        x = tl.load(x_ptr + offsets)
        denominator = (x.to(tl.float32) * 0.6931471805599453).to(x.dtype)
        grad_input = grad.to(tl.float32) / denominator.to(tl.float32)
        tl.store(out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty))
    else:
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
        denominator = (x.to(tl.float32) * 0.6931471805599453).to(x.dtype)
        grad_input = grad.to(tl.float32) / denominator.to(tl.float32)
        tl.store(
            out_ptr + offsets,
            grad_input.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def _log2_backward_direct(grad, x):
    out = torch.empty_like(x)
    n_elements = out.numel()
    if n_elements == 0:
        return out
    # Block/warp tiering measured on P800: 1024/4w for the tiny launch-bound
    # sizes, 2048/8w through 64K elements, 4096/8w above (up to the crossover).
    if n_elements <= 8192:
        block_size, num_warps = 1024, 4
    elif n_elements <= 65536:
        block_size, num_warps = 2048, 8
    else:
        block_size, num_warps = 4096, 8
    grid = ((n_elements + block_size - 1) // block_size,)
    _log2_backward_direct_kernel[grid](
        grad,
        x,
        out,
        n_elements,
        EVEN_N=(n_elements % block_size) == 0,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return out


def log2_backward(grad, x):
    """Input gradient of ``log2``: ``grad / (x * ln 2)``.

    Contiguous same-dtype operands (what the autograd engine hands back for a
    contiguous input) go through the direct launch path up to
    ``_DIRECT_MAX_NUMEL``; everything else keeps the shared pointwise codegen
    for its stride/broadcast/promotion handling.
    """
    if (
        grad.dtype == x.dtype
        and grad.shape == x.shape
        and grad.is_contiguous()
        and x.is_contiguous()
    ):
        n_elements = x.numel()
        if n_elements <= _DIRECT_MAX_NUMEL:
            return _log2_backward_direct(grad, x)
        return log2_grad_func_large(grad, x)
    return log2_grad_func(grad, x)


class _Log2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return log2_func(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return log2_backward(grad, x)


def log2(A, *, out=None):
    logger.debug("GEMS_KUNLUNXIN LOG2")
    if out is None and A.requires_grad and torch.is_grad_enabled():
        if not A.is_complex():
            return _Log2Function.apply(A)
    if out is None:
        return log2_func(A)
    log2_func(A, out0=out)
    return out


def log2_(A):
    logger.debug("GEMS_KUNLUNXIN LOG2_")
    log2_func(A, out0=A)
    return A
