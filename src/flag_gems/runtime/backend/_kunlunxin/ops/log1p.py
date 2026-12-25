# Kunlunxin (XPU) override of log1p / log1p_.
#
# log1p was NOT overridden by kunlunxin, so it fell to the generic bare
# `pointwise_dynamic` (no CodeGenConfig) -> discrete access on XPU ->
# catastrophic latency (56ms for [4096,4096], gems speedup ~0.003 in
# harness/perf_ir_3/ir-log1p-dev3.log). log1p_ fell to the KernelGen
# hand-written fixed-BLOCK kernel (grid=cdiv(N,1024)), ~0.13-0.15 on large
# shapes (ir-log1p_-dev5.log).
#
# Fix: reuse the proven memory-bound unary recipe (like the sibling cos.py):
# the tuned CodeGenConfig (prefer_1d_tile, buffer_size_limit=4096,
# kunlunAutoGrid=True, unroll_num=8) on a pointwise_dynamic kernel; log1p_
# shares the kernel via out0=A. Kernel body (tl.log(1 + x_fp32)) unchanged.
#
# IMPORTANT (differs from cos.py): isCloseVectorization=True (vectorization
# CLOSED). With isCloseVectorization=False (vectorization OPEN, cos.py's value)
# the vectorized log MISCOMPILES bf16: ~1.6% of elements come out off by
# exactly +ln(2)=0.6931 -> 6 bf16 accuracy tests fail. Closing vectorization
# fixes correctness at negligible perf cost (log1p/log1p_ still ~0.87-0.89 avg,
# fp32 large shapes >=1.0). log(1+x) is more vectorization-sensitive than cos.
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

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


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def log1p_func(x):
    # No trailing .to(x.dtype): INT_TO_FLOAT promotes only the *output* tensor,
    # while the loaded x keeps the input dtype. Casting back to x.dtype would
    # truncate the fp32 result to int8/uint8 (log1p(44) -> 3 instead of 3.8067)
    # before the store widens it to the promoted float output. For float inputs
    # the store performs the same final rounding as an explicit cast.
    return tl.log(1.0 + x.to(tl.float32))


# Autograd wrapper. The generic ops/log1p.py owns a Log1pFunction, but this
# kunlunxin module shadows it through SpecOpRegistrar, so without a wrapper here
# `flag_gems.log1p` returns a tensor with no grad_fn on XPU and every
# log1p_backward test fails with "element 0 of tensors does not require grad".
# Forward stays the tuned codegen kernel; the backward is the fused
# `grad / (1 + x)` kernel below.
@triton.jit
def _log1p_backward_grad(grad_output, x):
    # Match ATen's two-rounding recipe: `1 + x` is evaluated with fp32 opmath
    # and rounded back to the input dtype, then the quotient is evaluated with
    # fp32 opmath and rounded to the output dtype. `div_rn` is IEEE
    # round-to-nearest, which ATen uses (Triton's `/` is a fast division).
    value = x if x.dtype == tl.float64 else x.to(tl.float32)
    if x.dtype == tl.bfloat16:
        # XPU Triton folds `(1 + x).to(bf16).to(fp32)` back into the fp32 add
        # (and the in-register fp32->bf16 cast truncates), so the denominator
        # would never be rounded to bf16 and the backward then differs from
        # native ATen in ~22% of the elements (1 bf16 ulp). Round to
        # round-to-nearest-even explicitly on the bits. Finite values, +-inf
        # and canonical NaN are all preserved; an exotic NaN payload with the
        # low mantissa bits set could carry into the exponent, which the
        # ATen-compatible inputs here never produce.
        u = (1.0 + value).to(tl.int32, bitcast=True)
        r = (u + 32767 + ((u >> 16) & 1)) & -65536
        denominator = r.to(tl.float32, bitcast=True)
    else:
        denominator = (1.0 + value).to(x.dtype).to(tl.float32)
    grad = (
        grad_output if grad_output.dtype == tl.float64 else grad_output.to(tl.float32)
    )
    return tl.math.div_rn(grad, denominator).to(grad_output.dtype)


@triton.jit
def _log1p_backward_kernel(
    grad_output, x, grad_input, n, BLOCK: tl.constexpr, LARGE: tl.constexpr
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    grad = tl.load(grad_output + offsets, mask, other=0)
    value = tl.load(x + offsets, mask, other=1)
    tl.store(grad_input + offsets, _log1p_backward_grad(grad, value), mask)


# Vectorized pointwise path for large contiguous tensors, strided/broadcast
# inputs and shape-changing (expanded) gradients. Tiny contiguous tensors take
# the hand-written kernel below: the generated pointwise wrapper costs ~20us
# per call on XPU, which dominates a tiny-shape backward (native is ~8us) even
# though the kernel itself is faster.
log1p_backward_func = pointwise_dynamic(
    promotion_methods=[(0, 1, "DEFAULT")], config=config_
)(_log1p_backward_grad)


# Same task-partition threshold as the pointwise auto-grid (2048 * 64).
_RAW_MAX_ELEMS = 2048 * 64


def _num_warps(tile_size):
    if tile_size < 2048:
        return 4
    if tile_size < 4096:
        return 8
    return 16


def log1p_backward(grad_output, x):
    """Fused gradient of real log1p: ``grad_output / (1 + x)``."""
    if (
        x.is_contiguous()
        and grad_output.is_contiguous()
        and grad_output.dtype == x.dtype
        and x.numel() <= _RAW_MAX_ELEMS
    ):
        n = x.numel()
        grad_input = torch.empty_like(x)
        if n:
            # Single-CTA launch avoids the generated wrapper's per-call Python
            # overhead, which dominates the tiny core shape (native is ~8us
            # and the wrapper alone costs ~20us).
            block = triton.next_power_of_2(n)
            with torch_device_fn.device(x.device):
                _log1p_backward_kernel[(1,)](
                    grad_output,
                    x,
                    grad_input,
                    n,
                    BLOCK=block,
                    LARGE=False,
                    num_warps=_num_warps(block),
                )
        return grad_input
    # Large contiguous tensors use the tuned auto-grid geometry; strided
    # inputs, zero-stride (expanded) gradients and broadcasting are handled by
    # the same generated pointwise kernel.
    return log1p_backward_func(grad_output, x)


class Log1pFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return log1p_func(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return log1p_backward(grad_output, x)


def log1p(A):
    logger.debug("GEMS_KUNLUNXIN LOG1P")
    if torch.is_grad_enabled() and A.requires_grad:
        return Log1pFunction.apply(A)
    if A.is_floating_point() and A.is_contiguous():
        return log1p_func(A, out0=torch.empty_like(A))
    return log1p_func(A)


def log1p_(A):
    logger.debug("GEMS_KUNLUNXIN LOG1P_")
    log1p_func(A, out0=A)
    return A
