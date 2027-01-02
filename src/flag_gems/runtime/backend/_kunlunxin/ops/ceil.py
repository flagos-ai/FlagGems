import importlib
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig
from torch._subclasses.fake_tensor import is_fake

from flag_gems.ops.ceil import zero_autograd

from ..utils.pointwise_dynamic import pointwise_dynamic

_generic_ceil = importlib.import_module("flag_gems.ops.ceil")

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

# Same libdevice-extern family problem as floor: on XPU the tl.ceil extern
# call collapses fp16/fp32 store throughput (~4x slower than memcpy) and
# mis-converts large values, so ceil is computed with the mirror magic chain
# (ceil(x) = -floor(-x)):
#   r = (x + C) - C    with C = 1.5 * 2^23  -> nearest integer (ties-to-even)
#   ceil(x) = r + (x > r)
#
# The magic chain is exact for |x| < 2^22. fp16 values are all in that range
# and bf16 inputs carry at most 8 significant bits, so every bf16 ceil result
# is exactly representable in bf16 after the fp32->bf16 store rounding; both
# keep the single-select formula. fp32 needs the two extra magic constants
# for [2^22, 2^23) (and |x| >= 2^23 is already integral):
#   x >= 2^22: C = 2^23      -> x + C lands in [2^23, 2^24)
#   x <= -2^22: C = 2^24     -> x + C lands in [2^23, 2^24)
# NaN/Inf propagate per IEEE and -0.0 follows the arithmetic result (+0.0).
# FP32 subnormals are flushed to zero by the XPU vector ALU, matching native
# torch.ceil on this device.


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def ceil_func_half(x):
    xf = x.to(tl.float32)
    r = (xf + 12582912.0) - 12582912.0
    y = tl.where(xf > r, r + 1.0, r)
    return y.to(x.dtype)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def ceil_func_fp32(x):
    xf = x.to(tl.float32)
    C = tl.where(
        xf >= 4194304.0,
        8388608.0,
        tl.where(xf <= -4194304.0, 16777216.0, 12582912.0),
    )
    r = (xf + C) - C
    y = tl.where(xf > r, r + 1.0, r)
    y = tl.where(tl.abs(xf) >= 8388608.0, xf, y)
    return y.to(x.dtype)


def _metadata_only(tensor):
    # is_fake also unwraps FunctionalTensor wrappers used by AOTAutograd.
    return tensor.is_meta or is_fake(tensor)


def _generic_fallback(A, out=None):
    # Non-contiguous layouts and other dtypes use the generic Triton pointwise
    # implementation (resolved through the module attribute so the shared
    # entry point stays the single real-tensor path).
    if out is None:
        return _generic_ceil.ceil_func(A)
    _generic_ceil.ceil_func(A, out0=out)
    return out


def _ceil_impl(A, out=None):
    if _metadata_only(A) or (out is not None and _metadata_only(out)):
        # Shared generic tracing path preserves the primitive ceil node for
        # meta/fake tensors without launching device code.
        return _generic_ceil._ceil_tensor(A, out)
    if (
        A.is_contiguous()
        and A.dim() > 0
        and A.numel() > 0
        and (out is None or out.shape == A.shape)
    ):
        if A.dtype in (torch.float16, torch.bfloat16):
            fn = ceil_func_half
        elif A.dtype == torch.float32:
            fn = ceil_func_fp32
        else:
            fn = None
        if fn is not None:
            if out is None:
                return fn(A)
            fn(A, out0=out)
            return out
    return _generic_fallback(A, out)


def ceil(A):
    logger.debug("GEMS_KUNLUNXIN CEIL")
    # ceil is locally constant, so its backward is a zero gradient. Reuse the
    # shared ZeroAutograd wrapper so the KLX fast forward keeps the same
    # requires_grad/grad_fn contract and cached zero-fill backward launch as
    # the generic implementation.
    return zero_autograd(A, lambda x: _ceil_impl(x, None), inplace=False)


def ceil_out(A, *, out=None):
    logger.debug("GEMS_KUNLUNXIN CEIL_OUT")
    return _ceil_impl(A, out)


def ceil_(A):
    logger.debug("GEMS_KUNLUNXIN CEIL_")
    return _ceil_impl(A, A)
