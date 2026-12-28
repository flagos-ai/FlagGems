import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

# Triton zero-fill backward for floor. floor is locally constant, so the
# autograd backward is zeros_like(grad_output); the frozen KernelGen candidate
# supplies a device kernel for it instead of a framework fill.
from ._floor_backward_candidate import _MODE_ZERO
from ._floor_backward_candidate import _dispatch as _zero_dispatch

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    1024,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def floor_func(x):
    # An integer is its own floor.
    if x.dtype.is_floating():
        x_fp32 = x.to(tl.float32)
        r = (x_fp32 + 12582912.0) - 12582912.0
        d = tl.minimum(tl.maximum((r - x_fp32) * 1e38, 0.0), 1.0)
        return (r - d).to(x.dtype)
    else:
        return x


def _floor_impl(A, out=None):
    if out is None:
        return floor_func(A)
    floor_func(A, out0=out)
    return out


class _FloorFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        return _floor_impl(A)

    @staticmethod
    def backward(ctx, grad_output):
        z = torch.empty_like(grad_output)
        _zero_dispatch(z, z, _MODE_ZERO)
        return z


def floor(A):
    logger.debug("GEMS_KUNLUNXIN FLOOR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FloorFunction.apply(A)
    return _floor_impl(A)


def floor_out(A, *, out=None):
    logger.debug("GEMS_KUNLUNXIN FLOOR_OUT")
    return _floor_impl(A, out)


def floor_(A):
    logger.debug("GEMS_KUNLUNXIN FLOOR_")
    return _floor_impl(A, A)
