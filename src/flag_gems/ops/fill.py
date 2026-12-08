import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.dense_fill import _fill_launch
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")], num_outputs=1
)
@triton.jit
def fill_scalar_func(inp, value_scalar):
    return tl.full(inp.shape, value_scalar, dtype=inp.dtype)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "DEFAULT")], num_outputs=1
)
@triton.jit
def fill_tensor_func(inp, value):
    return value


def fill_scalar(input, value):
    logger.debug("GEMS FILL (Dynamic)")
    out = torch.empty_like(input)
    with torch_device_fn.device(input.device):
        return fill_scalar_func(input, value, out0=out)


def fill_scalar_out(input, value, *, out=None):
    logger.debug("GEMS FILL_SCALAR_OUT")
    if out is None:
        return fill_scalar(input, value)
    with torch_device_fn.device(input.device):
        fill_scalar_func(input, value, out0=out)
    return out


def fill_tensor(input, value):
    if not value.is_cuda:
        return fill_scalar(input, value.item())
    logger.debug("GEMS FILL (Dynamic)")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    out = torch.empty_like(input)
    with torch_device_fn.device(input.device):
        return fill_tensor_func(input, value, out0=out)


def fill_tensor_out(input, value, *, out=None):
    logger.debug("GEMS FILL_TENSOR_OUT")
    if out is None:
        return fill_tensor(input, value)
    if not value.is_cuda:
        return fill_scalar_out(input, value.item(), out=out)
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    with torch_device_fn.device(input.device):
        fill_tensor_func(input, value, out0=out)
    return out


def fill_tensor_(self, value):
    if not value.is_cuda:
        return _fill_scalar_fallback(self, value.item())
    logger.debug("GEMS FILL_TENSOR_")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    with torch_device_fn.device(self.device):
        fill_tensor_func(self, value, out0=self)
    return self


def _fill_scalar_fallback(self, value):
    logger.debug("GEMS FILL_SCALAR_")
    with torch_device_fn.device(self.device):
        fill_scalar_func(self, value, out0=self)
    return self


_INTEGER_LIMITS = {
    torch.int8: (-128, 127),
    torch.uint8: (0, 255),
    torch.int16: (-(2**15), 2**15 - 1),
    torch.int32: (-(2**31), 2**31 - 1),
    torch.int64: (-(2**63), 2**63 - 1),
}


def fill_scalar_(self, value):
    if not CUDA_FAST_PATHS:
        return _fill_scalar_fallback(self, value)
    if not self.is_contiguous() or self.is_complex() or isinstance(value, complex):
        return _fill_scalar_fallback(self, value)
    dtype = self.dtype
    safe = value == 0 or value == 1
    if dtype == torch.bool and isinstance(value, (int, float, bool)):
        value = bool(value)
        safe = True
    elif dtype in _INTEGER_LIMITS and isinstance(value, int):
        lo, hi = _INTEGER_LIMITS[dtype]
        safe = lo <= value <= hi
    elif dtype in (torch.float16, torch.bfloat16, torch.float32) and isinstance(
        value, float
    ):
        safe = safe or not math.isfinite(value)
    if not safe:
        if dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            *tuple(_INTEGER_LIMITS),
            torch.bool,
        ):
            return _fill_scalar_fallback(self, value)
        value = torch.empty((), dtype=dtype, device="cpu").fill_(value).item()
    return _fill_launch(self, value)
