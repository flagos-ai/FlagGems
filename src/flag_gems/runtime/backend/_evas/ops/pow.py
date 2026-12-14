"""Preserve all int64 bits before the floating-point power implementation."""

import logging

import torch

from flag_gems.ops.pow import pow_func, pow_func_scalar_tensor, pow_func_tensor_scalar
from flag_gems.ops.pow import pow_scalar as _pow_scalar
from flag_gems.ops.pow import pow_tensor_scalar as _pow_tensor_scalar
from flag_gems.ops.pow import pow_tensor_scalar_ as _pow_tensor_scalar_
from flag_gems.ops.pow import pow_tensor_tensor as _pow_tensor_tensor
from flag_gems.ops.pow import pow_tensor_tensor_ as _pow_tensor_tensor_

from .wide_arithmetic import has_int64_tensor, to_fp32

logger = logging.getLogger(__name__)


def _floating_power(a, b, out=None):
    dtype = torch.result_type(a, b)
    if (
        not has_int64_tensor(a, b)
        or not dtype.is_floating_point
        or dtype == torch.float64
    ):
        return NotImplemented
    tensors = [x for x in (a, b) if isinstance(x, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type == "lpu"), None)
    if device is None:
        return NotImplemented
    if out is not None and not torch.can_cast(dtype, out.dtype):
        raise RuntimeError(
            f"result type {dtype} can't be cast to the desired output type {out.dtype}"
        )

    def convert(value):
        if not isinstance(value, torch.Tensor):
            return value
        if value.device != device:
            if value.device.type != "cpu" or value.ndim != 0:
                raise RuntimeError("Expected all tensors to be on the same device")
            value = value.to(device)
        return to_fp32(value) if value.dtype == torch.int64 else value

    a, b = convert(a), convert(b)
    shapes = [x.shape for x in (a, b) if isinstance(x, torch.Tensor)]
    shape = torch.broadcast_shapes(*shapes)
    result = out if out is not None else torch.empty(shape, dtype=dtype, device=device)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return pow_func(a, b, out0=result)
    if isinstance(a, torch.Tensor):
        return pow_func_tensor_scalar(a, b, out0=result)
    return pow_func_scalar_tensor(a, b, out0=result)


def pow_tensor_tensor(a, exponent):
    logger.debug("GEMS_EVAS POW_TENSOR_TENSOR")
    result = _floating_power(a, exponent)
    return _pow_tensor_tensor(a, exponent) if result is NotImplemented else result


def pow_tensor_tensor_(a, exponent):
    logger.debug("GEMS_EVAS POW_TENSOR_TENSOR_")
    result = _floating_power(a, exponent, out=a)
    return _pow_tensor_tensor_(a, exponent) if result is NotImplemented else result


def pow_tensor_scalar(a, exponent):
    logger.debug("GEMS_EVAS POW_TENSOR_SCALAR")
    result = _floating_power(a, exponent)
    return _pow_tensor_scalar(a, exponent) if result is NotImplemented else result


def pow_tensor_scalar_(a, exponent):
    logger.debug("GEMS_EVAS POW_TENSOR_SCALAR_")
    result = _floating_power(a, exponent, out=a)
    return _pow_tensor_scalar_(a, exponent) if result is NotImplemented else result


def pow_scalar(a, exponent):
    logger.debug("GEMS_EVAS POW_SCALAR")
    result = _floating_power(a, exponent)
    return _pow_scalar(a, exponent) if result is NotImplemented else result
