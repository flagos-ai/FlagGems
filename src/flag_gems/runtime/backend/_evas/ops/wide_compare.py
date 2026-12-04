"""Comparisons that read the full int64 value on EVAS."""

import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops.ge import ge as _ge
from flag_gems.ops.ge import ge_scalar as _ge_scalar
from flag_gems.ops.gt import gt as _gt
from flag_gems.ops.gt import gt_scalar as _gt_scalar
from flag_gems.ops.le import le as _le
from flag_gems.ops.le import le_scalar as _le_scalar
from flag_gems.ops.lt import lt as _lt
from flag_gems.ops.lt import lt_scalar as _lt_scalar
from flag_gems.runtime import device as _device
from flag_gems.utils import pointwise_dynamic

from ..utils.int64 import compare_words, fp32_from_words
from .wide_arithmetic import (
    _buffer,
    _expand_contiguous,
    _launch,
    _word_config,
    _words,
    has_int64_tensor,
)

logger = logging.getLogger(__name__)
_device_name = _device.name


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _evas_eq_func(x, y):
    return x == y


def _eq(A, B):
    if A.device != B.device:
        if A.device.type == _device_name:
            B = B.to(A.device)
        else:
            A = A.to(B.device)
    logger.debug("GEMS_EVAS EQ")
    return _evas_eq_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _evas_eq_func_scalar(x, y):
    return x == y


def _eq_scalar(A, B):
    logger.debug("GEMS_EVAS EQ SCALAR")
    return _evas_eq_func_scalar(A, B)


def _equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    logger.debug("GEMS_EVAS EQUAL")
    if x.shape != y.shape:
        return False
    return bool(flag_gems.all(_eq(x, y)).item())


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _evas_ne_func(x, y):
    return x != y


def _ne(A, B):
    logger.debug("GEMS_EVAS NE")
    return _evas_ne_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _evas_ne_func_scalar(x, y):
    return x != y


def _ne_scalar(A, B):
    logger.debug("GEMS_EVAS NE SCALAR")
    return _evas_ne_func_scalar(A, B)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False],
    promotion_methods=[(0, "ALWAYS_BOOL")],
    config=_word_config,
)
@triton.jit
def _compare_integer(a0, a1, b0, b1, operation: tl.constexpr):
    return compare_words(a0, a1, b0, b1, operation)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False, False, False, False],
    promotion_methods=[(0, "ALWAYS_BOOL")],
    config=_word_config,
)
@triton.jit
def _compare_float(
    a0,
    a1,
    b0,
    b1,
    operation: tl.constexpr,
    a_is_int64: tl.constexpr,
    b_is_int64: tl.constexpr,
    common: tl.constexpr,
):
    a = fp32_from_words(a0, a1) if a_is_int64 else a0.to(tl.float32)
    b = fp32_from_words(b0, b1) if b_is_int64 else b0.to(tl.float32)
    a, b = a.to(common).to(tl.float32), b.to(common).to(tl.float32)
    if operation == "eq":
        return a == b
    if operation == "ne":
        return a != b
    if operation == "lt":
        return a < b
    if operation == "le":
        return a <= b
    if operation == "gt":
        return a > b
    return a >= b


def _compare(a, b, operation, fallback):
    if not has_int64_tensor(a, b):
        return fallback(a, b)
    dtype = torch.result_type(a, b)
    if dtype.is_complex or dtype == torch.float64:
        return fallback(a, b)
    tensors = [x for x in (a, b) if isinstance(x, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type == "lpu"), None)
    if device is None:
        return fallback(a, b)
    floating = dtype.is_floating_point

    def operand(value):
        if isinstance(value, torch.Tensor):
            if value.device != device and not (
                value.device.type == "cpu" and value.ndim == 0
            ):
                raise RuntimeError("Expected all tensors to be on the same device")
            return value.to(
                device=device, dtype=value.dtype if floating else torch.int64
            )
        return torch.tensor(
            value, dtype=torch.float32 if floating else torch.int64, device=device
        )

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    a, b = _expand_contiguous(a, shape), _expand_contiguous(b, shape)
    result = torch.empty(shape, dtype=torch.bool, device=device)
    if not result.numel():
        return result
    inputs = [*_words(a, shape), *_words(b, shape)]
    if floating:
        common = {
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[dtype]
        _launch(
            _compare_float,
            inputs,
            (operation, a.dtype == torch.int64, b.dtype == torch.int64, common),
            [_buffer(result, shape)],
            shape,
        )
    else:
        _launch(_compare_integer, inputs, (operation,), [_buffer(result, shape)], shape)
    return result


def eq(a, b):
    return _compare(a, b, "eq", _eq)


def eq_scalar(a, b):
    return _compare(a, b, "eq", _eq_scalar)


def ne(a, b):
    return _compare(a, b, "ne", _ne)


def ne_scalar(a, b):
    return _compare(a, b, "ne", _ne_scalar)


def gt(a, b):
    return _compare(a, b, "gt", _gt)


def gt_scalar(a, b):
    return _compare(a, b, "gt", _gt_scalar)


def ge(a, b):
    return _compare(a, b, "ge", _ge)


def ge_scalar(a, b):
    return _compare(a, b, "ge", _ge_scalar)


def lt(a, b):
    return _compare(a, b, "lt", _lt)


def lt_scalar(a, b):
    return _compare(a, b, "lt", _lt_scalar)


def le(a, b):
    return _compare(a, b, "le", _le)


def le_scalar(a, b):
    return _compare(a, b, "le", _le_scalar)


def equal(a, b):
    if not has_int64_tensor(a, b):
        return _equal(a, b)
    if a.shape != b.shape:
        return False
    return bool(eq(a, b).all().item())
