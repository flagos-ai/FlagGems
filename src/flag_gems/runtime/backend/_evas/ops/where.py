"""Selection that preserves i64 storage and floating common-dtype conversion."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.where import where_self_out as _generic_where
from flag_gems.utils import pointwise_dynamic

from ..utils.int64 import fp32_from_words
from .wide_arithmetic import (
    _buffer,
    _expand_contiguous,
    _launch,
    _validate_out,
    _word_config,
    _words,
    has_int64_tensor,
    scalar_device_tensor,
)

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, True],
    promotion_methods=[(1, "DEFAULT"), (1, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _where_words(condition, a0, a1, b0, b1):
    return tl.where(condition, a0, b0), tl.where(condition, a1, b1)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, True, False, False, False],
    promotion_methods=[(1, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _where_float(
    condition,
    a0,
    a1,
    b0,
    b1,
    a_is_int64: tl.constexpr,
    b_is_int64: tl.constexpr,
    common: tl.constexpr,
):
    a = fp32_from_words(a0, a1) if a_is_int64 else a0.to(tl.float32)
    b = fp32_from_words(b0, b1) if b_is_int64 else b0.to(tl.float32)
    return tl.where(condition, a.to(common), b.to(common))


def _normalize_evas_input(value):
    if (
        isinstance(value, torch.Tensor)
        and value.device.type == "lpu"
        and (not value.is_contiguous() or value.storage_offset() != 0)
    ):
        if value.numel() == 0:
            return torch.empty(value.shape, dtype=value.dtype, device=value.device)
        return value.clone(memory_format=torch.contiguous_format)
    return value


def _generic_where_evas(condition, self, other, out=None):
    condition = _normalize_evas_input(condition)
    self = _normalize_evas_input(self)
    other = _normalize_evas_input(other)
    if (
        out is not None
        and out.device.type == "lpu"
        and (not out.is_contiguous() or out.storage_offset() != 0)
    ):
        work_out = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        _generic_where(condition, self, other, out=work_out)
        out.copy_(work_out)
        return out
    return _generic_where(condition, self, other, out=out)


def where_self_out(condition, self, other, out=None):
    logger.debug("GEMS_EVAS WHERE_SELF_OUT")
    dtype = torch.result_type(self, other)
    if not (has_int64_tensor(self, other) or dtype == torch.int64):
        return _generic_where_evas(condition, self, other, out=out)
    if dtype.is_complex or dtype == torch.float64:
        return _generic_where_evas(condition, self, other, out=out)
    tensors = [x for x in (condition, self, other) if isinstance(x, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type == "lpu"), None)
    if device is None:
        return _generic_where_evas(condition, self, other, out=out)
    floating = dtype.is_floating_point

    def operand(value, target=None):
        target_dtype = target or (torch.float32 if floating else torch.int64)
        if isinstance(value, torch.Tensor):
            if value.device != device and not (
                value.device.type == "cpu" and value.ndim == 0
            ):
                raise RuntimeError("Expected all tensors to be on the same device")
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, target or value.dtype, device)
            return value.to(device=device, dtype=target or value.dtype)
        return scalar_device_tensor(value, target_dtype, device)

    condition = operand(condition)
    if condition.dtype != torch.bool:
        raise RuntimeError("where expected condition to be a boolean tensor")
    a, b = operand(self, None if floating else torch.int64), operand(
        other, None if floating else torch.int64
    )
    shape = torch.broadcast_shapes(condition.shape, a.shape, b.shape)
    if out is not None and out.dtype != dtype:
        raise RuntimeError(f"Expected out type to be {dtype}, but got {out.dtype}")
    if out is not None:
        _validate_out(out, shape, dtype, device)
    condition = _expand_contiguous(condition, shape)
    a, b = _expand_contiguous(a, shape), _expand_contiguous(b, shape)
    direct = out is not None and out.is_contiguous()
    result = out if direct else torch.empty(shape, dtype=dtype, device=device)
    if result.numel():
        inputs = [_buffer(condition, shape), *_words(a, shape), *_words(b, shape)]
        if floating:
            common = {
                torch.float16: tl.float16,
                torch.bfloat16: tl.bfloat16,
                torch.float32: tl.float32,
            }[dtype]
            _launch(
                _where_float,
                inputs,
                (a.dtype == torch.int64, b.dtype == torch.int64, common),
                [_buffer(result, shape)],
                shape,
            )
        else:
            _launch(_where_words, inputs, (), list(_words(result, shape)), shape)
    if out is not None and not direct:
        out.copy_(result)
        return out
    return result


def where_self(condition, self, other):
    logger.debug("GEMS_EVAS WHERE_SELF")
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS_EVAS WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS_EVAS WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
