"""Add/sub for int64 tensors without narrowing their storage or values."""

from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.shape_utils import (
    MemOverlap,
    broadcasted_stride,
    has_internal_overlapping,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import fp32_from_words, mul_words, scaled_add_words
from ..utils.pointwise_dynamic import _coalesce
from .fill import _fill_int64_inplace
from .fill import fill_scalar_ as _fill_scalar_inplace

_word_config = replace(get_codegen_config(), max_tile_size=1024, prefer_1d_tile=True)


def scalar_device_tensor(
    value, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Materialize a 0-D scalar tensor on device without H2D copy."""
    if isinstance(value, torch.Tensor):
        value = value.item()
    out = torch.empty((1,), dtype=dtype, device=device)
    if dtype == torch.int64 and device.type == "lpu":
        _fill_int64_inplace(out, value)
    else:
        _fill_scalar_inplace(out, value)
    return out.reshape(())


def has_int64_tensor(a, b):
    return any(isinstance(x, torch.Tensor) and x.dtype == torch.int64 for x in (a, b))


def _validate_out(out, shape, dtype, device):
    if out.device != device:
        raise RuntimeError("Expected all tensors to be on the same device")
    if out.shape != shape:
        raise RuntimeError("output with shape does not match the broadcast shape")
    if not torch.can_cast(dtype, out.dtype):
        raise RuntimeError(
            f"result type {dtype} can't be cast to the desired output type {out.dtype}"
        )
    if has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError("output tensor has internal overlap")


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False, False, False],
    promotion_methods=[(0, "DEFAULT"), (0, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _integer_binary(
    a0,
    a1,
    b0,
    b1,
    alpha_low: tl.constexpr,
    alpha_high: tl.constexpr,
    subtract: tl.constexpr,
):
    return scaled_add_words(a0, a1, b0, b1, alpha_low, alpha_high, subtract)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False, False, False, False, False],
    promotion_methods=[(0, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _floating_binary(
    a0,
    a1,
    b0,
    b1,
    alpha,
    a_is_int64: tl.constexpr,
    b_is_int64: tl.constexpr,
    subtract: tl.constexpr,
    common_dtype: tl.constexpr,
):
    if a_is_int64:
        a = fp32_from_words(a0, a1)
    else:
        a = a0.to(tl.float32)
    if b_is_int64:
        b = fp32_from_words(b0, b1)
    else:
        b = b0.to(tl.float32)
    # ATen first converts operands to the common dtype, then uses fp32
    # opmath for half/bfloat16. Preserve that conversion before scaling.
    a = a.to(common_dtype).to(tl.float32)
    b = b.to(common_dtype).to(tl.float32)
    if subtract:
        return a - b * alpha
    return a + b * alpha


@pointwise_dynamic(
    is_tensor=[True, True, True, True],
    promotion_methods=[(0, "DEFAULT"), (0, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _integer_mul(a0, a1, b0, b1):
    return mul_words(a0, a1, b0, b1)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False, False, False],
    promotion_methods=[(0, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _floating_mul(
    a0,
    a1,
    b0,
    b1,
    a_is_int64: tl.constexpr,
    b_is_int64: tl.constexpr,
    common_dtype: tl.constexpr,
):
    if a_is_int64:
        a = fp32_from_words(a0, a1)
    else:
        a = a0.to(tl.float32)
    if b_is_int64:
        b = fp32_from_words(b0, b1)
    else:
        b = b0.to(tl.float32)
    a = a.to(common_dtype).to(tl.float32)
    b = b.to(common_dtype).to(tl.float32)
    return a * b


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, "INT_TO_FLOAT")],
    config=_word_config,
)
@triton.jit
def _convert_float(low, high):
    return fp32_from_words(low, high)


def _buffer(tensor, shape, word=None):
    strides = tensor.stride()
    if word is not None:
        strides = tuple(2 * s for s in strides)
    return StridedBuffer(
        tensor,
        shape=shape,
        strides=broadcasted_stride(tensor.shape, strides, shape),
        dtype=torch.int32 if word is not None else tensor.dtype,
        offset=word or 0,
    )


def _words(tensor, shape):
    if tensor.dtype == torch.int64:
        return (_buffer(tensor, shape, 0), _buffer(tensor, shape, 1))
    return (_buffer(tensor, shape), _buffer(tensor, shape))


@triton.jit
def _broadcast_int64_scalar(source, out, n, BLOCK: tl.constexpr):
    low, high = tl.load(source), tl.load(source + 1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offsets, tl.where((offsets & 1) == 0, low, high), offsets < n)


def _expand_contiguous(tensor, shape):
    # Avoid creating a redundant view below Autograd: it can discard the
    # Python base of a slice, which the bridge needs to preserve its storage.
    # Native scalar-i64 expand/contiguous does not have a working SDK kernel.
    # Load its two words as scalars, then broadcast them on the device.
    if tensor.dtype == torch.int64 and tensor.numel() == 1 and tensor.shape != shape:
        result = torch.empty(shape, dtype=torch.int64, device=tensor.device)
        if result.numel():
            source = StridedBuffer(tensor, shape=(2,), strides=(1,), dtype=torch.int32)
            words = StridedBuffer(
                result, shape=(2 * result.numel(),), strides=(1,), dtype=torch.int32
            )
            _broadcast_int64_scalar[(triton.cdiv(words.numel(), 1024),)](
                source, words, words.numel(), BLOCK=1024
            )
        return result
    if tensor.shape != shape:
        tensor = tensor.expand(shape)
    return tensor.contiguous()


def _launch(function, inputs, scalars, outputs, shape):
    buffers = [*inputs, *outputs]
    if not shape:
        shape = (1,)
        for buffer in buffers:
            buffer.shape, buffer._strides, buffer.ndim = shape, (1,), 1
    shape, strides = _coalesce(shape, [b.stride() for b in buffers])
    for buffer, stride in zip(buffers, strides):
        buffer.shape, buffer._strides, buffer.ndim = shape, stride, len(shape)
    # The views already have the broadcast task shape. Calling the generated
    # wrapper directly retains their word offsets and their owning i64 root.
    function.instantiate(len(shape))(
        *inputs, *scalars, **{f"out{i}": out for i, out in enumerate(outputs)}
    )


def to_fp32(tensor):
    """Read an i64 Tensor as full values instead of the native cast's low word."""
    assert tensor.dtype == torch.int64
    tensor = tensor.contiguous()
    result = torch.empty(tensor.shape, dtype=torch.float32, device=tensor.device)
    if result.numel():
        shape = tensor.shape
        _launch(
            _convert_float,
            list(_words(tensor, shape)),
            (),
            [_buffer(result, shape)],
            shape,
        )
    return result


def binary(a, b, *, alpha, subtract, out=None):
    result_dtype = torch.result_type(a, b)
    if result_dtype.is_complex or result_dtype == torch.float64:
        return NotImplemented
    tensors = [x for x in (a, b) if isinstance(x, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type == "lpu"), None)
    if device is None:
        return NotImplemented
    for tensor in tensors:
        if tensor.device != device and not (
            tensor.device.type == "cpu" and tensor.ndim == 0
        ):
            raise RuntimeError("Expected all tensors to be on the same device")
    if out is not None and not torch.can_cast(result_dtype, out.dtype):
        raise RuntimeError(
            f"result type {result_dtype} can't be cast to the desired output type {out.dtype}"
        )
    if isinstance(alpha, bool):
        raise RuntimeError("Boolean alpha only supported for Boolean results.")
    if subtract and any(
        isinstance(x, bool) or (isinstance(x, torch.Tensor) and x.dtype == torch.bool)
        for x in (a, b)
    ):
        raise RuntimeError("Subtraction with a bool tensor is not supported")
    floating = result_dtype.is_floating_point
    if not floating and not isinstance(alpha, int):
        raise RuntimeError(
            "For integral input tensors, argument alpha must not be a floating point number."
        )
    if not floating and not -(2**63) <= alpha < 2**63:
        raise RuntimeError("value cannot be converted to type int64_t without overflow")
    if floating and isinstance(alpha, complex):
        raise RuntimeError(
            "For non-complex input tensors, argument alpha must not be a complex number."
        )

    def operand(value):
        if isinstance(value, torch.Tensor):
            dtype = value.dtype if floating else torch.int64
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, dtype, device)
            return value.to(device=device, dtype=dtype)
        return scalar_device_tensor(
            value, torch.float32 if floating else torch.int64, device
        )

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, result_dtype, device)
    # The SDK cannot copy a two-dimensional interleaved word view. Materialize
    # broadcasting/transpose on the device, then use linear word accesses.
    a = _expand_contiguous(a, shape)
    b = _expand_contiguous(b, shape)
    direct_out = (
        out is not None
        and out.is_contiguous()
        and (floating or out.dtype == torch.int64)
    )
    result = (
        out if direct_out else torch.empty(shape, dtype=result_dtype, device=device)
    )
    if result.numel() == 0:
        return out if out is not None else result
    inputs = [*_words(a, shape), *_words(b, shape)]
    if floating:
        common_dtype = {
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[result_dtype]
        _launch(
            _floating_binary,
            inputs,
            (
                float(alpha),
                a.dtype == torch.int64,
                b.dtype == torch.int64,
                subtract,
                common_dtype,
            ),
            [_buffer(result, shape)],
            shape,
        )
    else:
        _launch(
            _integer_binary,
            inputs,
            (alpha & 0xFFFFFFFF, (alpha >> 32) & 0xFFFFFFFF, subtract),
            list(_words(result, shape)),
            shape,
        )
    if out is not None and not direct_out:
        out.copy_(result.to(out.dtype))
        return out
    return result


def mul_binary(a, b, *, out=None):
    result_dtype = torch.result_type(a, b)
    if result_dtype.is_complex or result_dtype == torch.float64:
        return NotImplemented
    tensors = [x for x in (a, b) if isinstance(x, torch.Tensor)]
    device = next((x.device for x in tensors if x.device.type == "lpu"), None)
    if device is None:
        return NotImplemented
    for tensor in tensors:
        if tensor.device != device and not (
            tensor.device.type == "cpu" and tensor.ndim == 0
        ):
            raise RuntimeError("Expected all tensors to be on the same device")
    if out is not None and not torch.can_cast(result_dtype, out.dtype):
        raise RuntimeError(
            f"result type {result_dtype} can't be cast to the desired output type {out.dtype}"
        )
    floating = result_dtype.is_floating_point

    def operand(value):
        if isinstance(value, torch.Tensor):
            dtype = value.dtype if floating else torch.int64
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, dtype, device)
            return value.to(device=device, dtype=dtype)
        return scalar_device_tensor(
            value, torch.float32 if floating else torch.int64, device
        )

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, result_dtype, device)
    a = _expand_contiguous(a, shape)
    b = _expand_contiguous(b, shape)
    direct_out = (
        out is not None
        and out.is_contiguous()
        and (floating or out.dtype == torch.int64)
    )
    result = (
        out if direct_out else torch.empty(shape, dtype=result_dtype, device=device)
    )
    if result.numel() == 0:
        return out if out is not None else result
    inputs = [*_words(a, shape), *_words(b, shape)]
    if floating:
        common_dtype = {
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[result_dtype]
        _launch(
            _floating_mul,
            inputs,
            (a.dtype == torch.int64, b.dtype == torch.int64, common_dtype),
            [_buffer(result, shape)],
            shape,
        )
    else:
        _launch(
            _integer_mul,
            inputs,
            (),
            list(_words(result, shape)),
            shape,
        )
    if out is not None and not direct_out:
        out.copy_(result.to(out.dtype))
        return out
    return result
