"""Complex true division through owned real-component buffers."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

from ..utils.complex import component_buffers
from ..utils.int64 import fp32_from_words
from .wide_arithmetic import (
    _buffer,
    _launch,
    _validate_out,
    _word_config,
    _words,
    to_fp32,
)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "INT_TO_FLOAT")], config=_word_config
)
@triton.jit
def _negative_integer_component(low, high):
    low, high = low.to(tl.uint32), high.to(tl.uint32)
    high = ~high + (low == 0).to(tl.uint32)
    low = ~low + 1
    return fp32_from_words(low, high)


@pointwise_dynamic(
    is_tensor=[True, True, True, True] + [False] * 9,
    promotion_methods=[((0, 1, 2, 3), "DEFAULT"), ((0, 1, 2, 3), "DEFAULT")],
    num_outputs=2,
    config=_word_config,
)
@triton.jit
def _divide_components(
    ar,
    ai,
    br,
    bi,
    A_COMPLEX: tl.constexpr,
    B_COMPLEX: tl.constexpr,
    A_CONJ: tl.constexpr,
    B_CONJ: tl.constexpr,
    A_NEG: tl.constexpr,
    B_NEG: tl.constexpr,
    OUT_CONJ: tl.constexpr,
    OUT_NEG: tl.constexpr,
    COMMON: tl.constexpr,
):
    ar = ar.to(COMMON).to(tl.float32)
    ai = ai.to(COMMON).to(tl.float32) if A_COMPLEX else 0.0
    br = br.to(COMMON).to(tl.float32)
    bi = bi.to(COMMON).to(tl.float32) if B_COMPLEX else 0.0
    if A_CONJ:
        ai = -ai
    if B_CONJ:
        bi = -bi
    if A_NEG:
        ar, ai = -ar, -ai
    if B_NEG:
        br, bi = -br, -bi
    # Keep the original Smith division formula and branch order.
    abs_br = tl.abs(br)
    abs_bi = tl.abs(bi)
    use_br = abs_br >= abs_bi
    ratio1 = tl.where(br == 0, 0.0, bi / br)
    denom1 = br + bi * ratio1
    real1 = (ar + ai * ratio1) / denom1
    imag1 = (ai - ar * ratio1) / denom1
    ratio2 = tl.where(bi == 0, 0.0, br / bi)
    denom2 = bi + br * ratio2
    real2 = (ar * ratio2 + ai) / denom2
    imag2 = (ai * ratio2 - ar) / denom2
    real = tl.where(use_br, real1, real2)
    imag = tl.where(use_br, imag1, imag2)
    if OUT_CONJ:
        imag = -imag
    if OUT_NEG:
        real, imag = -real, -imag
    return real, imag


def complex_true_divide(a, b, *, out=None):
    complex_input = lambda value: isinstance(value, complex) or (
        isinstance(value, torch.Tensor) and value.is_complex()
    )
    if not (complex_input(a) or complex_input(b)):
        return NotImplemented
    dtype = torch.result_type(a, b)
    if dtype not in (torch.complex32, torch.complex64):
        return NotImplemented
    tensors = [value for value in (a, b) if isinstance(value, torch.Tensor)]
    device = next(
        (value.device for value in tensors if value.device.type == "lpu"), None
    )
    if device is None:
        return NotImplemented
    for value in tensors:
        if value.device != device and not (
            value.device.type == "cpu" and value.ndim == 0
        ):
            raise RuntimeError("Expected all tensors to be on the same device")
    real_dtype = torch.float16 if dtype == torch.complex32 else torch.float32

    def operand(value):
        if not isinstance(value, torch.Tensor):
            return torch.tensor(
                value, dtype=dtype if isinstance(value, complex) else real_dtype
            ).to(device)
        if value.device.type == "cpu" and value.dtype != torch.int64:
            value = value.to(dtype=dtype if value.is_complex() else real_dtype)
        value = value.to(device)
        if value.dtype == torch.int64:
            negative = value.is_neg()
            if negative:
                value = torch._neg_view(value)
            value = value.contiguous()
            if negative:
                result = torch.empty(value.shape, dtype=torch.float32, device=device)
                if result.numel():
                    _launch(
                        _negative_integer_component,
                        list(_words(value, value.shape)),
                        (),
                        [_buffer(result, value.shape)],
                        value.shape,
                    )
                return result
            return to_fp32(value)
        return value

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, dtype, device)
        for value in (a, b):
            if torch._C._overlaps(out, value) and (
                out.shape != value.shape
                or out.stride() != value.stride()
                or out.storage_offset() != value.storage_offset()
            ):
                raise RuntimeError("division output has unsupported partial overlap")
    result = out if out is not None else torch.empty(shape, dtype=dtype, device=device)
    if result.numel():

        def buffers(value):
            if value.is_complex():
                return component_buffers(value, shape)
            real = _buffer(value, shape)
            return real, _buffer(value, shape)

        _launch(
            _divide_components,
            [*buffers(a), *buffers(b)],
            (
                a.is_complex(),
                b.is_complex(),
                a.is_conj(),
                b.is_conj(),
                a.is_neg(),
                b.is_neg(),
                result.is_conj(),
                result.is_neg(),
                tl.float16 if real_dtype == torch.float16 else tl.float32,
            ),
            list(component_buffers(result)),
            shape,
        )
    return result
