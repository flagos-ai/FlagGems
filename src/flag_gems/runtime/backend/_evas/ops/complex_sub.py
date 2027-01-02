"""Complex subtraction with component pointers into owned complex allocations."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

from ..utils.complex import component_buffers
from .wide_arithmetic import _buffer, _launch, _validate_out, _word_config, to_fp32


@pointwise_dynamic(
    is_tensor=[
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ],
    promotion_methods=[((0, 1, 2, 3), "DEFAULT"), ((0, 1, 2, 3), "DEFAULT")],
    num_outputs=2,
    config=_word_config,
)
@triton.jit
def _subtract_components(
    ar,
    ai,
    br,
    bi,
    alpha_real,
    alpha_imag,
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
        ar, ai = (-ar, -ai)
    if B_NEG:
        br, bi = (-br, -bi)
    real = ar - (br * alpha_real - bi * alpha_imag)
    imag = ai - (bi * alpha_real + br * alpha_imag)
    if OUT_CONJ:
        imag = -imag
    if OUT_NEG:
        real, imag = (-real, -imag)
    return (real, imag)


def complex_sub(a, b, *, alpha=1, out=None):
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
        if value.device != device and (
            not (value.device.type == "cpu" and value.ndim == 0)
        ):
            raise RuntimeError("Expected all tensors to be on the same device")
    if isinstance(alpha, bool):
        raise RuntimeError("Boolean alpha only supported for Boolean results.")
    alpha = complex(alpha)
    real_dtype = torch.float16 if dtype == torch.complex32 else torch.float32

    def operand(value):
        if isinstance(value, torch.Tensor):
            value = value.to(device)
            if value.dtype == torch.int64:
                value = value.contiguous()
                negative = value.is_neg()
                converted = to_fp32(value)
                return torch._neg_view(converted) if negative else converted
            return value
        return torch.tensor(
            value, dtype=dtype if isinstance(value, complex) else real_dtype
        ).to(device)

    a, b = (operand(a), operand(b))
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, dtype, device)
        for value in (a, b):
            if torch._C._overlaps(out, value) and (
                out.shape != value.shape
                or out.stride() != value.stride()
                or out.storage_offset() != value.storage_offset()
            ):
                raise RuntimeError("subtraction output has unsupported partial overlap")
    result = out if out is not None else torch.empty(shape, dtype=dtype, device=device)
    if result.numel():

        def buffers(value):
            if value.is_complex():
                return component_buffers(value, shape)
            real = _buffer(value, shape)
            return (real, _buffer(value, shape))

        _launch(
            _subtract_components,
            [*buffers(a), *buffers(b)],
            (
                alpha.real,
                alpha.imag,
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
