# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.arithmetic_contracts import (
    normalize_binary_devices,
    validate_alpha,
)
from flag_gems.utils.pointwise_dynamic import ComplexMode

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def sub_func(x, y, alpha):
    return x - y * alpha


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def sub_func_tensor_scalar(x, y, alpha):
    return x - y * alpha


@pointwise_dynamic(
    is_tensor=[False, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def sub_func_scalar_tensor(x, y, alpha):
    return x - y * alpha


# Register complex support (elementwise)
sub_func.register_complex(mode=ComplexMode.ELEMENTWISE)
sub_func_tensor_scalar.register_complex(
    mode=ComplexMode.ELEMENTWISE, tensorize_scalars=True, fallback_target=sub_func
)
sub_func_scalar_tensor.register_complex(
    mode=ComplexMode.ELEMENTWISE, tensorize_scalars=True, fallback_target=sub_func
)


@pointwise_dynamic(
    is_tensor=[True, True, True, True, False, False],
    promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
)
@triton.jit
def sub_complex_func(ar, ai, br, bi, alpha_real, alpha_imag):
    # torch.sub computes a complex product for B * alpha, not two independent
    # real multiplications of the interleaved components.
    real = ar - (br * alpha_real - bi * alpha_imag)
    imag = ai - (br * alpha_imag + bi * alpha_real)
    return real, imag


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False],
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")],
)
@triton.jit
def sub_complex_real_b_func(ar, ai, br, alpha_real, alpha_imag):
    return ar - br * alpha_real, ai - br * alpha_imag


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False],
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")],
)
@triton.jit
def sub_complex_real_a_func(ar, br, bi, alpha_real, alpha_imag):
    real = ar - (br * alpha_real - bi * alpha_imag)
    imag = -(br * alpha_imag + bi * alpha_real)
    return real, imag


def _sub_complex_forward(A, B, alpha):
    result_dtype = torch.result_type(A, B)
    real_dtype = torch.empty((), dtype=result_dtype).real.dtype
    device = A.device if isinstance(A, torch.Tensor) else B.device
    a_complex = (isinstance(A, torch.Tensor) and A.is_complex()) or isinstance(
        A, complex
    )
    b_complex = (isinstance(B, torch.Tensor) and B.is_complex()) or isinstance(
        B, complex
    )

    def as_operand(value, is_complex):
        if isinstance(value, torch.Tensor):
            if is_complex:
                return torch.view_as_real(value.to(result_dtype))
            return value.to(real_dtype)
        dtype = result_dtype if is_complex else real_dtype
        value = torch.tensor(
            complex(value) if is_complex else value, dtype=dtype, device=device
        )
        return torch.view_as_real(value) if is_complex else value

    A = as_operand(A, a_complex)
    B = as_operand(B, b_complex)
    shape = torch.broadcast_shapes(
        A.shape[:-1] if a_complex else A.shape,
        B.shape[:-1] if b_complex else B.shape,
    )
    out = torch.empty((*shape, 2), dtype=real_dtype, device=device)
    alpha = complex(alpha)

    def parts(value, is_complex):
        if not is_complex:
            return value
        if value.ndim == 1:
            return value[0], value[1]
        real, imag = value[..., 0], value[..., 1]
        if value.device.type == "npu":
            # Ascend ND pointwise tiles mis-read stride-2 component views.
            real, imag = real.contiguous(), imag.contiguous()
        return real, imag

    ar, ai = parts(A, a_complex) if a_complex else (A, None)
    br, bi = parts(B, b_complex) if b_complex else (B, None)
    out0, out1 = (out[0], out[1]) if out.ndim == 1 else (out[..., 0], out[..., 1])
    kwargs = dict(out0=out0, out1=out1)
    if a_complex and b_complex:
        sub_complex_func(ar, ai, br, bi, alpha.real, alpha.imag, **kwargs)
    elif a_complex:
        sub_complex_real_b_func(ar, ai, B, alpha.real, alpha.imag, **kwargs)
    else:
        sub_complex_real_a_func(A, br, bi, alpha.real, alpha.imag, **kwargs)
    return torch.view_as_complex(out)


def _reduce_to_shape(grad, shape):
    """Reduce a broadcast gradient down to the original operand shape."""
    extra = grad.ndim - len(shape)
    if extra > 0:
        grad = grad.sum(dim=tuple(range(extra)))
    dims = [i for i, s in enumerate(shape) if s == 1 and grad.shape[i] != 1]
    if dims:
        grad = grad.sum(dim=tuple(dims), keepdim=True)
    return grad.reshape(shape)


class _Sub(torch.autograd.Function):
    """Subtraction with native ATen gradient semantics for every operand form."""

    @staticmethod
    def forward(ctx, A, B, alpha):
        ctx.alpha = alpha
        ctx.a_is_tensor = isinstance(A, torch.Tensor)
        ctx.b_is_tensor = isinstance(B, torch.Tensor)
        if ctx.a_is_tensor:
            ctx.a_shape, ctx.a_dtype = A.shape, A.dtype
        if ctx.b_is_tensor:
            ctx.b_shape, ctx.b_dtype = B.shape, B.dtype
        return _sub_forward(A, B, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        grad_A = grad_B = None
        if ctx.a_is_tensor and ctx.needs_input_grad[0]:
            grad_A = _reduce_to_shape(grad_output, ctx.a_shape).to(ctx.a_dtype)
        if ctx.b_is_tensor and ctx.needs_input_grad[1]:
            # For complex operands ATen multiplies by conj(alpha). For real
            # alpha this is the same scalar factor; validate_alpha has already
            # rejected complex alpha for entirely real computations.
            alpha = ctx.alpha.conjugate()
            grad_B = (-alpha * _reduce_to_shape(grad_output, ctx.b_shape)).to(
                ctx.b_dtype
            )
        return grad_A, grad_B, None


def sub_backward(grad_output, a=None, b=None, *, alpha=1):
    """Return the operand gradients for ``sub`` from an upstream gradient."""
    logger.debug("GEMS SUB_BACKWARD")
    grad_a = grad_b = None
    if a is not None:
        grad_a = _reduce_to_shape(grad_output, a.shape).to(a.dtype)
    if b is not None:
        alpha_conj = alpha.conjugate() if isinstance(alpha, complex) else alpha
        grad_b = (-alpha_conj * _reduce_to_shape(grad_output, b.shape)).to(b.dtype)
    return grad_a, grad_b


def _sub_forward(A, B, alpha):
    if (
        (isinstance(A, torch.Tensor) and A.is_complex())
        or (isinstance(B, torch.Tensor) and B.is_complex())
        or isinstance(A, complex)
        or isinstance(B, complex)
    ):
        return _sub_complex_forward(A, B, alpha)
    if isinstance(A, torch.Tensor) and A.device.type == "npu" and not A.is_contiguous():
        A = A.contiguous()
    if isinstance(B, torch.Tensor) and B.device.type == "npu" and not B.is_contiguous():
        B = B.contiguous()
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return sub_func(A, B, alpha)
    if isinstance(A, torch.Tensor):
        return sub_func_tensor_scalar(A, B, alpha)
    if isinstance(B, torch.Tensor):
        return sub_func_scalar_tensor(A, B, alpha)
    # Both scalar.
    return torch.tensor(A - B * alpha)


def sub(A, B, *, alpha=1):
    logger.debug("GEMS SUB")
    validate_alpha(A, B, alpha, subtract=True)
    A, B = normalize_binary_devices(A, B)
    if torch.is_grad_enabled() and (
        (isinstance(A, torch.Tensor) and A.requires_grad)
        or (isinstance(B, torch.Tensor) and B.requires_grad)
    ):
        return _Sub.apply(A, B, alpha)
    return _sub_forward(A, B, alpha)


def sub_(A, B, *, alpha=1):
    logger.debug("GEMS SUB_")
    validate_alpha(A, B, alpha, inplace=True, subtract=True)
    A, B = normalize_binary_devices(A, B, inplace=True)
    if A.device.type == "npu" and (
        not A.is_contiguous() or (isinstance(B, torch.Tensor) and not B.is_contiguous())
    ):
        result = _sub_forward(
            A.contiguous(),
            B.contiguous() if isinstance(B, torch.Tensor) else B,
            alpha,
        )
        from flag_gems.ops.copy import copy_

        return copy_(A, result)
    if isinstance(B, torch.Tensor):
        return sub_func(A, B, alpha, out0=A)
    else:
        return sub_func_tensor_scalar(A, B, alpha, out0=A)
