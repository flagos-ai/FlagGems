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
    """sub backward: d/dA = grad, d/dB = -alpha * grad (each reduced to the
    operand's shape for broadcast inputs), matching ATen."""

    @staticmethod
    def forward(ctx, A, B, alpha):
        ctx.alpha = alpha
        ctx.save_for_backward(*[t for t in (A, B) if isinstance(t, torch.Tensor)])
        ctx.a_is_tensor = isinstance(A, torch.Tensor)
        ctx.b_is_tensor = isinstance(B, torch.Tensor)
        if ctx.a_is_tensor and ctx.b_is_tensor:
            ctx.a_shape, ctx.b_shape = A.shape, B.shape
            return sub_func(A, B, alpha)
        elif ctx.a_is_tensor:
            ctx.a_shape = A.shape
            return sub_func_tensor_scalar(A, B, alpha)
        else:
            ctx.b_shape = B.shape
            return sub_func_scalar_tensor(A, B, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        grad_A = grad_B = None
        if ctx.a_is_tensor and ctx.needs_input_grad[0]:
            grad_A = _reduce_to_shape(grad_output, ctx.a_shape)
        if ctx.b_is_tensor and ctx.needs_input_grad[1]:
            grad_B = -ctx.alpha * _reduce_to_shape(grad_output, ctx.b_shape)
        return grad_A, grad_B, None


def sub(A, B, *, alpha=1):
    logger.debug("GEMS SUB")
    validate_alpha(A, B, alpha, subtract=True)
    A, B = normalize_binary_devices(A, B)
    A_is_complex = (isinstance(A, torch.Tensor) and A.is_complex()) or isinstance(
        A, complex
    )
    B_is_complex = (isinstance(B, torch.Tensor) and B.is_complex()) or isinstance(
        B, complex
    )
    if A_is_complex or B_is_complex:
        if A_is_complex and B_is_complex:
            Ar = torch.view_as_real(A)
            Br = torch.view_as_real(B)
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = sub_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
        elif A_is_complex and not B_is_complex:
            Ar = torch.view_as_real(A)
            if isinstance(B, torch.Tensor):
                Br = torch.view_as_real(B.to(A.dtype))
            else:
                Br = torch.view_as_real(
                    torch.tensor(B, dtype=A.dtype, device=A.device).expand_as(A)
                )
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = sub_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
        else:
            Br = torch.view_as_real(B)
            if isinstance(A, torch.Tensor):
                Ar = torch.view_as_real(A.to(B.dtype))
            else:
                Ar = torch.view_as_real(
                    torch.tensor(A, dtype=B.dtype, device=B.device).expand_as(B)
                )
            common_dtype = torch.promote_types(Ar.dtype, Br.dtype)
            Ar, Br = Ar.to(common_dtype), Br.to(common_dtype)
            out_real = sub_func(Ar, Br, alpha)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
    elif isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
            return _Sub.apply(A, B, alpha)
        return sub_func(A, B, alpha)
    elif isinstance(A, torch.Tensor):
        return sub_func_tensor_scalar(A, B, alpha)
    elif isinstance(B, torch.Tensor):
        return sub_func_scalar_tensor(A, B, alpha)
    else:
        # Both scalar
        return torch.tensor(A - B * alpha)


def sub_(A, B, *, alpha=1):
    logger.debug("GEMS SUB_")
    validate_alpha(A, B, alpha, inplace=True, subtract=True)
    A, B = normalize_binary_devices(A, B, inplace=True)
    if isinstance(B, torch.Tensor):
        return sub_func(A, B, alpha, out0=A)
    else:
        return sub_func_tensor_scalar(A, B, alpha, out0=A)
