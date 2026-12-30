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

from flag_gems.utils.arithmetic_contracts import (
    normalize_binary_devices,
    validate_alpha,
)

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func(x, y, alpha, inplace):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[True, False, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_tensor_scalar(x, y, alpha, inplace):
    return x + y * alpha


@pointwise_dynamic(
    is_tensor=[False, True, False, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def add_func_scalar_tensor(x, y, alpha, inplace):
    return x + y * alpha


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _add_backward_scale_kernel(grad_output, alpha):
    return grad_output * alpha


class _AddFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, other, alpha):
        ctx.self_dtype = input.dtype
        ctx.other_dtype = other.dtype
        ctx.alpha = alpha
        return _add_core(input, other, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        grad_self = grad_other = None
        if ctx.needs_input_grad[0]:
            grad_self = (
                grad_output.to(ctx.self_dtype)
                if grad_output.dtype != ctx.self_dtype
                else grad_output
            )
        if ctx.needs_input_grad[1]:
            if grad_output.is_complex():
                # pointwise_dynamic cannot lower complex32; scale in torch for
                # the interleaved complex gradient.
                scaled = grad_output * ctx.alpha
            else:
                scaled = torch.empty_like(grad_output)
                _add_backward_scale_kernel(grad_output, ctx.alpha, out0=scaled)
            grad_other = (
                scaled.to(ctx.other_dtype)
                if scaled.dtype != ctx.other_dtype
                else scaled
            )
        return grad_self, grad_other, None


def add(A, B, *, alpha=1):
    logger.debug("GEMS_TSINGMICRO_TX81 ADD")
    validate_alpha(A, B, alpha)
    A, B = normalize_binary_devices(A, B)
    if (
        torch.is_grad_enabled()
        and isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and (A.requires_grad or B.requires_grad)
    ):
        return _AddFunction.apply(A, B, alpha)
    return _add_core(A, B, alpha=alpha)


def _add_core(A, B, *, alpha=1):
    logger.debug("GEMS_TSINGMICRO_TX81 ADD")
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
            out_real = add_func(Ar, Br, alpha, False)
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
            out_real = add_func(Ar, Br, alpha, False)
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
            out_real = add_func(Ar, Br, alpha, False)
            return torch.view_as_complex(out_real).to(torch.result_type(A, B))
    elif isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        return add_func(A, B, alpha, False)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha, False)
    elif isinstance(B, torch.Tensor):
        return add_func_scalar_tensor(A, B, alpha, False)
    else:
        return torch.tensor(A + B * alpha)


def add_(A, B, *, alpha=1):
    logger.debug("GEMS_TSINGMICRO_TX81 ADD_")
    validate_alpha(A, B, alpha, inplace=True)
    A, B = normalize_binary_devices(A, B, inplace=True)
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        return add_func(A, B, alpha, True, out0=A)
    elif isinstance(A, torch.Tensor):
        return add_func_tensor_scalar(A, B, alpha, True, out0=A)
    # elif isinstance(B, torch.Tensor):
    #     return add_func_scalar_tensor(A, B, alpha, out0=A)
    else:
        raise ValueError("Unreachable.")
