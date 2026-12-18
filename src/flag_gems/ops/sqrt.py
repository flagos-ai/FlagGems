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
import triton.language as tl
from torch.autograd.function import once_differentiable

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sqrt_func(x):
    if x.dtype != tl.float64:
        x = x.to(tl.float32)
    return tl.sqrt(x)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _sqrt_backward_kernel(grad, result):
    dtype = result.dtype
    if dtype != tl.float64:
        result = result.to(tl.float32)
        grad = grad.to(tl.float32)
    # Native autograd evaluates grad / (2 * result): materializing that
    # denominator rounds (and can overflow) in the result's original dtype.
    denominator = (2 * result).to(dtype)
    return grad / denominator


def sqrt_backward(grad_output, result):
    """Return ``grad_output / (2 * result)`` for real ``result = sqrt(input)``.

    Like the forward kernel, complex tensors are not supported. Shapes and
    dtypes must match; strided, expanded and empty tensors are supported.
    """
    logger.debug("GEMS SQRT_BACKWARD")
    if grad_output.is_complex() or result.is_complex():
        raise NotImplementedError("FlagGems sqrt_backward supports real tensors only")
    if grad_output.shape != result.shape or grad_output.dtype != result.dtype:
        raise ValueError("sqrt_backward expects matching shapes and dtypes")
    if grad_output.device != result.device or not result.is_floating_point():
        raise ValueError("sqrt_backward expects floating tensors on the same device")
    return _sqrt_backward_kernel(grad_output, result)


class _Sqrt(torch.autograd.Function):
    """Real sqrt with native saved-output semantics; first-order gradients only."""

    @staticmethod
    def forward(ctx, A, forward):
        result = forward(A)
        # ATen saves the output, not the input. Besides avoiding recomputation,
        # this preserves rounding and detects in-place edits to the result.
        ctx.save_for_backward(result)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        return sqrt_backward(grad_output, result), None


def _sqrt(A, forward):
    if A.is_complex():
        raise NotImplementedError("FlagGems sqrt supports real tensors only")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Sqrt.apply(A, forward)
    return forward(A)


def sqrt(A):
    logger.debug("GEMS SQRT")
    return _sqrt(A, sqrt_func)


def sqrt_(A):
    logger.debug("GEMS SQRT_")
    sqrt_func(A, out0=A)
    return A
