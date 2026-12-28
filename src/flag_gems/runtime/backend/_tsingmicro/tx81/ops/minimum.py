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

from flag_gems.runtime import device

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 0, "DEFAULT")])
@triton.jit
def minimum_kernel(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    res = tl.minimum(X, Y)
    return tl.where(X != X, X, tl.where(Y != Y, Y, res))


@triton.jit
def _minimum_grad_values(grad, X, Y, IS_SELF: tl.constexpr):
    grad = grad.to(tl.float32)
    X = X.to(tl.float32)
    Y = Y.to(tl.float32)
    tie = X == Y
    if IS_SELF:
        return tl.where(X > Y, 0.0, tl.where(tie, grad * 0.5, grad))
    return tl.where(Y > X, 0.0, tl.where(tie, grad * 0.5, grad))


@pointwise_dynamic(
    is_tensor=[True, True, True], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def minimum_backward_self_kernel(grad, X, Y):
    return _minimum_grad_values(grad, X, Y, True)


@pointwise_dynamic(
    is_tensor=[True, True, True], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def minimum_backward_other_kernel(grad, X, Y):
    return _minimum_grad_values(grad, X, Y, False)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def minimum_backward_fused_kernel(grad, X, Y):
    return _minimum_grad_values(grad, X, Y, True), _minimum_grad_values(
        grad, X, Y, False
    )


def _match_operand(grad, operand):
    """Reduce a broadcast gradient and restore the operand's dtype."""
    if grad is None:
        return None
    if grad.shape != operand.shape:
        if grad.numel() == 0:
            return torch.zeros_like(operand)
        from flag_gems.ops.sum_to_size import sum_to_size

        grad = sum_to_size(grad, *operand.shape)
    if grad.dtype != operand.dtype:
        grad = grad.to(operand.dtype)
    return grad


def minimum_backward(grad_output, X, Y, needs_input_grad=(True, True)):
    needs_X, needs_Y = needs_input_grad
    if not needs_X and not needs_Y:
        return None, None
    grad_X = grad_Y = None
    if needs_X and needs_Y:
        grad_X, grad_Y = minimum_backward_fused_kernel(grad_output, X, Y)
    elif needs_X:
        grad_X = minimum_backward_self_kernel(grad_output, X, Y)
    else:
        grad_Y = minimum_backward_other_kernel(grad_output, X, Y)
    return _match_operand(grad_X, X), _match_operand(grad_Y, Y)


class _Minimum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return minimum_kernel(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        return minimum_backward(grad_output, x, y, ctx.needs_input_grad)


def minimum(X, Y):
    logger.debug("GEMS_TSINGMICRO_TX81 MINIMUM")
    assert X.device.type == device and Y.device.type == device
    if torch.is_grad_enabled() and (X.requires_grad or Y.requires_grad):
        return _Minimum.apply(X, Y)
    return minimum_kernel(X, Y)
