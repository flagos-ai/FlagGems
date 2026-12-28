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


@triton.jit
def _maximum_values(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    # Explicit NaN propagation: the device's tl.maximum ignores propagate_nan,
    # while ATen's maximum returns NaN whenever either operand is NaN.
    res = tl.maximum(X, Y)
    return tl.where(X != X, X, tl.where(Y != Y, Y, res))


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel(X, Y):
    return _maximum_values(X, Y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel_tensor_scalar(X, Y):
    return _maximum_values(X, Y.to(X.dtype))


@triton.jit
def _maximum_grad_values(X, Y, dOut, IS_SELF: tl.constexpr):
    """ATen's element-wise maximum gradient, evaluated in one pass.

    ATen derives both operands from where(self == other, grad / 2, grad)
    and then zeroes the strictly smaller side: ties split the upstream
    gradient, equal values receive grad / 2 from both directions, and NaN
    operands keep the whole gradient on both sides because ==, < and
    > are all false for them.  dOut * 0.5 is bit-identical to ATen's
    grad / 2 because half of a binary float is exact.
    """
    grad = tl.where(X == Y, dOut * 0.5, dOut)
    if IS_SELF:
        loser = X < Y
    else:
        loser = X > Y
    return tl.where(loser, tl.zeros_like(grad), grad)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def maximum_backward_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, True), _maximum_grad_values(
        X, Y, dOut, False
    )


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def maximum_backward_self_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, True)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def maximum_backward_other_kernel(X, Y, dOut):
    return _maximum_grad_values(X, Y, dOut, False)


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


def maximum_backward(grad_output, X, Y, needs_input_grad=(True, True)):
    """Return first-order gradients for the requested maximum operands."""
    needs_X, needs_Y = needs_input_grad
    if not needs_X and not needs_Y:
        return None, None
    grad_X = grad_Y = None
    if needs_X and needs_Y:
        grad_X, grad_Y = maximum_backward_kernel(X, Y, grad_output)
    elif needs_X:
        grad_X = maximum_backward_self_kernel(X, Y, grad_output)
    else:
        grad_Y = maximum_backward_other_kernel(X, Y, grad_output)
    return _match_operand(grad_X, X), _match_operand(grad_Y, Y)


class MaximumFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, Y):
        ctx.save_for_backward(X, Y)
        return maximum_kernel(X, Y)

    @staticmethod
    def backward(ctx, grad_output):
        X, Y = ctx.saved_tensors
        return maximum_backward(grad_output, X, Y, ctx.needs_input_grad)


def _check_backend(tensor):
    if tensor.device.type != device:
        raise RuntimeError(
            f"maximum(): expected a tensor on the {device} backend, but got "
            f"{tensor.device}"
        )


def _is_cpu_0d_tensor(tensor):
    return tensor.dim() == 0 and tensor.device.type == "cpu"


def _host_scalar(scalar, result_dtype):
    # Keep integral scalars as Python ints so int64/int32 values reach the
    # kernel without a detour through fp32.
    value = scalar.item()
    if result_dtype is torch.bool:
        return bool(value)
    if not scalar.dtype.is_floating_point:
        return int(value)
    return float(value)


def _maximum_with_cpu_scalar(scalar, tensor):
    _check_backend(tensor)
    # ATen treats a 0-dim operand as a wrapped scalar, so promotion must use
    # the original tensor, not the Python scalar.
    result_dtype = torch.result_type(scalar, tensor)
    # The scalar kernel promotes against a plain Python value, which no longer
    # carries the wrapped scalar's dtype; align the tensor with the already
    # resolved result dtype first.
    if tensor.dtype != result_dtype:
        tensor = tensor.to(result_dtype)
    # Python floats reach Triton as fp32. Materialise an fp64 scalar on the
    # device so its low mantissa bits survive.
    if scalar.dtype == torch.float64:
        return maximum_kernel(tensor, scalar.to(tensor))
    return maximum_kernel_tensor_scalar(tensor, _host_scalar(scalar, result_dtype))


def maximum(X, Y):
    logger.debug("GEMS_TSINGMICRO_TX81 MAXIMUM")
    if X.device == Y.device:
        _check_backend(X)
        if (
            torch.is_grad_enabled()
            and (X.requires_grad or Y.requires_grad)
            and X.is_floating_point()
            and Y.is_floating_point()
        ):
            return MaximumFunction.apply(X, Y)
        return maximum_kernel(X, Y)
    if _is_cpu_0d_tensor(X):
        return _maximum_with_cpu_scalar(X, Y)
    if _is_cpu_0d_tensor(Y):
        return _maximum_with_cpu_scalar(Y, X)
    raise RuntimeError(
        "Expected all tensors to be on the same device, but found at least "
        f"two devices, {X.device} and {Y.device}!"
    )
