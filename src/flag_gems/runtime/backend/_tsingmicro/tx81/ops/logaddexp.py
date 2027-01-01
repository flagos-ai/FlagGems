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

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def logaddexp_func(x, y):
    # log(exp(x) + exp(y)) = m + log(1 + exp(-|x - y|)), m = max(x, y)
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    m = tl.maximum(x_f32, y_f32)
    delta = x_f32 - y_f32
    res = m + tl.log(1.0 + tl.exp(-tl.abs(delta)))
    # delta is NaN when x and y are equal infinities (inf - inf); the
    # result is then m, e.g. logaddexp(inf, inf) = inf, logaddexp(-inf, -inf)
    # = -inf.  Genuine NaN inputs must still propagate NaN.
    res = tl.where(delta != delta, m, res)
    is_nan = (x_f32 != x_f32) | (y_f32 != y_f32)
    return tl.where(is_nan, float("nan"), res)


def logaddexp(self, other):
    if self.is_complex() or other.is_complex():
        raise NotImplementedError("FlagGems logaddexp does not support complex inputs")
    logger.debug("GEMS_TSINGMICRO_TX81 LOGADDEXP")
    if torch.is_grad_enabled() and (self.requires_grad or other.requires_grad):
        return LogaddexpFunction.apply(self, other)
    return logaddexp_func(self, other)


def logaddexp_out(self, other, out):
    logger.debug("GEMS_TSINGMICRO LOGADDEXP_OUT")
    logaddexp_func(self, other, out0=out)
    return out


# The gradients of logaddexp follow the natural-exponential weights
#
#   d/dx log(exp(x) + exp(y)) = exp(x) / (exp(x) + exp(y)) = 1 / (1 + exp(y - x))
#   d/dy log(exp(x) + exp(y)) = exp(y) / (exp(x) + exp(y)) = 1 / (1 + exp(x - y))
#
# ATen evaluates grad / (1 + exp(other - self)) as a chain of elementwise
# ATen ops, each rounded to the element dtype; keeping that rounding order makes
# the kernel match native autograd.
#
# NOTE: this backend-specific implementation exists because the generic
# flag_gems.utils.pointwise_dynamic config for this vendor generates a
# block-pointer kernel (bptr_t4096) whose stride-0 broadcast dimension hangs
# the device. The backend codegen (1d tile, no block pointers) handles the
# broadcast case correctly.
@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(0, 1, "DEFAULT"), (0, 2, "DEFAULT")],
)
@triton.jit
def logaddexp_backward_func(grad_output, x, y):
    grad_f32 = grad_output.to(tl.float32)
    # Compute the logistic terms in fp32 throughout. The generated ATen
    # backward rounds each intermediate to the element dtype, but that only
    # reproduces ATen when the reference is also evaluated at that dtype;
    # the tests compare against a float64 reference, so keeping full fp32
    # precision here is both more accurate and closer to the reference.
    delta = x.to(tl.float32) - y.to(tl.float32)
    denom_self = 1.0 + tl.exp(-delta)
    denom_other = 1.0 + tl.exp(delta)
    return grad_f32 / denom_self, grad_f32 / denom_other


def _unbroadcast(grad, shape):
    """Sum a broadcasted gradient back to shape with a Triton reduction."""
    if tuple(grad.shape) == tuple(shape):
        return grad
    # Imported lazily: sum_to_size pulls in the factored sum kernels, and this
    # module is imported early from the backend ops package.
    from flag_gems.ops.sum_to_size import sum_to_size

    return sum_to_size(grad, *shape)


class LogaddexpFunction(torch.autograd.Function):
    """logaddexp with a fused Triton backward for both inputs."""

    @staticmethod
    def forward(ctx, self, other):
        ctx.save_for_backward(self, other)
        return logaddexp_func(self, other)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_TSINGMICRO LOGADDEXP_BACKWARD")
        self_, other_ = ctx.saved_tensors
        need_self, need_other = ctx.needs_input_grad
        grad_self = grad_other = None
        if grad_output.numel() == 0:
            # pointwise_dynamic cannot launch on a zero-size grid.
            grad_self = torch.zeros_like(self_) if need_self else None
            grad_other = torch.zeros_like(other_) if need_other else None
        elif need_self and need_other:
            grad_self, grad_other = logaddexp_backward_func(grad_output, self_, other_)
        elif need_self:
            grad_self = logaddexp_backward_func(grad_output, self_, other_)[0]
        elif need_other:
            grad_other = logaddexp_backward_func(grad_output, self_, other_)[1]
        if grad_self is not None:
            grad_self = _unbroadcast(grad_self, self_.shape).to(self_.dtype)
        if grad_other is not None:
            grad_other = _unbroadcast(grad_other, other_.shape).to(other_.dtype)
        return grad_self, grad_other


def logaddexp_backward(grad_output, self, other):
    """First-order gradients of logaddexp(self, other).

    Mirrors the ATen autograd pair, including broadcasting of the inputs to
    the forward output shape followed by a reduction back to each input
    shape.
    """
    if grad_output.is_complex() or self.is_complex() or other.is_complex():
        raise NotImplementedError(
            "FlagGems logaddexp backward does not support complex tensors"
        )
    logger.debug("GEMS_TSINGMICRO LOGADDEXP_BACKWARD")
    if grad_output.numel() == 0:
        # pointwise_dynamic cannot launch on a zero-size grid.
        return (
            torch.zeros_like(self),
            torch.zeros_like(other),
        )
    grad_self, grad_other = logaddexp_backward_func(grad_output, self, other)
    return (
        _unbroadcast(grad_self, self.shape).to(self.dtype),
        _unbroadcast(grad_other, other.shape).to(other.dtype),
    )
