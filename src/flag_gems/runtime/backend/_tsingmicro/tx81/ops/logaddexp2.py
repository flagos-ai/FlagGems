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

import triton
import triton.language as tl

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def logaddexp2_func(x, y):
    # log2(2**x + 2**y) = m + log2(1 + 2**(-|x - y|)), m = max(x, y)
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    m = tl.maximum(x_f32, y_f32)
    delta = x_f32 - y_f32
    res = m + tl.log2(1.0 + tl.exp2(-tl.abs(delta)))
    # `delta` is NaN when x and y are equal infinities (inf - inf); the result
    # is then m, e.g. logaddexp2(inf, inf) = inf, logaddexp2(-inf, -inf) = -inf.
    res = tl.where(delta != delta, m, res)
    # Genuine NaN inputs must still propagate NaN.
    is_nan = (x_f32 != x_f32) | (y_f32 != y_f32)
    return tl.where(is_nan, float("nan"), res)


def logaddexp2(self, other):
    if self.is_complex() or other.is_complex():
        raise NotImplementedError("FlagGems logaddexp2 does not support complex inputs")
    logger.debug("GEMS_TSINGMICRO_TX81 LOGADDEXP2")
    return logaddexp2_func(self, other)


def logaddexp2_out(self, other, out):
    logger.debug("GEMS_TSINGMICRO LOGADDEXP2_OUT")
    logaddexp2_func(self, other, out0=out)
    return out


# The gradients of logaddexp2 follow the base-2 weights
#
#   d/dx log2(2**x + 2**y) = 2**x / (2**x + 2**y) = 1 / (1 + 2**(y - x))
#   d/dy log2(2**x + 2**y) = 2**y / (2**x + 2**y) = 1 / (1 + 2**(x - y))
#
# ATen evaluates ``grad / (1 + pow(2, other - self))`` as a chain of
# elementwise ATen ops, each rounded to the element dtype; keeping that
# rounding order makes the kernel match native autograd.
#
# NOTE: this backend-specific implementation exists because the generic
# ``flag_gems.utils.pointwise_dynamic`` config for this vendor generates a
# block-pointer kernel (bptr_t4096) whose stride-0 broadcast dimension hangs
# the device. The backend codegen (1d tile, no block pointers) handles the
# broadcast case correctly.
@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(0, 1, "DEFAULT"), (0, 2, "DEFAULT")],
)
@triton.jit
def logaddexp2_backward_func(grad_output, x, y):
    grad_f32 = grad_output.to(tl.float32)
    # ``other - self``, ``pow(2, .)`` and ``1 + .`` are separate ATen tensors in
    # the generated backward, so each is rounded to the element dtype.
    delta = (x.to(tl.float32) - y.to(tl.float32)).to(x.dtype).to(tl.float32)
    pow_self = tl.exp2(-delta).to(x.dtype).to(tl.float32)
    pow_other = tl.exp2(delta).to(y.dtype).to(tl.float32)
    denom_self = (1.0 + pow_self).to(x.dtype).to(tl.float32)
    denom_other = (1.0 + pow_other).to(y.dtype).to(tl.float32)
    return grad_f32 / denom_self, grad_f32 / denom_other


def _unbroadcast(grad, shape):
    """Sum a broadcasted gradient back to ``shape`` with a Triton reduction."""
    if tuple(grad.shape) == tuple(shape):
        return grad
    # Imported lazily: sum_to_size pulls in the factored sum kernels, and this
    # module is imported early from the backend ops package.
    from flag_gems.ops.sum_to_size import sum_to_size

    return sum_to_size(grad, *shape)


def logaddexp2_backward(grad_output, self, other):
    """First-order gradients of ``logaddexp2(self, other)``.

    Mirrors the ATen autograd pair, including broadcasting of the inputs to
    the forward output shape followed by a reduction back to each input
    shape.
    """
    if grad_output.is_complex() or self.is_complex() or other.is_complex():
        raise NotImplementedError(
            "FlagGems logaddexp2 backward does not support complex tensors"
        )
    logger.debug("GEMS_TSINGMICRO LOGADDEXP2_BACKWARD")
    grad_self, grad_other = logaddexp2_backward_func(grad_output, self, other)
    return (
        _unbroadcast(grad_self, self.shape).to(self.dtype),
        _unbroadcast(grad_other, other.shape).to(other.dtype),
    )
