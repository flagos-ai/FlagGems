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

"""Real sqrt backward using the saved forward result, as in ATen."""

import logging

import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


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
