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
        from flag_gems.ops.sqrt_backward import sqrt_backward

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
