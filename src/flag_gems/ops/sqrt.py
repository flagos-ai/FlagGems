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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sqrt_func(x):
    return tl.sqrt(x.to(tl.float32))


class _Sqrt(torch.autograd.Function):
    """sqrt backward: d/dx sqrt(x) = grad / (2 * sqrt(x)), matching ATen exactly
    (including the inf gradient at x = 0)."""

    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return sqrt_func(A)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        grad_A = None
        if ctx.needs_input_grad[0]:
            grad_A = 0.5 * grad_output / sqrt_func(A)
        return (grad_A,)


def sqrt(A):
    logger.debug("GEMS SQRT")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Sqrt.apply(A)
    return sqrt_func(A)


def sqrt_(A):
    logger.debug("GEMS SQRT_")
    sqrt_func(A, out0=A)
    return A
