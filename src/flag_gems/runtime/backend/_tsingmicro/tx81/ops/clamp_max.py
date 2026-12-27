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
from .clamp import _convert_scalar

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_max_func(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32))


class ClampMaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, max_value):
        ctx.save_for_backward(A)
        ctx.max_value = max_value
        return clamp_max_func(A, _convert_scalar(max_value, A.dtype))

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        from .clamp_max_backward import clamp_max_backward

        return clamp_max_backward(grad_output, A, ctx.max_value), None


def clamp_max(A, max_value):
    logger.debug("GEMS_TSINGMICRO_TX81 CLAMP_MAX")
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampMaxFunction.apply(A, max_value)
    return clamp_max_func(A, _convert_scalar(max_value, A.dtype))


def clamp_max_(A, max_value):
    logger.debug("GEMS_TSINGMICRO_TX81 CLAMP_MAX_")
    return clamp_max_func(A, _convert_scalar(max_value, A.dtype), out0=A)
