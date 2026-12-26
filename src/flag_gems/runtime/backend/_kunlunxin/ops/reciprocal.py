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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def reciprocal_func(x):
    return 1.0 / x.to(tl.float32)


class ReciprocalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        result = reciprocal_func(A)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None
        (result,) = ctx.saved_tensors
        from flag_gems.ops.reciprocal import reciprocal_backward

        return reciprocal_backward(grad_output, result)


def reciprocal(A):
    logger.debug("GEMS_KUNLUNXIN RECIPROCAL | GEMS RECIPROCAL")
    if (
        isinstance(A, torch.Tensor)
        and A.requires_grad
        and torch.is_grad_enabled()
        and not A.is_complex()
    ):
        return ReciprocalFunction.apply(A)
    return reciprocal_func(A)


def reciprocal_(A):
    logger.debug("GEMS_KUNLUNXIN RECIPROCAL_ | GEMS RECIPROCAL_")
    return reciprocal_func(A, out0=A)
