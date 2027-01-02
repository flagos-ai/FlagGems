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
from torch.autograd.function import once_differentiable

from flag_gems.utils import tl_extra_shim

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    unroll_num=4,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def tan_func(x):
    y = tl_extra_shim.tan(x.to(tl.float32))
    return y


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_)
@triton.jit
def tan_backward_func(out, grad):
    # Matches ATen's tan backward: grad * (1 + out^2) evaluated in the saved
    # output's dtype, with the intermediate rounding of out^2 preserved.
    o2 = out * out
    if o2.dtype != tl.float64:
        o2 = o2.to(tl.float32).to(out.dtype)
    o2 = tl.abs(o2)
    one = tl.full(o2.shape, 1.0, o2.dtype)
    return grad * (o2 + one)


class _Tan(torch.autograd.Function):
    """tan with autograd; d/dx tan(x) = grad * (1 + tan(x)^2), matching ATen."""

    @staticmethod
    def forward(ctx, A):
        out = tan_func(A)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (out,) = ctx.saved_tensors
        grad_A = None
        if ctx.needs_input_grad[0]:
            grad_A = tan_backward_func(out, grad_output)
        return (grad_A,)


def tan(A):
    logger.debug("GEMS_KUNLUNXIN TAN")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Tan.apply(A)
    return tan_func(A)


def tan_(A):
    logger.debug("GEMS_KUNLUNXIN TAN_")
    tan_func(A, out0=A)
    return A
