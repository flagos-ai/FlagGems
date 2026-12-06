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

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)
exp = tl_extra_shim.exp
exp2 = tl_extra_shim.exp2


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_forward(x):
    if tl.constexpr(x.dtype == tl.float64):
        denominator = 1.0 + exp(-x)
    else:
        # log2(e), written as a literal for older Triton versions.
        log2e: tl.constexpr = 1.4426950408889634
        denominator = 1 + exp2(-x.to(tl.float32) * log2e)
    return 1 / denominator


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_backward_kernel(dy, y):
    if dy.dtype == tl.float64 or y.dtype == tl.float64:
        compute_dtype = tl.float64
    else:
        compute_dtype = tl.float32
    y = y.to(compute_dtype)
    dy = dy.to(compute_dtype)
    return dy * (1.0 - y) * y


def sigmoid(self):
    logger.debug("GEMS SIGMOID_FORWARD")
    output = sigmoid_forward(self)
    return output


def sigmoid_backward(grad_output, output):
    logger.debug("GEMS SIGMOID_BACKWARD")
    grad_input = sigmoid_backward_kernel(grad_output, output)
    return grad_input


def sigmoid_(A):
    logger.debug("GEMS SIGMOID__FORWARD")
    out = sigmoid_forward(A, out0=A)
    return out
