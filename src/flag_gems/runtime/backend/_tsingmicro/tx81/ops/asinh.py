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


# asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1))
# The sign(x) * log(|x| + ...) form preserves sign on -inf input
# (the naive x + sqrt(x^2+1) form evaluates to -inf + inf = NaN).
# Uses float32 intermediate for numerical precision.
# INT_TO_FLOAT promotion handles integer input tensors.
@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def asinh_func(x):
    x_fp32 = x.to(tl.float32)
    abs_x = tl.abs(x_fp32)
    y = tl.log(abs_x + tl.sqrt(abs_x * abs_x + 1.0))
    return tl.where(x_fp32 < 0.0, -y, y)


def asinh(A):
    logger.debug("GEMS_TSINGMICRO_TX81 ASINH")
    return asinh_func(A)


def asinh_out(A, out):
    logger.debug("GEMS_TSINGMICRO ASINH_OUT")
    return asinh_func(A, out0=out)
