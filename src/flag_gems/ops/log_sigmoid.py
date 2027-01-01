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


@triton.jit
def _log1p_exp_neg_abs(z):
    # z = exp(-abs(x)). Some backends lower log1p to log(1 + z),
    # losing the positive tail. Below 2^-12 the relative truncation
    # error of the quadratic is at most z^2 / 3, below FP32 epsilon.
    return tl.where(z < 0.000244140625, z * (1.0 - 0.5 * z), tl_extra_shim.log1p(z))


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def log_sigmoid_forward(x):
    x = x.to(tl.float32)
    return tl.minimum(x, 0.0) - _log1p_exp_neg_abs(tl.exp(-tl.abs(x)))


def log_sigmoid(x):
    logger.debug("GEMS LOG_SIGMOID")

    return log_sigmoid_forward(x)
