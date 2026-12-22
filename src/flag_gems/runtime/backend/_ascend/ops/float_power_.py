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

from flag_gems.utils import pointwise_dynamic

from .pow import _POW_CODEGEN_CONFIG, _accurate_powf

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=_POW_CODEGEN_CONFIG)
@triton.jit
def float_power_func(x, exponent):
    return _accurate_powf(x.to(tl.float32), exponent.to(tl.float32))


def float_power_tensor_tensor_(A, exponent):
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_TENSOR_")
    return float_power_func(A, exponent, out0=A)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=_POW_CODEGEN_CONFIG,
)
@triton.jit
def float_power_func_tensor_scalar(x, exponent):
    return _accurate_powf(x.to(tl.float32), exponent.to(tl.float32))


def float_power_tensor_scalar_(A, exponent):
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_SCALAR_")
    return float_power_func_tensor_scalar(A, exponent, out0=A)
