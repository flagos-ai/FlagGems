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
from flag_gems.utils.scalar_promotion import (
    cast_operand,
    comparison_dtype,
    comparison_payload,
    kernel_dtype,
    pointwise_output,
)

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def ge_func(x, y, DTYPE: tl.constexpr):
    return x.to(DTYPE) >= y.to(DTYPE)


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def ge_func_scalar(x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr):
    return x.to(DTYPE) >= cast_operand(y, DTYPE, Y_BITS)


def ge(A, B):
    logger.debug("GEMS GE")
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A, B), torch.bool)
    return ge_func(A, B, kernel_dtype(dtype), out0=out)


def ge_scalar(A, B):
    logger.debug("GEMS GE_SCALAR")
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A,), torch.bool)
    value, is_bits = comparison_payload(B, dtype)
    return ge_func_scalar(A, value, kernel_dtype(dtype), is_bits, out0=out)
