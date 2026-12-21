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

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _not_equal_inplace_func(x, y):
    # The backend cannot lower an int1 -> fp8 store cast; select 1.0/0.0 in fp32 so the store goes fp32 -> fp8.
    if (
        x.dtype == tl.float8e4nv
        or x.dtype == tl.float8e5
        or y.dtype == tl.float8e4nv
        or y.dtype == tl.float8e5
    ):
        return tl.where(x.to(tl.float32) != y.to(tl.float32), 1.0, 0.0)
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        result = x.to(tl.float64) != y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        result = x.to(tl.float32) != y.to(tl.float32)
    else:
        result = x.to(tl.int64) != y.to(tl.int64)
    return result.to(tl.float32)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def _not_equal_inplace_func_scalar(x, y):
    # Separate fp8 arms: an `or` predicate is not folded for a do_not_specialize scalar.
    if x.dtype == tl.float8e4nv:
        return tl.where(x.to(tl.float32) != y.to(tl.float32), 1.0, 0.0)
    elif x.dtype == tl.float8e5:
        return tl.where(x.to(tl.float32) != y.to(tl.float32), 1.0, 0.0)
    # In-place ATen uses TensorIterator promotion: a floating self rounds the
    # scalar to its own dtype (float16 0.1 -> 0.0999755859375, equal to a
    # float16 tensor holding 0.1), while an integer self with a float scalar
    # compares in fp32. Widening every operand to fp32 breaks the fp16 case.
    if x.dtype.is_floating():
        result = x != y.to(x.dtype)
    elif y.dtype.is_floating():
        result = x.to(tl.float32) != y.to(tl.float32)
    else:
        result = x != y.to(x.dtype)
    return result.to(tl.float32)


def not_equal_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 NOT_EQUAL_")
    _not_equal_inplace_func(A, B, out0=A)
    return A


def not_equal_scalar_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 NOT_EQUAL__SCALAR")
    _not_equal_inplace_func_scalar(A, B, out0=A)
    return A
