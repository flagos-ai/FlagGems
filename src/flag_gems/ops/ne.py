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
def ne_func(x, y):
    # Compare in a dtype that does not discard information (fp32 rounds
    # integers above 2**24 and truncates fp64, so integer and fp64 operands
    # must stay in an exact type). The boolean result is then widened to
    # float32: Triton's store path rejects int1/int8 -> fp8 casts, while
    # float32 -> fp8 stores fine, so this keeps the in-place ne_ working
    # when the self tensor is a float8 tensor. 0.0/1.0 round-trip exactly
    # through every destination dtype. (Same pattern as eq_func in eq_.py.)
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        result = x.to(tl.float64) != y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        result = x.to(tl.float32) != y.to(tl.float32)
    else:
        result = x.to(tl.int64) != y.to(tl.int64)
    return result.to(tl.float32)


def ne(A, B):
    logger.debug("GEMS NE")
    return ne_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def ne_func_scalar(x, y):
    # See ne_func: exact comparison per operand class, widened to float32 so
    # the result stores cleanly into a float8 self tensor.
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        result = x.to(tl.float64) != y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        result = x.to(tl.float32) != y.to(tl.float32)
    else:
        result = x.to(tl.int64) != y.to(tl.int64)
    return result.to(tl.float32)


def ne_scalar(A, B):
    logger.debug("GEMS NE_SCALAR")
    return ne_func_scalar(A, B)
