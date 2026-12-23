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
def logical_xor_func(x, y):
    # fp8 operands cannot cast to int1 in Triton, so their truthiness goes
    # through an exact fp32 upcast; the xor result is widened to float32
    # because the store path also rejects int1 -> fp8 (in-place self).
    # 0.0/1.0 store exactly into every destination dtype. Non-fp8 inputs
    # keep the direct int1 path.
    if x.dtype.is_fp8() or y.dtype.is_fp8():
        xf = x.to(tl.float32) != 0.0
        yf = y.to(tl.float32) != 0.0
        return (xf ^ yf).to(tl.float32)
    else:
        return x.to(tl.int1) ^ y.to(tl.int1)


def logical_xor(A, B):
    logger.debug("GEMS LOGICAL_XOR")
    return logical_xor_func(A, B)
