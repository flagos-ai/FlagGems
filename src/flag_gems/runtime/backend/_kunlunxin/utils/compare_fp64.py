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

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


@triton.jit
def _ordered_key(bits, NEG: tl.constexpr):
    # Magnitudes are ordered by their binary64 encoding. Negating the magnitude
    # reverses the order for negative numbers and gives both zeros the key 0.
    magnitude = bits & 0x7FFFFFFFFFFFFFFF
    negative = bits < 0
    if NEG:
        negative = ~negative
    return tl.where(negative, -magnitude, magnitude), magnitude > 0x7FF0000000000000


@pointwise_dynamic(
    is_tensor=[True, True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def _compare_binary64(x, y, OP: tl.constexpr, NEG_X: tl.constexpr, NEG_Y: tl.constexpr):
    a, nan_a = _ordered_key(x, NEG_X)
    b, nan_b = _ordered_key(y, NEG_Y)
    unordered = nan_a | nan_b
    if OP == "ne":
        return unordered | (a != b)
    elif OP == "gt":
        return ~unordered & (a > b)
    elif OP == "ge":
        return ~unordered & (a >= b)
    elif OP == "lt":
        return ~unordered & (a < b)
    else:
        return ~unordered & (a <= b)


def _bits(x):
    physical = x._neg_view() if x.is_neg() else x
    return physical.view(torch.int64)


def compare_fp64(a, b, op):
    # Reinterpret storage before launch to avoid any floating-point narrowing.
    return _compare_binary64(_bits(a), _bits(b), op, a.is_neg(), b.is_neg())
