# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import triton
import triton.language as tl

from flag_gems.utils.limits import get_dtype_max


@triton.jit
def argmax_maximum_nan(a, b):
    return tl.maximum(a, b, tl.PropagateNan.ALL)


@triton.jit
def argmax_pair(a, ai, b, bi):
    replace = b > a
    tied = b == a
    if a.dtype.is_floating():
        replace = replace | ((b != b) & (a == a))
        tied = tied | ((b != b) & (a != a))
    replace = replace | (tied & (bi < ai))
    return tl.where(replace, b, a), tl.where(replace, bi, ai)


@triton.jit
def argmax_reduce(values, indices, AXIS: tl.constexpr):
    if values.dtype.is_floating():
        maximum = tl.reduce(values, AXIS, argmax_maximum_nan)
        expanded = tl.expand_dims(maximum, AXIS)
        equal = (values == expanded) | ((values != values) & (expanded != expanded))
    else:
        maximum = tl.max(values, AXIS)
        equal = values == tl.expand_dims(maximum, AXIS)
    index = tl.min(tl.where(equal, indices, get_dtype_max(indices.dtype)), AXIS)
    return maximum, index


__all__ = ["argmax_maximum_nan", "argmax_pair", "argmax_reduce"]
