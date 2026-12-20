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

"""Tuple constexprs in kernels: the older Triton wraps them, Triton 3.8 passes a plain tuple."""

import triton
import triton.language as tl

from flag_gems.utils.triton_version_utils import _triton_version_at_least

# A kernel reads a wrapped tuple through `.value`, as the vendor forks of the older Triton need.
PLAIN_TUPLE_CONSTEXPR = tl.constexpr(_triton_version_at_least(3, 8))


@triton.jit
def tuple_at(t: tl.constexpr, i: tl.constexpr):
    """The element ``i`` of a tuple constexpr, on every supported Triton; nested calls do not compile on all of them."""
    return t[i] if PLAIN_TUPLE_CONSTEXPR else t.value[i]
