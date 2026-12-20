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


def tuple_at(t, i):
    """The element ``i`` of a tuple constexpr, a constant of compile time on every supported Triton.

    The tuple reaches the function wrapped or plain, so the wrapped one is unwrapped first.
    """
    return getattr(t, "value", t)[i]


if hasattr(triton, "constexpr_function"):
    # From Triton 3.5 a kernel no longer calls a plain function: this one is evaluated at compile time.
    tuple_at = triton.constexpr_function(tuple_at)
