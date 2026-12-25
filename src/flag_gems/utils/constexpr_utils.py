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

"""How a kernel reads the element of a tuple given to it as a `tl.constexpr`:

    size = shape[axis] if PLAIN_TUPLE_CONSTEXPR else shape.value[axis]

Triton 3.8 hands such a tuple to the kernel as a plain tuple, the earlier
versions wrap it in `tl.constexpr`, which not every one of them can subscript
(Triton 3.0 and 3.2 cannot).

The read is written out at each place and does not go through a function: a
kernel before Triton 3.5 rejects the call of a plain function, and the call of
a jit function hands back a value of run time, while the element is a constant
of compile time wherever the kernel reads it.
"""

import triton.language as tl

from flag_gems.utils.triton_version_utils import _triton_version_at_least

PLAIN_TUPLE_CONSTEXPR = tl.constexpr(_triton_version_at_least(3, 8))
