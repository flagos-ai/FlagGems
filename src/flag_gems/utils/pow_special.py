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

"""C99 special-value power result, shared by scalar and foreach kernels."""

import triton
import triton.language as tl


@triton.jit
def pow_special(x, y, ax, y_int, y_odd):
    # C99 pow special cases.
    inf = float("inf")
    y_inf = tl.abs(y) == inf
    if x.dtype == tl.float64:
        neg = x.to(tl.int64, bitcast=True) < 0
    else:
        neg = x.to(tl.int32, bitcast=True) < 0
    # Spell the special cases out with nested selects instead of comparing
    # two booleans with ``==``, so every backend lowers the same branch tree.
    r_yinf = tl.where(
        ax == 1.0,
        1.0,
        tl.where(
            ax < 1.0,
            tl.where(y > 0.0, 0.0, inf),
            tl.where(y > 0.0, inf, 0.0),
        ),
    )
    r_zero = tl.where(y < 0.0, inf, 0.0)
    r_other = tl.where(y < 0.0, 0.0, inf)
    r = tl.where(y_inf, r_yinf, tl.where(ax == 0.0, r_zero, r_other))
    r = tl.where(neg & y_odd & ~y_inf, -r, r)
    r = tl.where((x < 0.0) & ~y_int & (ax < inf), float("nan"), r)
    r = tl.where((x != x) | (y != y), float("nan"), r)
    return tl.where((y == 0.0) | (x == 1.0), 1.0, r)
