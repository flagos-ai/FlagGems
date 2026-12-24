# Copyright 2026, The FlagOS Contributors.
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
"""Accurate single-precision trigonometric helpers for special functions.

The CANN libdevice ``sin``/``cos``/``acos`` are low-accuracy on Ascend (errors
of a few 1e-4 show up directly in Chebyshev-polynomial evaluations).  These
routines evaluate sin/cos with a Cody-Waite reduction by pi/2 and degree-13
Taylor polynomials on [-pi/4, pi/4] (max error ~6e-8, i.e. 1 ulp), and acos via
``atan(sqrt(1-x^2)/|x|)`` with a range-reduced atan series (max error ~2.4e-7).
"""

import triton
import triton.language as tl

# float32(pi/2) and its float32 residual so that k*(HI+LO) keeps full pi/2
# precision for the small quadrant indices used by these operators.
_PI_OVER_2_HI = 1.5707963705062866
_PI_OVER_2_LO = -4.371138828673793e-08


@triton.jit
def sin_cos_f32(a):
    """Return ``(sin(a), cos(a))`` in float32."""
    k = tl.floor(a * 0.6366197723675814 + 0.5)
    r = tl.math.fma(-k, 1.5707963705062866, a)
    r = tl.math.fma(-k, -4.371138828673793e-08, r)
    r2 = r * r

    # cos(r) on [-pi/4, pi/4]
    cp = -2.755731922398589e-07
    cp = cp * r2 + 2.48015873015873e-05
    cp = cp * r2 + -0.001388888888888889
    cp = cp * r2 + 0.041666666666666664
    cp = cp * r2 + -0.5
    cos_r = cp * r2 + 1.0

    # sin(r) on [-pi/4, pi/4]
    sp = 1.6059043836821613e-10
    sp = sp * r2 + -2.505210838544172e-08
    sp = sp * r2 + 2.755731922398589e-06
    sp = sp * r2 + -1.984126984126984e-04
    sp = sp * r2 + 8.333333333333333e-03
    sp = sp * r2 + -1.6666666666666666e-01
    sp = sp * r2 + 1.0
    sin_r = r * sp

    q = k.to(tl.int32) & 3
    cos_a = tl.where(
        q == 0, cos_r, tl.where(q == 1, -sin_r, tl.where(q == 2, -cos_r, sin_r))
    )
    sin_a = tl.where(
        q == 0, sin_r, tl.where(q == 1, cos_r, tl.where(q == 2, -sin_r, -cos_r))
    )
    return sin_a, cos_a


@triton.jit
def _atan_f32(t):
    """atan(t) for t >= 0 in float32 (max error ~2e-7)."""
    inv = t > 1.0
    ts = tl.where(inv, 1.0 / tl.maximum(t, 1e-30), t)
    red = ts > 0.41421356237309503
    z = tl.where(red, (ts - 1.0) / (ts + 1.0), ts)
    z2 = z * z
    p = 0.058823529411764705  # 1/17
    p = p * z2 + -0.06666666666666667
    p = p * z2 + 0.07692307692307693
    p = p * z2 + -0.09090909090909091
    p = p * z2 + 0.1111111111111111
    p = p * z2 + -0.14285714285714285
    p = p * z2 + 0.2
    p = p * z2 + -0.3333333333333333
    at = tl.where(red, 0.7853981633974483 + z * (p * z2 + 1.0), z * (p * z2 + 1.0))
    return tl.where(inv, 1.5707963267948966 - at, at)


@triton.jit
def acos_f32(x):
    """acos(x) for x in [-1, 1] in float32 (max error ~2.4e-7)."""
    s = tl.sqrt(tl.maximum((1.0 - x) * (1.0 + x), 0.0))
    ax = tl.abs(x)
    t = tl.where(ax > 0.0, s / tl.maximum(ax, 1e-30), 0.0)
    at = _atan_f32(t)
    pos = tl.where(x > 0.0, at, 1.5707963267948966)
    neg = 3.141592653589793 - tl.where(x < 0.0, at, 0.0)
    return tl.where(x >= 0.0, pos, neg)
