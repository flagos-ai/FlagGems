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


@triton.jit
def _lgamma_positive_f32(z):
    """log(Gamma(z)) for z > 0 in float32.

    Shift z up by 8 so the Stirling series is accurate, then subtract the
    shifted logarithms: lgamma(z) = lgamma(z + 8) - sum_{i=0}^{7} log(z + i).
    Max error against the CPU reference is ~6e-6 for randn-scale inputs; the
    CANN libdevice ``lgamma`` is off by up to ~1.6e-2 on the same inputs.
    """
    w = z + 8.0
    lw = tl.log(w)
    res = (w - 0.5) * lw - w + 0.9189385332046727
    inv = 1.0 / w
    inv2 = inv * inv
    inv3 = inv2 * inv
    inv5 = inv3 * inv2
    inv7 = inv5 * inv2
    res = (
        res
        + 0.08333333333333333 * inv
        - 0.002777777777777778 * inv3
        + 0.0007936507936507937 * inv5
        - 0.0005952380952380952 * inv7
    )
    for i in tl.static_range(8):
        res = res - tl.log(z + i)
    return res


@triton.jit
def _sin_f32(x):
    """sin(x) on [-pi/2, pi/2] (Taylor series, degree 13)."""
    x2 = x * x
    p = 1.6059043836821613e-10
    p = p * x2 - 2.505210838544172e-08
    p = p * x2 + 2.755731922398589e-06
    p = p * x2 - 1.984126984126984e-04
    p = p * x2 + 8.333333333333333e-03
    p = p * x2 - 1.6666666666666666e-01
    p = p * x2 + 1.0
    return x * p


@triton.jit
def _lgamma_f32(xf):
    pos = xf > 0.0
    z = tl.where(pos, xf, 1.0 - xf)
    lg = _lgamma_positive_f32(z)
    # Reflection for x <= 0: lgamma(x) = log(pi) - log|sin(pi x)| - lgamma(1-x).
    # Reduce x to its fractional part first so sin(pi*x) stays accurate near
    # the poles (non-positive integers give sin=0 and lgamma=+inf, as ATen).
    r = tl.floor(xf + 0.5)
    frac = xf - r
    s = _sin_f32(frac * 3.141592653589793)
    refl = 1.1447298858494002 - tl.log(tl.abs(s)) - lg
    return tl.where(pos, lg, refl)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def special_gammaln_func(x):
    # gammaln(x) = ln(|Γ(x)|); the kernel computes at float32 and stores at the
    # promoted output dtype (integral inputs upcast to float32 via INT_TO_FLOAT)
    xf = x.to(tl.float32)
    return _lgamma_f32(xf)


def special_gammaln(A):
    logger.debug("GEMS_ASCEND SPECIAL_GAMMALN")
    return special_gammaln_func(A)


def special_gammaln_out(A, *, out=None):
    logger.debug("GEMS_ASCEND SPECIAL_GAMMALN_OUT")
    if out is None:
        return special_gammaln_func(A)
    special_gammaln_func(A, out0=out)
    return out
