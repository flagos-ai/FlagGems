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
#
# Kunlunxin (XPU) override of digamma.
#
# Root cause of the generic impl: `flag_gems/ops/digamma_.py` uses a
# raw-pointer kernel whose `for _ in range(8)` recurrence + reflection cot
# term crashes the TritonXPUVectorize pass on bf16 with an MLIR reproducer.
# Fix: rewrite as a `pointwise_dynamic` kernel (same auto-codegen pattern used
# by other _kunlunxin overrides).
#
# An earlier version of this override assumed inputs were always >= 1 and
# dropped the reflection branch. That holds for the `torch.rand()+1` smoke
# tests but not for the value-range tests: for x in (-8, 0) eight shifts leave
# y = x + 8 in (0, 8), and the large-y asymptotic series is evaluated at y < 1
# (worst for x in (-8, -7), where y in (0, 1)); for x < -8, y stays negative
# and log(y) produces NaN. So the reflection
#     psi(x) = psi(1 - x) - pi * cot(pi * x),  x < 0
# is restored for negative inputs, which maps them to an argument > 1 that the
# eight shifts take to >= 8. Non-negative inputs keep the direct recurrence
# (they already reach >= 8 and this avoids trig round-off near x = 0+).
#
# cot(pi*x) is evaluated at the exact fractional part r = x - floor(x):
# cot(pi*(n+r)) = cot(pi*r), and |r| < 1 keeps the fp32 sin/cos argument small
# and accurate. Multiplying the raw x by pi instead loses every low bit once
# |x| is large (e.g. |x| ~ 1e4 already gives a ~1e-4 rad argument error, i.e.
# a wrong cot near the poles).
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=2048,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def digamma_func(x):
    xf = x.to(tl.float32)
    pi = 3.1415926535897932384626433832795028841971

    # Reflection for x < 0: psi(x) = psi(1 - x) - pi * cot(pi * x).
    # This maps the recurrence argument to > 1 so eight shifts reach >= 8; the
    # unreflected x in (-8, -7) only reaches (0, 1) and breaks the series.
    # Non-negative x keeps the direct recurrence: it already reaches >= 8 in
    # eight steps and avoids the trig round-trip for tiny positive x, where
    # cot(pi*x) ~ 1/(pi*x) inherits tl.sin's absolute error (~1e-7 on XPU,
    # which is ~1% of sin(3e-5)) and would corrupt -1/x.
    # cot(pi*x) == cot(pi*frac(x)) for every non-integer x; frac is exact in
    # fp32 (x and floor(x) are both representable and close), so the trig
    # argument stays in (-pi, pi) even for huge |x| (raw pi*x loses the low
    # bits once |x| is large and gives a wrong cot near the poles).
    frac = xf - tl.floor(xf)
    cot_term = tl.cos(pi * frac) / tl.sin(pi * frac)
    reflect = xf < 0.0
    y = tl.where(reflect, 1.0 - xf, xf)

    # Shift y up to >= 8 via 8 unconditional recurrence steps:
    # psi(y) = psi(y+1) - 1/y.
    s = tl.zeros_like(xf)
    for _ in range(8):
        m = y < 8.0
        s = s - tl.where(m, 1.0 / y, 0.0)
        y = tl.where(m, y + 1.0, y)

    # Asymptotic expansion:
    #   psi(y) ~ log(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4)
    #                              - 1/(252 y^6) + 1/(240 y^8)
    r = 1.0 / y
    r2 = r * r
    t4 = r2 * r2
    t6 = t4 * r2
    t8 = t4 * t4
    series = (
        (-0.5 * r)
        + (-1.0 / 12.0) * r2
        + (1.0 / 120.0) * t4
        + (-1.0 / 252.0) * t6
        + (1.0 / 240.0) * t8
    )
    result = tl.log(y) + s + series
    result = tl.where(reflect, result - pi * cot_term, result)

    # Poles at non-positive integers: ATen yields NaN for -1, -2, ...
    # (x == 0 keeps the -inf produced by the recurrence's 1/0).
    pole = (xf <= -1.0) & (xf == tl.floor(xf))
    result = tl.where(pole, float("nan"), result)
    return result


def digamma(A):
    logger.debug("GEMS_KUNLUNXIN DIGAMMA")
    # Mirror the generic digamma entry's autograd bridge: differentiable real
    # inputs go through ``DigammaFunction`` so the Triton trigamma backward is
    # reached; plain forward calls keep the kunlunxin kernel.
    if (
        isinstance(A, torch.Tensor)
        and A.requires_grad
        and torch.is_grad_enabled()
        and not A.is_complex()
    ):
        from flag_gems.ops.digamma_backward import DigammaFunction

        return DigammaFunction.apply(A)
    return digamma_func(A)
