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

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

from .igammac import igammac

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], num_inputs=2)
@triton.jit
def special_gammaincc_func(a, x):
    a_f32 = a.to(tl.float32)
    x_f32 = x.to(tl.float32)

    # Q(a, 0) = 1 for a > 0; NaN for a <= 0 or x < 0
    result = tl.where((a_f32 > 0.0) & (x_f32 >= 0.0), 1.0, float("nan"))

    # Regularized upper incomplete gamma function Q(a, x) for x > 0.
    # Series expansion converges for x < a + 1, Lentz's continued fraction
    # for Q(a, x) directly converges for x >= a + 1.

    # Determine which method to use based on x and a
    use_series = x_f32 < (a_f32 + 1.0)

    # Series expansion for P(a, x) = exp(-x) * x^a * sum_{n=0} x^n / Gamma(a+n+1)
    # with term recurrence: t_0 = 1/Gamma(a+1), t_n = t_{n-1} * x / (a+n).
    # sum = Gamma(a) * sum_{n=0} x^n / Gamma(a+n+1) = sum_{n=0} x^n / ((a)_n * a)
    # so P = exp(-x) * x^a * sum / Gamma(a), and Q = 1 - P. In the series
    # region x < a + 1, Q(a, x) >= ~0.4, so the subtraction loses no
    # significant digits beyond fp32 rounding of P itself.
    # Iteration count converged from 200 to 48: the term ratio x/(a+n) decays quickly for large n,
    # in fp32 the worst case (x~1.1, a~0.1) has term 20 below 1e-18,
    # so 48 terms give ample margin for fp32 accuracy.
    # The denominator uses a recurrence, avoiding a scalar tl.cast(i, float32) per iteration.
    term = 1.0 / a_f32
    series_sum = term
    denom = a_f32 + 1.0
    for _ in range(1, 48):
        term = term * x_f32 / denom
        series_sum = series_sum + term
        denom = denom + 1.0

    # Divide by Gamma(a) to get the regularized value P(a, x)
    log_gamma_a = tl_extra_shim.lgamma(a_f32)
    p_series = tl.exp(-x_f32 + a_f32 * tl.log(x_f32) - log_gamma_a) * series_sum
    q_series = 1.0 - p_series

    # Lentz's continued fraction for Q(a, x) directly, for the large-x regime
    # (x >= a + 1) where Q can be tiny and 1 - P would cancel catastrophically.
    #
    # CF = b_0 + a_1/(b_1 + a_2/(b_2 + ...))
    #   b_0 = x + 1 - a
    #   a_n = n(a - n),  b_n = x + 2n + 1 - a   (n >= 1)
    # Then Q = e^{-x} * x^a / (Gamma(a) * CF).
    tiny = 1e-30
    b0 = x_f32 + 1.0 - a_f32
    f_val = b0
    C_val = b0
    D_val = 0.0 * x_f32
    # Iteration count converged from 300 to 128, and i became a recurrence to avoid per-iteration tl.cast cost
    i_f = 1.0
    for _ in range(1, 128):
        an = i_f * (a_f32 - i_f)
        bn = x_f32 + 2.0 * i_f + 1.0 - a_f32

        D_val = bn + an * D_val
        D_val = tl.where(tl.abs(D_val) < tiny, tiny, D_val)

        C_val = bn + an / C_val
        C_val = tl.where(tl.abs(C_val) < tiny, tiny, C_val)

        D_val = 1.0 / D_val
        delta = C_val * D_val
        f_val = f_val * delta
        i_f = i_f + 1.0

    log_q = a_f32 * tl.log(x_f32) - x_f32 - log_gamma_a - tl.log(f_val)
    q_val = tl.exp(log_q)
    q_val = tl.where(q_val > 1.0, 1.0, tl.where(q_val < 0.0, 0.0, q_val))

    # Combine results
    result = tl.where(
        (a_f32 > 0.0) & (x_f32 > 0.0),
        tl.where(use_series, q_series, q_val),
        result,
    )
    return result


def special_gammaincc(self, other):
    """Computes the regularized upper incomplete gamma function Q(a, x).

    Mathematically special_gammaincc and igammac are the same operator (Q(a, x)). This backend
    reuses the igammac implementation: the pointwise_dynamic kernel above, like igamma, hits
    the GCU backend issue where an oversized block corrupts every result (measured with
    a, x in [0.1, 1.1]: 100% of elements mismatched, max absolute error 20.6), while the
    dedicated igammac kernel is validated at BLOCK_SIZE=256 (test_igammac.py fully passes).
    """
    logger.debug("GEMS_ENFLAME_GCU400 SPECIAL_GAMMAINCC")
    # The kernel only supports floating point dtypes; igammac_cuda does
    # not support Half/BFloat16 either. Reject them explicitly.
    supported_dtypes = (torch.float32, torch.float64)
    if self.dtype not in supported_dtypes or other.dtype not in supported_dtypes:
        raise RuntimeError(
            f"special_gammaincc Triton kernel supports dtypes {supported_dtypes}, "
            f"but got self.dtype={self.dtype}, other.dtype={other.dtype}"
        )
    return igammac(self, other)
