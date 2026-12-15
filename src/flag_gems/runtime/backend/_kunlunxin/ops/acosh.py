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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


# Without an explicit CodeGenConfig, pointwise_dynamic specializes the kernel
# per input shape on XPU -> per-shape recompile -> IR explosion, and the default
# tiny tile no-unroll codegen underutilizes the XPU badly (baseline ~0.019-0.83x
# torch, with 16M-element shapes running at ~42ms vs ~0.79ms native).
# kunlunAutoGrid=True + prefer_1d_tile + bounded tile makes the kernel
# shape-independent so it compiles ONCE and covers large tensors. Mirrors
# acos/asin/logaddexp2. isCloseVectorization stays False (vec OPEN) as this is
# a log/sqrt transcendental kernel.
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def acosh_kernel(x):
    # acosh(x) = log(x + sqrt(x*x - 1)); domain [1, inf), NaN for x < 1.
    # The naive form has two failure windows in the official test grid:
    #   * x near fp32/bf16 max: x*x overflows to inf, so sqrt and log give
    #     inf instead of ~89, failing every [0, max] case;
    #   * x <= -1e4: x*x - 1 rounds to x*x, so log(x + |x|) = log(0) = -inf
    #     instead of ATen's NaN, failing every [min, 0] case.
    # The factored identity log(x) + log(1 + sqrt(1 - 1/x^2)) has no overflow
    # window inside the domain, and NaN flows naturally for x < 1 (the radicand
    # 1 - 1/x^2 goes negative, and log(x) is NaN for x <= 0), so no explicit
    # domain guard is needed.  1/x^2 is computed as rsqrt(x*x)^2 instead of a
    # division: on XPU the div costs ~70% extra vs the naive kernel while rsqrt
    # is nearly free (mirrors src/flag_gems/ops/acosh.py, but cheaper).
    x_f32 = x.to(tl.float32)
    inv_sqrt = tl.rsqrt(x_f32 * x_f32)
    sqrt_term = tl.sqrt(1.0 - inv_sqrt * inv_sqrt)
    return tl.log(x_f32) + tl.log(1.0 + sqrt_term)


def acosh(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH")
    return acosh_kernel(A)


def acosh_(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH_")
    # ATen rejects in-place acosh on integer and bool inputs (the float result
    # cannot be cast back into the output buffer); mirror that instead of
    # silently truncating (mirrors src/flag_gems/ops/acosh.py).
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )
    acosh_kernel(A, out0=A)
    return A
