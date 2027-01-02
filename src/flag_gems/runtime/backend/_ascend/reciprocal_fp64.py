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

from dataclasses import replace

import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.div_fp64 import _rounded_binary64
from flag_gems.runtime.backend._ascend.fmod_fp64 import _decode_magnitude, _raw_bits
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config


@triton.jit
def _mul27(a, b):
    # Each limb product fits int32, which is supported by Ascend's vector
    # multiply. Widen only for carry and shift operations.
    mask14: tl.constexpr = (1 << 14) - 1
    lo_a = (a & mask14).to(tl.int32)
    hi_a = (a >> 14).to(tl.int32)
    lo_b = (b & mask14).to(tl.int32)
    hi_b = (b >> 14).to(tl.int32)
    low = (lo_a * lo_b).to(tl.int64)
    cross = (lo_a * hi_b + hi_a * lo_b).to(tl.int64)
    high = (hi_a * hi_b).to(tl.int64)
    return low + (cross << 14) + (high << 28)


@triton.jit
def _fp64_mul_bits(x, y):
    sign_mask: tl.constexpr = -0x8000000000000000
    inf: tl.constexpr = 0x7FF0000000000000
    quiet: tl.constexpr = 0x0008000000000000
    one: tl.constexpr = 0x3FF0000000000000
    mask27: tl.constexpr = (1 << 27) - 1

    ax = x & 0x7FFFFFFFFFFFFFFF
    ay = y & 0x7FFFFFFFFFFFFFFF
    a = tl.where((ax == 0) | (ax >= inf), one, ax)
    b = tl.where((ay == 0) | (ay >= inf), one, ay)
    ma, ea = _decode_magnitude(a)
    mb, eb = _decode_magnitude(b)

    # Form the full 106-bit product in two limbs; every partial and
    # intermediate sum fits signed int64. Round only after combining them.
    lo_a = ma & mask27
    hi_a = ma >> 27
    lo_b = mb & mask27
    hi_b = mb >> 27
    low_product = _mul27(lo_a, lo_b)
    cross = _mul27(lo_a, hi_b) + _mul27(hi_a, lo_b) + (low_product >> 27)
    upper = _mul27(hi_a, hi_b) + (cross >> 27)
    lower = ((cross & mask27) << 27) | (low_product & mask27)
    carry = upper >= (1 << 51)
    drop = 52 + carry.to(tl.int64)
    q = (upper << (54 - drop)) | (lower >> drop)
    divisor = 1 << drop
    remainder = lower & (divisor - 1)
    exponent = ea + eb - 2046 + carry.to(tl.int32)
    magnitude = _rounded_binary64(q, remainder, divisor, exponent)

    magnitude = tl.where((ax == 0) | (ay == 0), 0, magnitude)
    magnitude = tl.where((ax == inf) | (ay == inf), inf, magnitude)
    result = magnitude | ((x ^ y) & sign_mask)
    invalid = ((ax == inf) & (ay == 0)) | ((ay == inf) & (ax == 0))
    result = tl.where(invalid, inf | quiet, result)
    result = tl.where(ay > inf, y | quiet, result)
    return tl.where(ax > inf, x | quiet, result)


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=replace(get_codegen_config(), max_tile_size=64),
)
@triton.jit
def _reciprocal_backward_fp64_bits(
    grad, result, NEG_GRAD: tl.constexpr, NEG_RESULT: tl.constexpr
):
    sign: tl.constexpr = -0x8000000000000000
    if NEG_GRAD:
        grad = grad ^ sign
    if NEG_RESULT:
        result = result ^ sign
    # ATen rounds the square to binary64 before multiplying by -grad.
    squared = _fp64_mul_bits(result, result)
    return _fp64_mul_bits(grad ^ sign, squared)


def reciprocal_backward_fp64(grad, result, out):
    _reciprocal_backward_fp64_bits(
        _raw_bits(grad),
        _raw_bits(result),
        grad.is_neg(),
        result.is_neg(),
        out0=_raw_bits(out),
    )
    return out
