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

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.triton_lang_extension import div_rn


@triton.jit
def _normalize_f32_magnitude(value):
    shift = tl.full(value.shape, 0, tl.int32)
    for bit in tl.static_range(4, -1, -1):
        take = (value >> (24 - (1 << bit))) == 0
        amount = tl.where(take, 1 << bit, 0)
        value = value << amount
        shift += amount
    return value, shift


@triton.jit
def _decode_f32_magnitude(bits):
    exponent = bits >> 23
    fraction = bits & 0x007FFFFF
    mantissa, shift = _normalize_f32_magnitude(fraction)
    mantissa = tl.where(exponent == 0, mantissa, fraction | 0x00800000)
    exponent = tl.where(exponent == 0, 1 - shift, exponent)
    return mantissa, exponent


@triton.jit
def fmod_f32(a, b):
    """FP32 fmod without Ascend libdevice's unsupported floating remainder."""
    x = a.to(tl.int32, bitcast=True)
    y = b.to(tl.int32, bitcast=True)
    sign = x & (-0x80000000)
    ax = x & 0x7FFFFFFF
    ay = y & 0x7FFFFFFF
    inf: tl.constexpr = 0x7F800000
    quiet: tl.constexpr = 0x00400000
    one: tl.constexpr = 0x3F800000

    # Match the Ascend FP64 fmod long division with 24-bit significands.
    # Reduction starts only for finite ax >= ay > 0, and intermediates
    # stay below 2**25 even when their exponent distance is 276.
    active = (ax >= ay) & (ax < inf) & (ay > 0) & (ay < inf)
    rem, ea = _decode_f32_magnitude(tl.where(active, ax, one))
    mb, eb = _decode_f32_magnitude(tl.where(active, ay, one))
    gap = ea - eb
    steps = tl.max(tl.reshape(gap, (gap.numel,)), 0)
    for bit in range(steps):
        reduced = tl.where(rem >= mb, rem - mb, rem)
        rem = tl.where(bit < gap, reduced << 1, rem)
    rem = tl.where(rem >= mb, rem - mb, rem)

    norm, shift = _normalize_f32_magnitude(rem)
    exponent = eb - shift
    normal = (tl.maximum(exponent, 1) << 23) | (norm & 0x007FFFFF)
    subnormal = norm >> tl.minimum(tl.maximum(1 - exponent, 0), 24)
    result = tl.where(exponent > 0, normal, subnormal)
    result = tl.where(rem == 0, 0, result)
    result = tl.where((ax < ay) | (ay == inf), ax, result) | sign
    result = tl.where((ax == inf) | (ay == 0), inf | quiet, result)
    result = tl.where(ay > inf, y | quiet, result)
    result = tl.where(ax > inf, x | quiet, result)
    return result.to(tl.float32, bitcast=True)


@pointwise_dynamic(
    promotion_methods=[(0, 1, "DEFAULT")],
    config=replace(get_codegen_config(), max_tile_size=128),
)
@triton.jit
def floor_divide_f32_tensors(x, y):
    # Match the ATen floating floor-division correction, using FP32 opmath
    # without rounding the mixed operands to FP16 first.
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    remainder = fmod_f32(a, b)
    sign = (a.to(tl.int32, bitcast=True) ^ b.to(tl.int32, bitcast=True)) & (-0x80000000)
    q = div_rn(a - remainder, b)
    q = tl.where((remainder != 0.0) & ((a < 0.0) ^ (b < 0.0)), q - 1.0, q)
    floored = tl.floor(q)
    floored = tl.where(q - floored > 0.5, floored + 1.0, floored)
    floored = tl.where(q == 0.0, sign.to(tl.float32, bitcast=True), floored)
    return tl.where(b == 0.0, a / b, floored)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=replace(get_codegen_config(), max_tile_size=128),
)
@triton.jit
def fmod_low_tensor(x, y, DTYPE: tl.constexpr):
    # Unlike division, fmod follows the result dtype before widening.
    return fmod_f32(x.to(DTYPE).to(tl.float32), y.to(DTYPE).to(tl.float32))
