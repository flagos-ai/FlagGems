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

"""Storage casts for the FP32 opmath used by 3D grid sampling on Ascend."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry


@triton.jit
def _decode_f64(lo, hi):
    sign = hi & (-2147483648)
    exp = (hi >> 20) & 0x7FF
    fraction_hi = hi & 0x000FFFFF
    fraction = (fraction_hi << 3) | ((lo >> 29) & 7)
    tail = lo & 0x1FFFFFFF
    round_up = (tail > 0x10000000) | ((tail == 0x10000000) & ((fraction & 1) != 0))
    normal = ((exp - 896) << 23) + fraction + round_up.to(tl.int32)

    shift = tl.maximum(1, tl.minimum(897 - exp, 24))
    leading = fraction | 0x00800000
    unit = 1 << (shift - 1)
    sub = leading >> shift
    sticky = ((leading & (unit - 1)) != 0) | (tail != 0)
    sub_round_up = ((leading & unit) != 0) & (sticky | ((sub & 1) != 0))
    subnormal = sub + sub_round_up.to(tl.int32)

    encoded = tl.where(exp >= 897, normal, subnormal)
    encoded = tl.where(exp < 873, 0, encoded)
    encoded = tl.where(exp > 1150, 0x7F800000, encoded)
    is_nan = (exp == 2047) & ((fraction_hi != 0) | (lo != 0))
    encoded = tl.where(is_nan, 0x7FC00000, encoded)
    return (sign | encoded).to(tl.float32, bitcast=True)


@triton.jit
def _encode_f64(value):
    bits = value.to(tl.int32, bitcast=True)
    sign = bits & (-2147483648)
    exp = (bits >> 23) & 0xFF
    fraction = bits & 0x007FFFFF
    norm = fraction
    adjustment = tl.full(exp.shape, 0, tl.int32)
    for power in tl.static_range(4, -1, -1):
        step = 1 << power
        shift = tl.where(norm < (1 << (24 - step)), step, 0)
        norm = norm << shift
        adjustment += shift
    subnormal = (exp == 0) & (fraction != 0)
    exponent = tl.where(exp == 0, tl.where(subnormal, 897 - adjustment, 0), exp + 896)
    exponent = tl.where(exp == 255, 2047, exponent)
    mantissa = tl.where(subnormal, norm & 0x007FFFFF, fraction)
    return mantissa << 29, sign | (exponent << 20) | (mantissa >> 3)


@libentry()
@triton.jit
def _decode_f64_tensor(
    Words,
    Out,
    size: tl.constexpr,
    shape: tl.constexpr,
    strides: tl.constexpr,
    block: tl.constexpr,
):
    for tile in range(tl.program_id(0), tl.cdiv(size, block), tl.num_programs(0)):
        i = tile.to(tl.int64) * block + tl.arange(0, block)
        unspecified = i
        index = tl.full((block,), 0, tl.int64)
        for axis in tl.static_range(4, -1, -1):
            index += (unspecified % shape[axis]) * strides[axis]
            unspecified //= shape[axis]
        low = tl.load(Words + 2 * index, i < size, 0)
        high = tl.load(Words + 2 * index + 1, i < size, 0)
        tl.store(Out + i, _decode_f64(low, high), i < size)


@libentry()
@triton.jit
def _encode_f64_tensor(Value, Words, size: tl.constexpr, block: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(size, block), tl.num_programs(0)):
        i = tile.to(tl.int64) * block + tl.arange(0, block)
        value = tl.load(Value + i, i < size, 0)
        low, high = _encode_f64(value)
        tl.store(Words + 2 * i, low, i < size)
        tl.store(Words + 2 * i + 1, high, i < size)


def _from_fp64(x):
    result = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    if x.numel():
        _decode_f64_tensor[(min(40, triton.cdiv(x.numel(), 256)),)](
            triton.reinterpret(x, tl.int32),
            result,
            x.numel(),
            tuple(x.shape),
            x.stride(),
            256,
        )
    return result


def _to_fp64(x):
    result = torch.empty(x.shape, device=x.device, dtype=torch.float64)
    if x.numel():
        _encode_f64_tensor[(min(40, triton.cdiv(x.numel(), 256)),)](
            x,
            triton.reinterpret(result, tl.int32),
            x.numel(),
            256,
        )
    return result
