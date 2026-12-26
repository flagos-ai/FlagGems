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

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.fmod_fp64 import (
    _decode_magnitude,
    _input_binary64_bits,
    _raw_bits,
    source_storage,
)
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.scalar_promotion import scalar_payload


@triton.jit
def _pack_normal(significand, exponent):
    carry = significand >= (1 << 53)
    significand = tl.where(carry, significand >> 1, significand)
    exponent = exponent + carry.to(tl.int32)
    bits = ((exponent.to(tl.int64) + 1023) << 52) | (significand & 0x000FFFFFFFFFFFFF)
    return tl.where(exponent > 1023, 0x7FF0000000000000, bits)


@triton.jit
def _rounded_binary64(q, rem, divisor, exponent):
    twice = rem << 1
    increment = (twice > divisor) | ((twice == divisor) & ((q & 1) != 0))
    normal = _pack_normal(q + increment.to(tl.int64), exponent)
    shift = tl.minimum(tl.maximum(-1022 - exponent, 1), 53)
    mantissa = q >> shift
    discarded = q & ((1 << shift.to(tl.int64)) - 1)
    half = 1 << (shift.to(tl.int64) - 1)
    increment = (discarded > half) | (
        (discarded == half) & ((rem != 0) | ((mantissa & 1) != 0))
    )
    subnormal = mantissa + increment.to(tl.int64)
    subnormal = tl.where(exponent < -1075, 0, subnormal)
    return tl.where(exponent < -1022, subnormal, normal)


@triton.jit
def _division_magnitude(ax, ay, negative, MODE: tl.constexpr):
    mx, ex = _decode_magnitude(ax)
    my, ey = _decode_magnitude(ay)
    doubled = mx < my
    exponent = ex - ey - doubled.to(tl.int32)
    rem = tl.where(doubled, mx << 1, mx) - my
    q = tl.full(rem.shape, 1, tl.int64)
    # Produce the normalized 53-bit quotient and its exact residual.
    for _ in range(52):
        doubled_rem = rem << 1
        take = doubled_rem >= my
        q = (q << 1) | take.to(tl.int64)
        rem = doubled_rem - tl.where(take, my, 0)
    mag = _rounded_binary64(q, rem, my, exponent)
    if MODE == 1:
        # Native trunc division truncates the already-rounded quotient.
        result_exp = ((mag >> 52) - 1023).to(tl.int32)
        clear = tl.minimum(tl.maximum(52 - result_exp, 0), 52).to(tl.int64)
        truncated = mag & ~((1 << clear) - 1)
        mag = tl.where(result_exp < 0, 0, truncated)
    elif MODE == 2:
        # Floor uses the mathematical residual: rounding x/y first would
        # misclassify values immediately below a positive integer.
        shift = tl.minimum(tl.maximum(52 - exponent, 0), 52).to(tl.int64)
        step = 1 << shift
        discarded = q & (step - 1)
        increase = negative & ((discarded != 0) | (rem != 0))
        rounded = _pack_normal(q - discarded + tl.where(increase, step, 0), exponent)
        rounded = tl.where(
            exponent < 0, tl.where(negative, 0x3FF0000000000000, 0), rounded
        )
        mag = tl.where(exponent > 52, mag, rounded)
    return mag


# CANN's vector pipeline can broadcast i64, not f64. Carry IEEE binary64
# as raw int64 throughout; bound the tile for the software-division state.
@pointwise_dynamic(
    is_tensor=[True, False, False, False, False, False, False],
    dtypes=[
        None,
        None,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
    ],
    promotion_methods=[(0, "DEFAULT")],
    config=replace(get_codegen_config(), max_tile_size=64),
)
@triton.jit
def _scalar_div_fp64_bits(
    inp,
    scalar,
    REVERSE: tl.constexpr,
    NEG_IN: tl.constexpr,
    NEG_OUT: tl.constexpr,
    MODE: tl.constexpr,
    SOURCE_INT_BITS: tl.constexpr,
):
    sign_mask: tl.constexpr = -0x8000000000000000
    inf: tl.constexpr = 0x7FF0000000000000
    quiet: tl.constexpr = 0x0008000000000000
    one: tl.constexpr = 0x3FF0000000000000
    inp = _input_binary64_bits(inp, NEG_IN, SOURCE_INT_BITS)
    scalar = scalar.to(tl.int64)
    if REVERSE:
        x = scalar
        y = inp
    else:
        x = inp
        y = scalar
    sign = (x ^ y) & sign_mask
    negative = sign != 0
    ax = x & 0x7FFFFFFFFFFFFFFF
    ay = y & 0x7FFFFFFFFFFFFFFF
    # Special values are selected after the finite integer computation.
    a = tl.where((ax == 0) | (ax >= inf), one, ax)
    b = tl.where((ay == 0) | (ay >= inf), one, ay)
    magnitude = _division_magnitude(a, b, negative, MODE)
    magnitude = tl.where((ax == 0) | (ay == inf), 0, magnitude)
    magnitude = tl.where((ax == inf) | (ay == 0), inf, magnitude)
    invalid = ((ax == inf) & (ay == inf)) | ((ax == 0) & (ay == 0))
    if MODE == 2:
        magnitude = tl.where((ay == inf) & (ax != 0) & negative, one, magnitude)
        invalid = invalid | ((ax == inf) & (ay != 0))
    result = magnitude | sign
    result = tl.where(invalid, inf | quiet, result)
    result = tl.where(ay > inf, y | quiet, result)
    result = tl.where(ax > inf, x | quiet, result)
    if NEG_OUT:
        result ^= sign_mask
    return result


def scalar_divide(inp, scalar, out, mode, *, reverse):
    if out.numel() != 0:
        bits, _ = scalar_payload(float(scalar), torch.float64)
        storage, int_bits = source_storage(inp)
        _scalar_div_fp64_bits(
            storage,
            bits,
            reverse,
            inp.is_neg(),
            out.is_neg(),
            mode,
            int_bits,
            out0=_raw_bits(out),
        )
    return out
