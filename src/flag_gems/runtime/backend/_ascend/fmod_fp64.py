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


import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import scalar_payload


@triton.jit
def _shift_to_hidden_bit(mantissa):
    shift = tl.full(mantissa.shape, 0, tl.int32)
    for bit in tl.static_range(5, -1, -1):
        # static_range already makes bit constexpr. Do not rebind a
        # constexpr local across iterations in the Ascend frontend.
        take = (mantissa >> (53 - (1 << bit))) == 0
        mantissa = tl.where(take, mantissa << (1 << bit), mantissa)
        shift += tl.where(take, 1 << bit, 0)
    return mantissa, shift


@triton.jit
def _decode_magnitude(bits):
    exp = (bits >> 52).to(tl.int32)
    frac = bits & 0x000FFFFFFFFFFFFF
    subnormal_mantissa, shift = _shift_to_hidden_bit(frac)
    mantissa = tl.where(exp == 0, subnormal_mantissa, frac | (1 << 52))
    return mantissa, tl.where(exp == 0, 1 - shift, exp)


SIGNED_FP64_SOURCE_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


@triton.jit
def _input_binary64_bits(value, NEG_IN: tl.constexpr, SOURCE_INT_BITS: tl.constexpr):
    # Keep the two constexpr branches structurally separate. The Ascend
    # frontend can visit statements after a constexpr early return.
    if SOURCE_INT_BITS == 0:
        return value ^ (-0x8000000000000000) if NEG_IN else value
    else:
        # Normalize the magnitude with integer shifts and round to binary64's
        # 53-bit significand (nearest, ties to even). No device f64 cast.
        value = value.to(tl.int64)
        is_min_i64 = value == -0x8000000000000000
        safe = tl.where(is_min_i64, 0, value)
        magnitude = tl.where(safe < 0, -safe, safe)
        normalized = magnitude
        shift = tl.full(value.shape, 0, tl.int32)
        for bit in tl.static_range(5, -1, -1):
            take = (normalized >> (63 - (1 << bit))) == 0
            amount = tl.where(take, 1 << bit, 0)
            normalized = normalized << amount
            shift += amount

        sig = normalized >> 10
        tail = normalized & 1023
        increment = (tail > 512) | ((tail == 512) & ((sig & 1) != 0))
        sig = sig + increment.to(tl.int64)
        carry = sig >= (1 << 53)
        sig = tl.where(carry, sig >> 1, sig)
        exponent = 1085 - shift.to(tl.int64) + carry.to(tl.int64)
        bits = (exponent << 52) | (sig & 0x000FFFFFFFFFFFFF)
        bits = tl.where(magnitude == 0, 0, bits)
        bits = tl.where(is_min_i64, 0x43E0000000000000, bits)
        negative = value < 0
        if NEG_IN:
            # An integer lazy negation wraps its own minimum value.
            minimum: tl.constexpr = -(1 << (SOURCE_INT_BITS - 1))
            negative = negative ^ ((value != minimum) & (value != 0))
        return bits | tl.where(negative, -0x8000000000000000, 0)


@triton.jit
def _fmod_fp64_bits(x, y, NEG_OUT: tl.constexpr):
    sign_mask: tl.constexpr = -0x8000000000000000
    inf: tl.constexpr = 0x7FF0000000000000
    quiet: tl.constexpr = 0x0008000000000000
    ax = x & 0x7FFFFFFFFFFFFFFF
    ay = y & 0x7FFFFFFFFFFFFFFF
    reduce = (ax >= ay) & (ax < inf) & (ay > 0) & (ay < inf)
    mx, ex = _decode_magnitude(ax)
    my, ey = _decode_magnitude(ay)
    gap = tl.where(reduce, ex - ey, 0)
    steps = tl.max(tl.reshape(gap, (gap.numel,)), 0)
    # Binary long division on exact 53-bit significands. The running
    # remainder fits below 2**54; no FP64 operation or division is required.
    for bit in range(steps):
        reduced = tl.where(mx >= my, mx - my, mx)
        mx = tl.where(bit < gap, reduced << 1, mx)
    mx = tl.where(mx >= my, mx - my, mx)
    mx, shift = _shift_to_hidden_bit(mx)
    exp = ey - shift
    frac = mx & 0x000FFFFFFFFFFFFF
    subnormal = mx >> tl.minimum(tl.maximum(1 - exp, 0), 52)
    magnitude = tl.where(exp > 0, (exp.to(tl.int64) << 52) | frac, subnormal)
    magnitude = tl.where(mx == 0, 0, magnitude)
    result = tl.where(reduce, magnitude | (x & sign_mask), x)
    result = tl.where((ax == inf) | (ay == 0), inf | quiet, result)
    result = tl.where(ay > inf, y | quiet, result)
    result = tl.where(ax > inf, x | quiet, result)
    if NEG_OUT:
        result = result ^ sign_mask
    return result


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, "DEFAULT")],
)
@triton.jit
def _fmod_fp64_scalar_bits(
    x, y, NEG_IN: tl.constexpr, NEG_OUT: tl.constexpr, SOURCE_INT_BITS: tl.constexpr
):
    x = _input_binary64_bits(x, NEG_IN, SOURCE_INT_BITS)
    return _fmod_fp64_bits(x, y.to(tl.int64), NEG_OUT)


@pointwise_dynamic(
    is_tensor=[True, True, False, False, False, False, False],
    dtypes=[
        None,
        None,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
    ],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def _fmod_fp64_tensor_bits(
    x,
    y,
    NEG_X: tl.constexpr,
    NEG_Y: tl.constexpr,
    NEG_OUT: tl.constexpr,
    SOURCE_INT_BITS_X: tl.constexpr,
    SOURCE_INT_BITS_Y: tl.constexpr,
):
    x = _input_binary64_bits(x, NEG_X, SOURCE_INT_BITS_X)
    y = _input_binary64_bits(y, NEG_Y, SOURCE_INT_BITS_Y)
    return _fmod_fp64_bits(x, y, NEG_OUT)


def _raw_bits(tensor):
    # Same itemsize preserves storage, offsets and strides.
    physical = tensor._neg_view() if tensor.is_neg() else tensor
    return physical.view(torch.int64)


def source_storage(inp):
    if inp.dtype == torch.float64:
        return _raw_bits(inp), 0
    physical = inp._neg_view() if inp.is_neg() else inp
    return physical, inp.element_size() * 8


def scalar_forward(inp, value, out):
    if out.numel() != 0:
        bits, _ = scalar_payload(float(value), torch.float64)
        storage, int_bits = source_storage(inp)
        _fmod_fp64_scalar_bits(
            storage, bits, inp.is_neg(), out.is_neg(), int_bits, out0=_raw_bits(out)
        )
    return out


def tensor_forward(lhs, rhs, out):
    if out.numel() != 0:
        lhs_storage, lhs_int_bits = source_storage(lhs)
        rhs_storage, rhs_int_bits = source_storage(rhs)
        _fmod_fp64_tensor_bits(
            lhs_storage,
            rhs_storage,
            lhs.is_neg(),
            rhs.is_neg(),
            out.is_neg(),
            lhs_int_bits,
            rhs_int_bits,
            out0=_raw_bits(out),
        )
    return out
