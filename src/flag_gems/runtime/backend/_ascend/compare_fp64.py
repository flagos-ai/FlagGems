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

from flag_gems.runtime.backend._ascend.clamp_fp64 import _fp64_key, _fp64_nan, _raw_bits
from flag_gems.runtime.backend._ascend.fmod_fp64 import (
    _input_binary64_bits,
    _shift_to_hidden_bit,
)
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import scalar_payload


@triton.jit
def _compare_keys(x, y, OP: tl.constexpr):
    x_key, y_key = _fp64_key(x), _fp64_key(y)
    unordered = _fp64_nan(x) | _fp64_nan(y)
    if OP == "ne":
        return unordered | (x_key != y_key)
    elif OP == "gt":
        return ~unordered & (x_key > y_key)
    elif OP == "ge":
        return ~unordered & (x_key >= y_key)
    elif OP == "lt":
        return ~unordered & (x_key < y_key)
    else:
        return ~unordered & (x_key <= y_key)


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, "ALWAYS_BOOL")],
)
@triton.jit
def _compare_fp64_bits(x, scalar, OP: tl.constexpr, NEG_IN: tl.constexpr):
    if NEG_IN:
        x = x ^ (-0x8000000000000000)
    return _compare_keys(x, scalar.to(tl.int64), OP)


@triton.jit
def _small_float_bits(x, FRAC: tl.constexpr, EXP: tl.constexpr, BIAS: tl.constexpr):
    raw = x.to(tl.int64)
    exp_mask: tl.constexpr = (1 << EXP) - 1
    frac = raw & ((1 << FRAC) - 1)
    exp = (raw >> FRAC) & exp_mask
    wide_frac = frac << (52 - FRAC)
    wide_exp = tl.where(exp == exp_mask, 2047, exp + (1023 - BIAS))
    normalized, shift = _shift_to_hidden_bit(frac)
    wide_frac = tl.where(exp == 0, normalized, wide_frac) & 0x000FFFFFFFFFFFFF
    wide_exp = tl.where(exp == 0, 1076 - BIAS - FRAC - shift, wide_exp)
    wide_exp = tl.where((exp == 0) & (frac == 0), 0, wide_exp)
    return (wide_exp << 52) | wide_frac


@triton.jit
def _unsigned_bits(x, WIDTH: tl.constexpr, NEG: tl.constexpr):
    value = x.to(tl.int64)
    if WIDTH < 64:
        if NEG:
            value = -value
        value = value & ((1 << WIDTH) - 1)
        return _input_binary64_bits(value, False, 64)
    if NEG:
        minimum = value == -0x8000000000000000
        safe = tl.where(minimum, 0, value)
        value = tl.where(minimum, value, -safe)

    bits = _input_binary64_bits(value, False, 64)
    # The unsigned high half needs 11 dropped bits rather than 10.
    sig = (value >> 11) & 0x001FFFFFFFFFFFFF
    tail = value & 2047
    up = (tail > 1024) | ((tail == 1024) & ((sig & 1) != 0))
    sig = sig + up.to(tl.int64)
    carry = sig == (1 << 53)
    upper_bits = ((1086 + carry.to(tl.int64)) << 52) | (sig & 0x000FFFFFFFFFFFFF)
    return tl.where(value < 0, upper_bits, bits)


@triton.jit
def _comparison_operand_bits(x, FORMAT: tl.constexpr, NEG: tl.constexpr):
    if FORMAT[0] == "float":
        mag = _small_float_bits(x, FORMAT[1], FORMAT[2], FORMAT[3])
        negative = (x < 0) ^ NEG
        return mag | tl.where(negative, -0x8000000000000000, 0)
    elif FORMAT[0] == "unsigned":
        return _unsigned_bits(x, FORMAT[1], NEG)
    else:
        # Includes raw FP64 storage (format width 0) and signed integers.
        return _input_binary64_bits(x, NEG, FORMAT[1])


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
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def _compare_fp64_tensors(
    x,
    y,
    OP: tl.constexpr,
    FX: tl.constexpr,
    FY: tl.constexpr,
    NX: tl.constexpr,
    NY: tl.constexpr,
):
    a = _comparison_operand_bits(x, FX, NX)
    b = _comparison_operand_bits(y, FY, NY)
    return _compare_keys(a, b, OP)


_FLOAT_FORMATS = {
    torch.float16: (torch.int16, ("float", 10, 5, 15)),
    torch.bfloat16: (torch.int16, ("float", 7, 8, 127)),
    torch.float32: (torch.int32, ("float", 23, 8, 127)),
}
_UNSIGNED_FORMATS = {
    torch.bool: (torch.bool, 8),
    torch.uint8: (torch.int8, 8),
    torch.uint16: (torch.int16, 16),
    torch.uint32: (torch.int32, 32),
    torch.uint64: (torch.int64, 64),
}


def _storage_format(inp):
    if inp.dtype == torch.float64:
        return _raw_bits(inp), ("signed", 0)
    physical = inp._neg_view() if inp.is_neg() else inp
    if inp.dtype in _FLOAT_FORMATS:
        dtype, fmt = _FLOAT_FORMATS[inp.dtype]
        return physical.view(dtype), fmt
    if inp.dtype in _UNSIGNED_FORMATS:
        dtype, width = _UNSIGNED_FORMATS[inp.dtype]
        return physical.view(dtype), ("unsigned", width)
    return physical, ("signed", inp.element_size() * 8)


def compare_tensor(a, b, out, op):
    """Compare two real tensors in the common FP64 dtype without FP64 ALU."""
    if out.numel() == 0:
        return out
    x, fx = _storage_format(a)
    y, fy = _storage_format(b)
    return _compare_fp64_tensors(x, y, op, fx, fy, a.is_neg(), b.is_neg(), out0=out)


def compare_scalar(inp, value, op):
    neg = inp.is_neg()
    if isinstance(value, int):
        if value < -(1 << 63):
            raise OverflowError("can't convert negative int to unsigned")
        if value >= 1 << 64:
            raise OverflowError("int too big to convert")
        if neg and value >= 1 << 63:
            # ATen's lazy-neg scalar path cannot negate an unsigned-only value.
            raise RuntimeError(
                "value cannot be converted to type int64_t without overflow"
            )
    bits, _ = scalar_payload(float(value), torch.float64)
    out = torch.empty(inp.shape, dtype=torch.bool, device=inp.device)
    if inp.numel() == 0:
        return out
    # BiSheng cannot broadcast an FP64 scalar; compare ordered int64 bit
    # keys without rounding either operand or materializing strided inputs.
    return _compare_fp64_bits(_raw_bits(inp), bits, op, neg, out0=out)
