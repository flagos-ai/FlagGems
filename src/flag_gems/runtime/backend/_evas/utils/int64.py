"""Exact two-word operations for the EVAS backend's 32-bit vector ISA."""

import triton
import triton.language as tl
from triton.language.extra.evas.libdevice import _word_window


@triton.jit
def scaled_add_words(
    a0,
    a1,
    b0,
    b1,
    alpha_low: tl.constexpr,
    alpha_high: tl.constexpr,
    subtract: tl.constexpr,
):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    low = b0 * alpha_low
    high = tl.umulhi(b0, alpha_low) + b1 * alpha_low + b0 * alpha_high
    if subtract:
        high = ~high + (low == 0).to(tl.uint32)
        low = ~low + 1
    result_low = a0 + low
    carry = ((a0 & low) | ((a0 | low) & ~result_low)) >> 31
    return result_low, a1 + high + carry


@triton.jit
def mul_words(a0, a1, b0, b1):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    low = a0 * b0
    high = tl.umulhi(a0, b0) + a1 * b0 + a0 * b1
    return low, high


@triton.jit
def compare_words(a0, a1, b0, b1, operation: tl.constexpr):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    equal = (a0 == b0) & (a1 == b1)
    if operation == "eq":
        return equal
    if operation == "ne":
        return ~equal
    # Each ordered comparison uses at most 16 significant bits; the SDK's
    # internal fp32 conversion therefore cannot merge distinct integers.
    less = (a0 & 65535) < (b0 & 65535)
    next_a, next_b = a0 >> 16, b0 >> 16
    less = (next_a < next_b) | ((next_a == next_b) & less)
    next_a, next_b = a1 & 65535, b1 & 65535
    less = (next_a < next_b) | ((next_a == next_b) & less)
    next_a, next_b = a1.to(tl.int32) >> 16, b1.to(tl.int32) >> 16
    less = (next_a < next_b) | ((next_a == next_b) & less)
    if operation == "lt":
        return less
    if operation == "le":
        return less | equal
    if operation == "gt":
        return ~(less | equal)
    return ~less


@triton.jit
def fp32_from_words(low, high):
    low, high = low.to(tl.uint32), high.to(tl.uint32)
    negative = high.to(tl.int32) < 0
    magnitude_low = tl.where(negative, ~low + 1, low)
    magnitude_high = tl.where(negative, ~high + (low == 0).to(tl.uint32), high)
    has_high = magnitude_high != 0
    leading = tl.where(has_high, magnitude_high, magnitude_low)
    exponent = tl.full(leading.shape, 0, tl.int32)
    # Find the highest set bit using only exact comparisons with zero.
    for bit in tl.static_range(4, -1, -1):
        step = tl.where((leading >> (1 << bit)) != 0, 1 << bit, 0)
        exponent += step
        leading = leading >> step
    exponent += tl.where(has_high, 32, 0)

    shift = tl.maximum(exponent - 23, 0)
    words = (magnitude_low, magnitude_high)
    significand = _word_window(words, shift)
    significand = tl.where(
        exponent < 23, magnitude_low << tl.maximum(23 - exponent, 0), significand
    )
    guard_shift = tl.maximum(shift - 1, 0)
    guard = tl.where(shift > 0, _word_window(words, guard_shift) & 1, 0)
    low_mask = tl.where(guard_shift >= 32, -1, (1 << (guard_shift & 31)) - 1)
    high_mask = (1 << tl.maximum(guard_shift - 32, 0)) - 1
    sticky = ((magnitude_low & low_mask) != 0) | ((magnitude_high & high_mask) != 0)
    increment = guard & (sticky | ((significand & 1) != 0)).to(tl.uint32)
    rounded = significand + increment
    overflow = rounded >> 24
    rounded = rounded >> overflow
    exponent += overflow.to(tl.int32)

    # Construct the RNE result directly, avoiding two fp32 conversions and the
    # double rounding of high*2**32 + low near halfway values.
    bits = ((exponent + 127).to(tl.uint32) << 23) | (rounded & 0x7FFFFF)
    bits |= negative.to(tl.uint32) << 31
    bits = tl.where((magnitude_low | magnitude_high) == 0, 0, bits)
    return bits.to(tl.float32, bitcast=True)
