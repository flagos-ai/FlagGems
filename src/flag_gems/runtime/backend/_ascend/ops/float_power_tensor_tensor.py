# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import struct

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils.shape_utils import broadcasted_stride

logger = logging.getLogger(__name__)


@triton.jit
def _exp2_reduced(r):
    # Degree 7 Taylor expansion of exp(r * log(2)) on [-0.5, 0.5].
    p = tl.full(r.shape, 0.0000152527338040598, tl.float32)
    p = tl.fma(r, p, 0.000154035303933816)
    p = tl.fma(r, p, 0.00133335581464284)
    p = tl.fma(r, p, 0.00961812910762848)
    p = tl.fma(r, p, 0.0555041086648216)
    p = tl.fma(r, p, 0.240226506959101)
    p = tl.fma(r, p, 0.693147180559945)
    offset = r * p
    rounded = 1.0 + offset
    # Recover the final FP32 addition's rounding residual. It can be stored
    # in the extra Double mantissa bits without another floating operation.
    return rounded, (1.0 - rounded) + offset


@triton.jit
def _subnormal_double(mantissa, unbiased_exp):
    # A Double subnormal is integer multiples of 2**-1074. Reconstruct that
    # count as a normal FP32 number, then split it at the 32-bit word boundary.
    # Each subnormal's mantissa was already rounded to a 24-bit significand.
    in_range = unbiased_exp >= -1075
    unit_exp = tl.minimum(tl.maximum(unbiased_exp + 1074, -1), 51)
    unit_bits = ((unit_exp + 127).to(tl.uint32) << 23) | mantissa
    units = unit_bits.to(tl.float32, bitcast=True)
    high = tl.floor(units * 2.3283064365386963e-10)
    lower_units = units - high * 4294967296.0
    signed_offset = lower_units >= 2147483648.0
    lower_units -= tl.where(signed_offset, 2147483648.0, 0.0)

    floor = tl.floor(lower_units)
    lower_int = floor.to(tl.int32)
    fraction = lower_units - floor
    round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower_int & 1) != 0))
    low_word = (lower_int + round_up.to(tl.int32)).to(tl.uint32)
    low_word |= tl.where(signed_offset, 0x80000000, 0).to(tl.uint32)
    return tl.where(in_range, high.to(tl.int32).to(tl.uint32), 0), tl.where(
        in_range, low_word, 0
    )


@triton.jit
def _normal_double(magnitude, scale):
    # Widen an FP32 mantissa and apply the scale directly in Double storage.
    bits = magnitude.to(tl.uint32, bitcast=True)
    mantissa = bits & 0x007FFFFF
    unbiased_exp = ((bits >> 23).to(tl.int32) - 127) + scale
    return ((unbiased_exp + 1023).to(tl.uint32) << 20) | (mantissa >> 3), mantissa << 29


@triton.jit
def _scaled_double(magnitude, scale, GUARD_SUBNORMAL: tl.constexpr):
    high, low = _normal_double(magnitude, scale)
    bits = magnitude.to(tl.uint32, bitcast=True)
    mantissa = bits & 0x007FFFFF
    unbiased_exp = ((bits >> 23).to(tl.int32) - 127) + scale
    underflow = unbiased_exp < -1022
    if GUARD_SUBNORMAL:
        needs_subnormal = (
            tl.sum((underflow & (unbiased_exp >= -1075)).to(tl.int32), 0) > 0
        )
    else:
        needs_subnormal = True

    if needs_subnormal:
        sub_high, sub_low = _subnormal_double(mantissa, unbiased_exp)
    else:
        sub_high = tl.full(mantissa.shape, 0, tl.uint32)
        sub_low = sub_high
    low = tl.where(underflow, sub_low, low)
    high = tl.where(underflow, sub_high, high)
    overflow = unbiased_exp > 1023
    return tl.where(overflow, 0x7FF00000, high), tl.where(overflow, 0, low)


@triton.jit
def _apply_mantissa_residual(high, low, magnitude, residual, scale):
    bits = high.to(tl.int32, bitcast=True)
    normal = (bits >= 0x00100000) & (bits < 0x7FF00000)
    # Spacing below 1 is half the spacing above it, except at Double's
    # normal/subnormal transition where both sides have the same spacing.
    half_ulp = (magnitude < 1.0) | (
        (magnitude == 1.0) & (residual < 0.0) & (scale > -1022)
    )
    factor = tl.where(half_ulp, 9007199254740992.0, 4503599627370496.0)
    delta = tl.floor(residual * factor + 0.5).to(tl.int32)
    new_low = low + delta.to(tl.uint32, bitcast=True)
    # Compare uint32 words via signed order to avoid widening the lanes.
    lower = (low ^ 0x80000000).to(tl.int32, bitcast=True)
    new_lower = (new_low ^ 0x80000000).to(tl.int32, bitcast=True)
    carry = (new_lower < lower).to(tl.int32) - (delta < 0).to(tl.int32)
    return tl.where(normal, high + carry.to(tl.uint32, bitcast=True), high), tl.where(
        normal, new_low, low
    )


@triton.jit
def _multiply_with_residual(x, coefficient):
    # Keep 12 significand bits per part so all four products are exactly
    # representable in FP32. The Ascend FMA lowering does not retain the
    # rounding residual of an FP32 product on this target.
    keep_upper = -4096
    x_upper = (x.to(tl.int32, bitcast=True) & keep_upper).to(tl.float32, bitcast=True)
    c_upper = (coefficient.to(tl.int32, bitcast=True) & keep_upper).to(
        tl.float32, bitcast=True
    )
    x_lower = x - x_upper
    c_lower = coefficient - c_upper
    product = x * coefficient
    residual = product - x_upper * c_upper
    residual = residual - x_lower * c_upper
    residual = residual - x_upper * c_lower
    residual = x_lower * c_lower - residual
    return product, residual


@triton.jit
def _decode_int64(high, low, NEGATIVE_VIEW: tl.constexpr):
    signed_hi = high.to(tl.int32, bitcast=True)
    negative = signed_hi < 0
    zero = (high == 0) & (low == 0)

    # Decode the unsigned magnitude first. Converting the two's-complement
    # words to floats before combining them can cancel all low bits for small
    # negative integers. Each 16-bit digit converts exactly to FP32.
    low_mag = tl.where(negative, ~low + 1, low)
    high_mag = tl.where(negative, ~high + (low == 0).to(tl.uint32), high)
    leading = ((high_mag >> 16) & 65535).to(tl.int32).to(tl.float32) * 281474976710656.0
    middle_high = (high_mag & 65535).to(tl.int32).to(tl.float32) * 4294967296.0
    middle_low = ((low_mag >> 16) & 65535).to(tl.int32).to(tl.float32) * 65536.0
    tail = (low_mag & 65535).to(tl.int32).to(tl.float32)
    upper = leading + middle_high
    lower = middle_low + tail
    x = upper + lower
    residual = ((upper - x) + lower) + ((leading - upper) + middle_high)
    residual += (middle_low - lower) + tail

    # ATen first promotes the signed integer to Double. Above 2**53 every
    # value representable after rounding is even.
    odd = (signed_hi >= -2097152) & (signed_hi < 2097152) & ((low & 1) != 0)
    if NEGATIVE_VIEW:
        int64_min = (signed_hi == -2147483648) & (low == 0)
        negative = ~negative | int64_min
    return (
        tl.where(negative, -x, x),
        tl.where(negative, -residual, residual),
        zero,
        negative,
        odd,
    )


@triton.jit
def _unpack_double(high, low):
    exponent_bits = ((high >> 20) & 0x7FF).to(tl.int32)
    fraction = high & 0xFFFFF
    fraction_nonzero = (fraction | low) != 0
    # Normalize raw Double subnormals without passing through FP32 storage.
    upper = ((low >> 16) & 65535).to(tl.int32)
    lower = (low & 65535).to(tl.int32)
    top = tl.where(
        fraction != 0, fraction.to(tl.int32), tl.where(upper != 0, upper, lower)
    )
    leading = (top.to(tl.float32).to(tl.int32, bitcast=True) >> 23) - 127
    leading += tl.where(fraction != 0, 32, tl.where(upper != 0, 16, 0))
    shift = tl.maximum(tl.minimum(52 - leading, 52), 1)
    short = tl.minimum(shift, 31)
    carry = (low >> (32 - short)) & ((1 << short) - 1)
    extra_fraction = tl.where(
        shift < 32, (fraction << short) | carry, low << tl.maximum(shift - 32, 0)
    )
    extra_tail = tl.where(shift < 32, low << short, 0)
    subnormal = exponent_bits == 0
    fraction = tl.where(subnormal, extra_fraction & 0xFFFFF, fraction)
    tail = tl.where(subnormal, extra_tail, low)
    exponent = tl.where(subnormal, leading - 1074, exponent_bits - 1023)
    mantissa_bits = 0x3F800000 | (fraction << 3) | ((tail >> 29) & 7)
    remainder = (tail & 0x1FFFFFFF).to(tl.int32)
    midpoint = 1 << 28
    round_up = (remainder > midpoint) | (
        (remainder == midpoint) & ((mantissa_bits & 1) != 0)
    )
    rounded = round_up.to(tl.int32)
    normalized = (mantissa_bits + rounded.to(tl.uint32)).to(tl.float32, bitcast=True)
    # Keep a signed low part. Truncating the leading word lost the tiny
    # distance to 1 for Double values immediately below that boundary.
    residual = (remainder - (rounded << 29)).to(tl.float32) * 2.220446049250313e-16
    return (
        normalized,
        residual,
        exponent,
        high.to(tl.int32, bitcast=True) < 0,
        subnormal & ~fraction_nonzero,
        (exponent_bits == 2047) & ~fraction_nonzero,
        (exponent_bits == 2047) & fraction_nonzero,
    )


@triton.jit
def _unpack_float(x):
    signed = x.to(tl.int32, bitcast=True)
    bits = signed & 0x7FFFFFFF
    fraction = bits & 0x7FFFFF
    exp = bits >> 23
    subnormal = exp == 0
    sub_bits = fraction.to(tl.float32).to(tl.int32, bitcast=True)
    mantissa = tl.where(subnormal, sub_bits & 0x7FFFFF, fraction)
    normalized = (0x3F800000 | mantissa).to(tl.float32, bitcast=True)
    exponent = tl.where(subnormal, (sub_bits >> 23) - 276, exp - 127)
    return (
        normalized,
        exponent,
        signed < 0,
        bits == 0,
        bits == 0x7F800000,
        bits > 0x7F800000,
    )


@triton.jit
def _integer_magnitude(x, residual):
    normalized, exp, negative, zero, _, _ = _unpack_float(x)
    multiplier = ((127 - tl.maximum(exp, 0)) << 23).to(tl.float32, bitcast=True)
    return (
        normalized,
        tl.where(negative, -residual, residual) * multiplier,
        exp,
        negative,
        zero,
    )


@triton.jit
def _log2_pair(mantissa, tail, exponent, PHASE: tl.constexpr = False):
    # Range reduce to [sqrt(1/2), sqrt(2)]. The leading subtraction is exact.
    halve = mantissa > 1.4142135623730951
    factor = tl.where(halve, 0.5, 1.0)
    x = mantissa * factor - 1.0
    tail *= factor
    exponent += halve.to(tl.int32)

    # log2(1+x) = (2/ln(2)) * atanh(x/(2+x)).
    # Retain the leading division and product residuals for large exponents.
    denom = 2.0 + x
    denom_lo = (2.0 - denom) + x + tail
    r = x / denom
    product, error = _multiply_with_residual(r, denom)
    r_lo = ((x - product) + (tail - error - r * denom_lo)) / denom
    # A Double adjacent to one can be represented wholly in the low part.
    # Renormalize before multiplication so that its contribution gets the
    # same compensated product as the main part.
    adjusted = r + r_lo
    r_lo = (r - adjusted) + r_lo
    r = adjusted

    c0 = 2.885390043258667
    c0_lo = 3.8519259936168426e-8
    c1 = 0.9617967009544373
    c1_lo = -7.028461035839094e-9
    square, square_lo = _multiply_with_residual(r, r)
    cube, cube_lo = _multiply_with_residual(square, r)
    cube_lo += square_lo * r + (3.0 * square) * r_lo
    correction, correction_lo = _multiply_with_residual(cube, c1)
    correction_lo += cube * c1_lo + cube_lo * c1
    if PHASE:
        # Near a complex axis, cancellation in Im(w log(z)) makes the
        # logarithm's low digits observable even for small exponents.
        fifth, fifth_lo = _multiply_with_residual(square, cube)
        fifth_lo += square_lo * cube + square * cube_lo
        c2 = tl.full(fifth.shape, 0.5770780444145203, tl.float32)
        term, term_lo = _multiply_with_residual(fifth, c2)
        term_lo += fifth_lo * 0.5770780444145203 - fifth * 2.8058934842256633e-8
        higher = tl.fma(square, 0.16972882833987804, 0.19235933878519512)
        higher = tl.fma(square, higher, 0.2219530832136867)
        higher = tl.fma(square, higher, 0.2623081892525388)
        higher = tl.fma(square, higher, 0.3205988979753252)
        higher = tl.fma(square, higher, 0.4121985831111324)
        combined = correction + term
        correction_lo += (
            ((correction - combined) + term) + term_lo + (square * fifth) * higher
        )
        correction = combined
    else:
        higher = tl.fma(square, 0.26230818925254335, 0.3205988979753252)
        higher = tl.fma(square, higher, 0.4121985831111324)
        higher = tl.fma(square, higher, 0.5770780163555853)
        correction_lo += (square * cube) * higher

    main, main_lo = _multiply_with_residual(r, c0)
    leading = main + correction
    leading_lo = ((main - leading) + correction) + (
        main_lo + r * c0_lo + r_lo * c0 + correction_lo
    )
    e = exponent.to(tl.float32)
    value = e + leading
    residual = ((e - value) + leading) + leading_lo
    log = value + residual
    return log, (value - log) + residual


@triton.jit
def _decode_double_exponent(high, low):
    exponent_bits = ((high >> 20) & 0x7FF).to(tl.int32)
    exponent = exponent_bits - 1023
    fraction_high = high & 0xFFFFF
    fraction_low = low & 0x1FFFFFFF
    negative = high.to(tl.int32, bitcast=True) < 0
    sign = high & 0x80000000
    has_fraction = (fraction_high | low) != 0
    special = exponent_bits == 0x7FF
    zero = (exponent_bits == 0) & ~has_fraction
    # A finite base closest to 1 still has |log2(base)| > 2**-53, so
    # |x| above 2**67 always saturates. Below 2**-120 the magnitude rounds to 1.
    normal_exp = tl.minimum(tl.maximum(exponent, -120), 67)
    f32_exponent = (normal_exp + 127).to(tl.uint32) << 23
    # Mask the extracted digit explicitly: Ascend lowers some integer
    # shifts as arithmetic even when the original word had unsigned type.
    f32_fraction = (fraction_high << 3) | ((low >> 29) & 7)
    # Center the trailing digit before converting it to FP32. Otherwise
    # the 29 low bits just below a binade boundary round up to a full ULP,
    # erasing the difference between adjacent Double overflow endpoints.
    carry = fraction_low.to(tl.int32) >> 28
    head = (sign | f32_exponent | f32_fraction).to(tl.int32, bitcast=True) + carry
    x = head.to(tl.float32, bitcast=True)
    x = tl.where(exponent < -120, 0.0, x)
    low_scale = (tl.maximum(normal_exp + 75, 1).to(tl.uint32) << 23).to(
        tl.float32, bitcast=True
    )
    digit = fraction_low.to(tl.int32) - (carry << 29)
    residual = digit.to(tl.float32) * low_scale
    residual = tl.where(exponent < -74, 0.0, residual)
    residual = tl.where(negative, -residual, residual)
    high_shift = tl.maximum(tl.minimum(20 - exponent, 20), 0)
    low_shift = tl.maximum(tl.minimum(52 - exponent, 31), 0)
    high_integer = (low == 0) & ((fraction_high & ((1 << high_shift) - 1)) == 0)
    low_integer = (low & ((1 << low_shift) - 1)) == 0
    integral = zero | (exponent >= 52)
    integral |= (exponent >= 0) & (exponent <= 20) & high_integer
    integral |= (exponent > 20) & (exponent < 52) & low_integer
    # Include the hidden significand bit for exponents in [1, 2).
    high_odd = (((fraction_high | 0x100000) >> high_shift) & 1) != 0
    low_odd = ((low >> low_shift) & 1) != 0
    odd = (
        (exponent >= 0) & (exponent <= 52) & tl.where(exponent <= 20, high_odd, low_odd)
    )
    return (
        x,
        residual,
        zero,
        special & has_fraction,
        special & ~has_fraction,
        negative,
        integral,
        odd,
    )


@triton.jit
def _as_float(value):
    if value.dtype == tl.bfloat16:
        # Widen BF16 bits directly so zero, NaN and subnormals retain their encoding.
        return (value.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(
            tl.float32, bitcast=True
        )
    return value.to(tl.float32)


@triton.jit
def _narrow_integer(value, NEGATIVE_VIEW: tl.constexpr):
    x = value.to(tl.float32)
    tail = tl.full(x.shape, 0.0, tl.float32)
    if value.dtype.primitive_bitwidth == 32:
        upper = (value >> 16).to(tl.float32) * 65536.0
        lower = (value & 65535).to(tl.float32)
        tail = (upper - x) + lower
    if NEGATIVE_VIEW:
        if value.dtype == tl.uint8:
            return tl.where(x == 0.0, 0.0, 256.0 - x), tail
        wrapped = value == -(1 << (value.dtype.primitive_bitwidth - 1))
        x = tl.where(wrapped, x, -x)
        tail = tl.where(wrapped, tail, -tail)
    return x, tail


@triton.jit
def _load_words(pointer, offset, valid):
    low = tl.load(pointer + 2 * offset, valid, 0).to(tl.uint32, bitcast=True)
    high = tl.load(pointer + 2 * offset + 1, valid, 0).to(tl.uint32, bitcast=True)
    return high, low


@triton.jit
def _load_base(pointer, offset, valid, WIDE: tl.constexpr, NEGATIVE_VIEW: tl.constexpr):
    if WIDE == "double":
        high, low = _load_words(pointer, offset, valid)
        if NEGATIVE_VIEW:
            high ^= 0x80000000
        return _unpack_double(high, low)

    no_special = tl.full(offset.shape, False, tl.int1)
    if WIDE == "int64":
        high, low = _load_words(pointer, offset, valid)
        x, tail, _, _, _ = _decode_int64(high, low, NEGATIVE_VIEW)
        m, tail, exponent, negative, zero = _integer_magnitude(x, tail)
        return m, tail, exponent, negative, zero, no_special, no_special

    value = tl.load(pointer + offset, valid, 0)
    if value.dtype.is_int() or value.dtype == tl.int1:
        x, tail = _narrow_integer(value, NEGATIVE_VIEW)
        m, tail, exponent, negative, zero = _integer_magnitude(x, tail)
        return m, tail, exponent, negative, zero, no_special, no_special

    x = _as_float(value)
    if NEGATIVE_VIEW:
        x = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    m, exponent, negative, zero, inf, nan = _unpack_float(x)
    return m, tl.full(x.shape, 0.0, tl.float32), exponent, negative, zero, inf, nan


@triton.jit
def _load_exponent(
    pointer, offset, valid, WIDE: tl.constexpr, NEGATIVE_VIEW: tl.constexpr
):
    if WIDE == "double":
        high, low = _load_words(pointer, offset, valid)
        if NEGATIVE_VIEW:
            high ^= 0x80000000
        return _decode_double_exponent(high, low)

    no_special = tl.full(offset.shape, False, tl.int1)
    integral = tl.full(offset.shape, True, tl.int1)
    if WIDE == "int64":
        high, low = _load_words(pointer, offset, valid)
        x, tail, zero, negative, odd = _decode_int64(high, low, NEGATIVE_VIEW)
        return x, tail, zero, no_special, no_special, negative, integral, odd

    value = tl.load(pointer + offset, valid, 0)
    if value.dtype.is_int() or value.dtype == tl.int1:
        x, tail = _narrow_integer(value, NEGATIVE_VIEW)
        return (
            x,
            tail,
            value == 0,
            no_special,
            no_special,
            x < 0.0,
            integral,
            (value & 1) != 0,
        )

    x = _as_float(value)
    word = x.to(tl.int32, bitcast=True)
    if NEGATIVE_VIEW:
        word ^= -2147483648
        x = word.to(tl.float32, bitcast=True)
    magnitude = word & 0x7FFFFFFF
    small = magnitude < 0x4B800000
    truncated = tl.where(small, x, 0.0).to(tl.int32)
    integral = (~small | (x == truncated.to(tl.float32))) & (
        (magnitude == 0) | (magnitude >= 0x3F800000)
    )
    return (
        x,
        tl.full(x.shape, 0.0, tl.float32),
        magnitude == 0,
        magnitude > 0x7F800000,
        magnitude == 0x7F800000,
        word < 0,
        integral,
        (truncated & 1) != 0,
    )


@triton.jit
def _log2_narrow(mantissa, exponent):
    # On [-1/3, 1/3], interpolate (log2(1+x) - x/ln(2))/x**2 at
    # the 11 roots of T_11(3*x). Keep the leading product compensated.
    halve = mantissa > 1.3333333333333333
    x = mantissa * tl.where(halve, 0.5, 1.0) - 1.0
    e = (exponent + halve.to(tl.int32)).to(tl.float32)
    polynomial = tl.full(x.shape, -0.15793451345624307, tl.float32)
    polynomial = tl.fma(x, polynomial, 0.17169342740703414)
    polynomial = tl.fma(x, polynomial, -0.13984136300544445)
    polynomial = tl.fma(x, polynomial, 0.1555414679686021)
    polynomial = tl.fma(x, polynomial, -0.18055766864689662)
    polynomial = tl.fma(x, polynomial, 0.20633647155304147)
    polynomial = tl.fma(x, polynomial, -0.2404447371683176)
    polynomial = tl.fma(x, polynomial, 0.28853424305212255)
    polynomial = tl.fma(x, polynomial, -0.36067378498935565)
    polynomial = tl.fma(x, polynomial, 0.48089837356463166)
    polynomial = tl.fma(x, polynomial, -0.7213475204444817)
    correction = (x * x) * polynomial
    leading_coefficient = tl.full(x.shape, 1.4426950216293335, tl.float32)
    main, residual = _multiply_with_residual(x, leading_coefficient)
    reduced = main + correction
    reduced_lo = (main - reduced) + correction + residual + x * 1.925962991257371e-8
    log = e + reduced
    return log, ((e - log) + reduced) + reduced_lo


@triton.jit
def _power_words(
    mantissa,
    tail,
    base_exponent,
    exponent,
    exponent_tail,
    NORMAL: tl.constexpr,
    GUARD: tl.constexpr,
    PAIR_LOG: tl.constexpr = False,
):
    if NORMAL and not PAIR_LOG:
        log_hi, log_lo = _log2_narrow(mantissa, base_exponent)
    else:
        log_hi, log_lo = _log2_pair(mantissa, tail, base_exponent)
    y, product_error = _multiply_with_residual(log_hi, exponent)
    y_lo = product_error + log_hi * exponent_tail + log_lo * exponent
    if NORMAL:
        scale = tl.floor(y + 0.5).to(tl.int32)
        r = (y - scale.to(tl.float32)) + y_lo
        magnitude, residual = _exp2_reduced(r)
        # The reduced magnitude is in [2**-0.5, 2**0.5] up to rounding.
        # Its correction is at most half an FP32 ulp. Only a negative
        # correction on a word boundary can borrow from the high word.
        bits = magnitude.to(tl.int32, bitcast=True)
        # The sign of r identifies the spacing even when 2**r rounds to one.
        factor = tl.where(r < 0.0, 9007199254740992.0, 4503599627370496.0)
        delta = tl.floor(residual * factor + 0.5).to(tl.int32)
        # The low word starts with the last three FP32 mantissa bits.
        # Subtracting before shifting handles that borrow in one operation.
        upper = (bits + (delta >> 31)) >> 3
        high = ((scale + 896).to(tl.uint32) << 20) + upper.to(tl.uint32)
        low = (bits.to(tl.uint32) << 29) + delta.to(tl.uint32, bitcast=True)
        return high, low

    in_range = tl.abs(y) < 1200.0
    yr = tl.where(in_range, y, 0.0)
    residue = tl.where(in_range, y_lo, 0.0)
    scale = tl.floor(yr + 0.5).to(tl.int32)
    r = yr - scale.to(tl.float32) + residue
    magnitude, residual = _exp2_reduced(r)
    high, low = _scaled_double(magnitude, scale, GUARD)
    high, low = _apply_mantissa_residual(high, low, magnitude, residual, scale)
    below_overflow = (scale == 1024) & (r < 0) & (high == 0x7FF00000)
    above_underflow = (scale == -1075) & (r > 0) & (low == 0)
    high = tl.where(below_overflow, 0x7FEFFFFF, high)
    low = tl.where(below_overflow, 0xFFFFFFFF, tl.where(above_underflow, 1, low))
    return tl.where(in_range, high, tl.where(y > 0, 0x7FF00000, 0)), tl.where(
        in_range, low, 0
    )


@triton.jit
def _layout_value(word):
    return (word - 3) >> 1


@triton.jit
def _general_tile(
    base,
    exponent,
    out,
    start,
    count,
    a_offset,
    b_offset,
    BASE_WIDE: tl.constexpr,
    EXPONENT_WIDE: tl.constexpr,
    BASE_NEG: tl.constexpr,
    EXPONENT_NEG: tl.constexpr,
    GUARD: tl.constexpr,
    NARROW: tl.constexpr,
    ROOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    valid = start + tl.arange(0, BLOCK) < count
    m, mt, e, a_neg, a_zero, a_inf, a_nan = _load_base(
        base, a_offset, valid, BASE_WIDE, BASE_NEG
    )
    x, xt, x_zero, x_nan, x_inf, x_neg, x_int, x_odd = _load_exponent(
        exponent, b_offset, valid, EXPONENT_WIDE, EXPONENT_NEG
    )
    if NARROW and GUARD:
        # Every nonzero finite base is at least 2**-149 and below 2**128.
        # |x| <= 4 keeps finite outputs in the normal Double range.
        # A tile with any failing lane follows the full-range algorithm.
        bounded = tl.max(tl.where(x_nan | x_inf, 5.0, tl.abs(x)), 0) <= 4.0
        if bounded:
            hi, lo = _power_words(m, mt, e, x, xt, True, GUARD)
        else:
            hi, lo = _power_words(m, mt, e, x, xt, False, GUARD)
    else:
        hi, lo = _power_words(m, mt, e, x, xt, False, GUARD)

    one = (e == 0) & (m == 1.0) & (mt == 0.0) & ~a_zero & ~a_inf & ~a_nan
    gt_one = ((e > 0) | ((e == 0) & ~one) | a_inf) & ~a_zero
    base_special = a_zero | a_inf
    special = base_special | x_inf
    hi = tl.where(base_special, tl.where(a_inf ^ x_neg, 0x7FF00000, 0), hi)
    hi = tl.where(x_inf, tl.where(gt_one ^ x_neg, 0x7FF00000, 0), hi)
    lo = tl.where(special, 0, lo)
    hi |= tl.where(a_neg & x_int & x_odd & ~x_inf, 0x80000000, 0).to(tl.uint32)

    nan = a_nan | x_nan | (a_neg & ~base_special & ~x_int & ~x_inf)
    if ROOT:
        # ATen Tensor_Scalar uses sqrt or rsqrt for these exponents.
        # Preserve -0, including the sign of its reciprocal.
        nan |= a_neg & ~a_zero
        hi |= tl.where(a_zero & a_neg, 0x80000000, 0).to(tl.uint32)
    unit = x_zero | (one & (~a_neg | x_inf))
    hi = tl.where(unit, 0x3FF00000, tl.where(nan, 0x7FF80000, hi))
    lo = tl.where(unit | nan, 0, lo)
    words = tl.interleave(lo.to(tl.int32), hi.to(tl.int32))
    pos = 2 * start + tl.arange(0, 2 * BLOCK)
    tl.store(out + pos, words, pos < 2 * count)


@triton.jit(do_not_specialize=["n", "shape", "base_strides", "exponent_strides"])
def _float_power_tensor_tensor_kernel(
    base,
    exponent,
    out,
    n,
    shape,
    base_strides,
    exponent_strides,
    BASE_WIDE: tl.constexpr,
    EXPONENT_WIDE: tl.constexpr,
    BASE_NEG: tl.constexpr,
    EXPONENT_NEG: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    GUARD: tl.constexpr,
    NARROW: tl.constexpr,
    ROOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    count = n.to(tl.int64) if WIDE_INDEX else n
    end = tl.cdiv(count, BLOCK)
    step = tl.num_programs(0)
    for tile in range(pid, end, step):
        start = (tile.to(tl.int64) if WIDE_INDEX else tile) * BLOCK
        if NARROW:
            idx = start + tl.arange(0, BLOCK)
            a = _as_float(tl.load(base + idx, idx < count, 1.0))
            x = _as_float(tl.load(exponent + idx, idx < count, 0.0))
            aw = a.to(tl.int32, bitcast=True)
            if BASE_NEG:
                aw ^= -2147483648
            if EXPONENT_NEG:
                x = (x.to(tl.int32, bitcast=True) ^ -2147483648).to(
                    tl.float32, bitcast=True
                )
            # A positive normal base and |x| <= 4 guarantee a normal Double
            # result. Check raw bits so NaNs never pass the range test.
            bad = (aw < 0x00800000) | (aw >= 0x7F800000)
            bad |= (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x40800000
            # Reduce only exact 0/1 flags in half precision.
            if tl.max(bad.to(tl.float16), 0) == 0.0:
                m = ((aw & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
                e = (aw >> 23) - 127
                zero = tl.full(x.shape, 0.0, tl.float32)
                # Preserve the original logarithm at each tile size. Even
                # with the paired logarithm the range proof permits normal
                # packing without subnormal or overflow handling.
                hi, lo = _power_words(m, zero, e, x, zero, True, GUARD, not GUARD)
                # Concatenate in UB, then gather the little-endian pairs.
                # The gather accepts FP32, so bitcast each word without rounding.
                data = tl.full((2 * BLOCK,), 0, tl.int32)
                data = tle.dsa.insert_slice(data, lo.to(tl.int32), [0], [BLOCK], [1])
                data = tle.dsa.insert_slice(
                    data, hi.to(tl.int32), [BLOCK], [BLOCK], [1]
                )
                lane = tl.arange(0, 2 * BLOCK)
                pos = 2 * start + lane
                words = tl.gather(
                    data.to(tl.float32, bitcast=True),
                    (lane >> 1) + (lane & 1) * BLOCK,
                    0,
                )
                tl.store(out + pos, words.to(tl.int32, bitcast=True), pos < 2 * count)
            else:
                # Bound UB use on the full-range path.
                SUB: tl.constexpr = BLOCK if BLOCK <= 512 else 512
                for part in range(tl.cdiv(tl.minimum(count - start, BLOCK), SUB)):
                    sub_start = start + part * SUB
                    index = sub_start + tl.arange(0, SUB)
                    _general_tile(
                        base,
                        exponent,
                        out,
                        sub_start,
                        count,
                        index,
                        index,
                        BASE_WIDE,
                        EXPONENT_WIDE,
                        BASE_NEG,
                        EXPONENT_NEG,
                        GUARD,
                        NARROW,
                        ROOT,
                        SUB,
                    )
        else:
            # Decode layout tuples in the entry kernel. Some Triton frontends
            # capture tuple members from the caller across JIT function regions.
            index = start + tl.arange(0, BLOCK)
            a_offset = index
            b_offset = index
            if len(shape):
                remaining = index
                a_offset = tl.full(index.shape, 0, index.dtype)
                b_offset = tl.full(index.shape, 0, index.dtype)
                for dim in tl.static_range(len(shape) - 1, -1, -1):
                    if dim == 0:
                        coordinate = remaining
                    else:
                        size = _layout_value(shape[dim])
                        coordinate = remaining % size
                        remaining //= size
                    a_offset += coordinate * _layout_value(base_strides[dim])
                    b_offset += coordinate * _layout_value(exponent_strides[dim])
            _general_tile(
                base,
                exponent,
                out,
                start,
                count,
                a_offset,
                b_offset,
                BASE_WIDE,
                EXPONENT_WIDE,
                BASE_NEG,
                EXPONENT_NEG,
                GUARD,
                NARROW,
                ROOT,
                BLOCK,
            )


def _layout(base, exponent, shape):
    if (
        base.shape == exponent.shape
        and base.is_contiguous()
        and exponent.is_contiguous()
    ):
        return (), (), ()
    base_strides = broadcasted_stride(base.shape, base.stride(), shape)
    exponent_strides = broadcasted_stride(exponent.shape, exponent.stride(), shape)
    dimensions = []
    for size, base_stride, exp_stride in zip(shape, base_strides, exponent_strides):
        if size == 1:
            continue
        if dimensions:
            previous, previous_base, previous_exp = dimensions[-1]
            if (
                previous_base == base_stride * size
                and previous_exp == exp_stride * size
            ):
                dimensions[-1] = (previous * size, base_stride, exp_stride)
                continue
        dimensions.append((size, base_stride, exp_stride))
    if not dimensions:
        return (), (), ()
    # Triton 3.5 specializes tuple members independently of do_not_specialize.
    # Encode each nonnegative size/stride as an odd integer >= 3, so neither
    # the value-one nor the multiple-of-16 specializer creates extra variants.
    # No metadata tensor or device copy is needed.
    return tuple(tuple(2 * value + 3 for value in axis) for axis in zip(*dimensions))


def _source_view(source):
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(source.shape, source.stride())
    )
    wide = ""
    if source.dtype in (torch.float64, torch.int64):
        wide = "double" if source.dtype == torch.float64 else "int64"
        if source.is_neg():
            source = source._neg_view()
        source = source.as_strided((span,), (1,)).view(torch.int32)
        span *= 2
    return source, wide, span


def float_power_tensor_tensor(A, exponent):
    """Evaluate broadcast powers with software Double or ComplexDouble arithmetic on Ascend."""
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_TENSOR")
    return _dispatch(A, exponent)


def _scalar_on_device(value, device):
    # Carry the Python scalar as integer words. A device-side Float conversion
    # would lose low bits before the Double power and its derivative are taken.
    if isinstance(value, complex):
        data = struct.pack("<dd", value.real, value.imag)
        dtype = torch.complex128
    else:
        data = struct.pack("<d", value)
        dtype = torch.float64
    words = struct.unpack("<" + "i" * (len(data) // 4), data)
    return torch.tensor(words, device=device, dtype=torch.int32).view(dtype).reshape(())


def _dispatch(A, exponent, forward=None):
    if forward is None:
        forward = _forward
    if torch.is_grad_enabled() and (A.requires_grad or exponent.requires_grad):
        from ._float_power_backward import _FloatPower

        return _FloatPower.apply(A, exponent, forward)
    return forward(A, exponent)


def _forward(A, exponent, root=False, out=None):
    if A.device != exponent.device:
        raise RuntimeError("Expected both float_power tensors to be on the same device")
    if A.is_complex() or exponent.is_complex():
        from ._float_power_tensor_tensor_complex import _complex_power

        return _complex_power(A, exponent)

    shape = torch.broadcast_shapes(A.shape, exponent.shape)
    if out is None:
        out = torch.empty(shape, device=A.device, dtype=torch.float64)
    n = out.numel()
    if n == 0:
        return out

    dims, base_strides, exponent_strides = _layout(A, exponent, shape)
    a_source, a_wide, a_span = _source_view(A)
    b_source, b_wide, b_span = _source_view(exponent)
    # Strided gathers and wide decoding need extra UB. For dense floating
    # pairs, use the larger tile and split exceptional work into subtiles.
    narrow_types = (torch.float16, torch.bfloat16, torch.float32)
    narrow = not dims and A.dtype in narrow_types and exponent.dtype in narrow_types
    capacity = 64 if a_wide or b_wide or dims else (2048 if narrow else 512)
    block = min(capacity, max(32, triton.next_power_of_2(triton.cdiv(n, CORE_NUM))))
    tiles = triton.cdiv(n, block)
    grid = min(CORE_NUM, tiles)
    wide_index = max(2 * n + 2 * block, a_span, b_span) >= 2**31
    # Only guard subnormal conversion on larger full-range tiles.
    guard = block >= 128
    with torch_device_fn.device(A.device):
        _float_power_tensor_tensor_kernel[(grid,)](
            a_source,
            b_source,
            out.reshape(-1).view(torch.int32),
            n,
            dims,
            base_strides,
            exponent_strides,
            a_wide,
            b_wide,
            A.is_neg(),
            exponent.is_neg(),
            wide_index,
            guard,
            narrow,
            root,
            block,
            enable_fp_fusion=False,
        )
    return out
