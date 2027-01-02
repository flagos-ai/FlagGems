# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Principal complex powers via exp(w log(z)), with compensated polar coordinates."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM

from .float_power_tensor_tensor import (
    _apply_mantissa_residual,
    _exp2_reduced,
    _layout,
    _layout_value,
    _load_base,
    _log2_pair,
    _multiply_with_residual,
    _scaled_double,
    _source_view,
    _unpack_float,
)


@triton.jit
def _add_pair(a, al, b, bl):
    s = a + b
    bv = s - a
    remainder = ((a - (s - bv)) + (b - bv)) + (al + bl)
    hi = s + remainder
    return hi, (s - hi) + remainder


@triton.jit
def _mul_pair(a, al, b, bl):
    af = tl.cast(a, tl.float32)
    bf = tl.cast(b, tl.float32)
    hi, lo = _multiply_with_residual(af, bf)
    return hi, lo + af * bl + al * bf


@triton.jit
def _div_pair(a, al, b, bl):
    q = a / b
    p, trailing = _multiply_with_residual(q, b)
    residual = (((a - p) - trailing) + al - q * bl) / b
    hi = q + residual
    return hi, (q - hi) + residual


@triton.jit
def _scale32(x, delta):
    inside = delta >= -120
    first = tl.minimum(tl.maximum(delta, -120), 126)
    rest = tl.maximum(delta - first, 0)
    binary = ((127 + first) << 23).to(tl.float32, bitcast=True)
    more = ((127 + rest) << 23).to(tl.float32, bitcast=True)
    return tl.where(inside, x * binary * more, 0.0)


@triton.jit
def _atan_pair(r, rl):
    # Reduce through atan(c) + atan((r-c)/(1+c*r)), c in {0, 1/4, ..., 1}.
    # This keeps the Taylor argument in [-1/8, 1/8].
    k = tl.minimum(tl.floor(4.0 * r + 0.5).to(tl.int32), 4)
    c = k.to(tl.float32) * 0.25
    atan_hi = tl.where(k == 1, 0.244978666305542, 0.0)
    atan_hi = tl.where(k == 2, 0.46364760398864746, atan_hi)
    atan_hi = tl.where(k == 3, 0.6435011029243469, atan_hi)
    atan_hi = tl.where(k == 4, 0.7853981852531433, atan_hi)
    atan_lo = tl.where(k == 1, -3.178677849380306e-9, 0.0)
    atan_lo = tl.where(k == 2, 5.01215863235549e-9, atan_lo)
    atan_lo = tl.where(k == 3, 5.868771703720021e-9, atan_lo)
    atan_lo = tl.where(k == 4, -2.1855695031547384e-8, atan_lo)
    t0, t0l = _add_pair(r, rl, -c, 0.0)
    cr, crl = _mul_pair(c, 0.0, r, rl)
    d, dl = _add_pair(1.0, 0.0, cr, crl)
    t, tlow = _div_pair(t0, t0l, d, dl)
    square, square_lo = _mul_pair(t, tlow, t, tlow)
    cube, cube_lo = _mul_pair(t, tlow, square, square_lo)
    cubic, cubic_lo = _mul_pair(
        cube, cube_lo, -0.3333333432674408, 9.934107481068821e-9
    )
    poly = tl.fma(square, 1.0 / 13.0, -1.0 / 11.0)
    poly = tl.fma(square, poly, 1.0 / 9.0)
    poly = tl.fma(square, poly, -1.0 / 7.0)
    poly = tl.fma(square, poly, 1.0 / 5.0)
    cubic_lo += (square * cube) * poly
    correction, correction_lo = _add_pair(t, tlow, cubic, cubic_lo)
    return _add_pair(atan_hi, atan_lo, correction, correction_lo)


@triton.jit
def _polar(a, al, b, bl, exponent, negative_real, negative_imag):
    aa, aal = _mul_pair(a, al, a, al)
    bb, bbl = _mul_pair(b, bl, b, bl)
    norm, norm_lo = _add_pair(aa, aal, bb, bbl)
    ms, e, _, _, _, _ = _unpack_float(norm)
    norm_tail = _scale32(norm_lo, -e)
    lr, lrl = _log2_pair(ms, norm_tail, e, True)
    lm, lml = _add_pair(exponent.to(tl.float32), 0.0, lr * 0.5, lrl * 0.5)
    swapped = (b > a) | ((b == a) & (bl > al))
    lower = tl.where(swapped, a, b)
    upper = tl.where(swapped, b, a)
    low_tail = tl.where(swapped, al, bl)
    up_tail = tl.where(swapped, bl, al)
    ratio, ratio_lo = _div_pair(lower, low_tail, upper, up_tail)
    phase, phase_lo = _atan_pair(ratio, ratio_lo)
    other, other_lo = _add_pair(
        1.5707963705062866, -4.371139006309477e-8, -phase, -phase_lo
    )
    phase = tl.where(swapped, other, phase)
    phase_lo = tl.where(swapped, other_lo, phase_lo)
    other, other_lo = _add_pair(
        3.1415927410125732, -8.742278012618954e-8, -phase, -phase_lo
    )
    phase = tl.where(negative_real, other, phase)
    phase_lo = tl.where(negative_real, other_lo, phase_lo)
    return (
        lm,
        lml,
        tl.where(negative_imag, -phase, phase),
        tl.where(negative_imag, -phase_lo, phase_lo),
    )


@triton.jit
def _trig_pair(phase, phase_lo, BIG_PHASE: tl.constexpr):
    if BIG_PHASE:
        reduced = tl.abs(phase) <= 8388608.0
        phase_small = tl.where(reduced, phase, 0.0)
        phase_small_lo = tl.where(reduced, phase_lo, 0.0)
    else:
        phase_small, phase_small_lo = phase, phase_lo
    quarter = tl.floor(phase_small * 0.6366197723675814 + 0.5).to(tl.int32)
    q, ql = _mul_pair(
        quarter.to(tl.float32), 0.0, 1.5707963705062866, -4.371139006309477e-8
    )
    r, rl = _add_pair(phase_small, phase_small_lo, -q, -ql)
    # At exact quadrant multiples the compensated constants cancel. Restore
    # the leading difference between binary64 pi/2 and mathematical pi/2.
    axis_error = quarter.to(tl.float32) * -6.123233995736766e-17
    rl = tl.where((r == 0.0) & (rl == 0.0), axis_error, rl)
    w = r * r
    sine_factor = tl.fma(w, 1.0 / 362880.0, -1.0 / 5040.0)
    sine_factor = tl.fma(w, sine_factor, 1.0 / 120.0)
    sine_factor = tl.fma(w, sine_factor, -1.0 / 6.0)
    sine, sine_lo = _add_pair(r, 0.0, r * w * sine_factor, 0.0)
    cosine_factor = tl.fma(w, 1.0 / 40320.0, -1.0 / 720.0)
    cosine_factor = tl.fma(w, cosine_factor, 1.0 / 24.0)
    cosine_factor = tl.fma(w, cosine_factor, -0.5)
    cosine, cosine_lo = _add_pair(1.0, 0.0, w * cosine_factor, 0.0)
    sine_lo += cosine * rl
    cosine_lo -= sine * rl
    swap = (quarter & 1) != 0
    sin_negative = (quarter & 2) != 0
    cos_negative = ((quarter + 1) & 2) != 0
    cos0 = tl.where(swap, sine, cosine)
    cos0l = tl.where(swap, sine_lo, cosine_lo)
    sin0 = tl.where(swap, cosine, sine)
    sin0l = tl.where(swap, cosine_lo, sine_lo)
    cosine = tl.where(cos_negative, -cos0, cos0)
    cosine_lo = tl.where(cos_negative, -cos0l, cos0l)
    sine = tl.where(sin_negative, -sin0, sin0)
    sine_lo = tl.where(sin_negative, -sin0l, sin0l)
    if BIG_PHASE:
        # Split phase evaluation preserves low bits outside the quarter index range.
        cos_hi, sin_hi = tl.cos(phase), tl.sin(phase)
        cos_tail, sin_tail = tl.cos(phase_lo), tl.sin(phase_lo)
        large_cos = cos_hi * cos_tail - sin_hi * sin_tail
        large_sin = sin_hi * cos_tail + cos_hi * sin_tail
        return (
            tl.where(reduced, cosine, large_cos),
            tl.where(reduced, cosine_lo, 0.0),
            tl.where(reduced, sine, large_sin),
            tl.where(reduced, sine_lo, 0.0),
        )
    return cosine, cosine_lo, sine, sine_lo


@triton.jit
def _component_words(value, low, exponent):
    hi, tail = _add_pair(value, low, 0.0, 0.0)
    bits = hi.to(tl.uint32, bitcast=True)
    value_bits = value.to(tl.uint32, bitcast=True)
    preserve_zero = ((value_bits & 0x7FFFFFFF) == 0) & (low == 0.0)
    sign = tl.where(preserve_zero, value_bits, bits) & 0x80000000
    magnitude, leading_exponent, _, zero, inf, nan = _unpack_float(hi)
    leading_exponent = tl.where(zero, 0, leading_exponent)
    corrected_tail = _scale32(tl.where(sign != 0, -tail, tail), -leading_exponent)
    scale = exponent + leading_exponent
    high, low_word = _scaled_double(magnitude, scale, False)
    high, low_word = _apply_mantissa_residual(
        high, low_word, magnitude, corrected_tail, scale
    )
    high = (
        tl.where(zero, 0, tl.where(nan, 0x7FF80000, tl.where(inf, 0x7FF00000, high)))
        | sign
    )
    return high, tl.where(zero | nan | inf, 0, low_word)


@triton.jit
def _align_parts(a, al, ae, az, b, bl, be, bz):
    scale = tl.where(az, be, tl.where(bz, ae, tl.maximum(ae, be)))
    a, al = _scale32(a, ae - scale), _scale32(al, ae - scale)
    b, bl = _scale32(b, be - scale), _scale32(bl, be - scale)
    return (
        tl.where(az, 0.0, a),
        tl.where(az, 0.0, al),
        tl.where(bz, 0.0, b),
        tl.where(bz, 0.0, bl),
        scale,
    )


@triton.jit
def _store_complex(out, start, count, re, relo, im, imlo, BLOCK: tl.constexpr):
    words = tl.interleave(
        tl.interleave(relo.to(tl.int32), imlo.to(tl.int32)),
        tl.interleave(re.to(tl.int32), im.to(tl.int32)),
    )
    positions = 4 * start + tl.arange(0, 4 * BLOCK)
    tl.store(out + positions, words, positions < 4 * count)


@triton.jit
def _read_complex(
    source,
    offset,
    valid,
    WIDE: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    if COMPLEX:
        ar, al, ae, an, az, ai, aq = _load_base(source, 2 * offset, valid, WIDE, NEG)
        br, bl, be, bn, bz, bi, bq = _load_base(
            source, 2 * offset + 1, valid, WIDE, NEG ^ CONJ
        )
    else:
        ar, al, ae, an, az, ai, aq = _load_base(source, offset, valid, WIDE, NEG)
        br = tl.full(offset.shape, 0.0, tl.float32)
        bl = br
        be = tl.full(offset.shape, -1200, tl.int32)
        bn = tl.full(offset.shape, False, tl.int1)
        bz, bi, bq = ~bn, bn, bn
    return ar, al, ae, an, az, ai, aq, br, bl, be, bn, bz, bi, bq


@triton.jit
def _restore_part(x, scale):
    m, e, negative, zero, inf, nan = _unpack_float(x)
    exponent = scale + e
    f32_exponent = tl.minimum(tl.maximum(exponent + 127, 1), 254)
    restored = m * (f32_exponent << 23).to(tl.float32, bitcast=True)
    restored = tl.where((exponent < -126) | zero, 0.0, restored)
    restored = tl.where(((exponent > 127) & ~zero) | inf, float("inf"), restored)
    restored = tl.where(nan, float("nan"), restored)
    return tl.where(negative, -restored, restored)


@triton.jit
def _phase_for_special(negative_real, negative_imag, real_inf, imag_inf):
    pi = 3.141592653589793
    primary = tl.where(negative_real, pi, 0.0)
    both = tl.where(negative_real, 0.75 * pi, 0.25 * pi)
    angle = tl.where(imag_inf, tl.where(real_inf, both, 0.5 * pi), primary)
    return tl.where(negative_imag, -angle, angle)


@triton.jit
def _absolute_log_words(
    lm,
    lml,
    theta,
    theta_lo,
    a_zero,
    a_inf,
    a_nan,
    ar_inf,
    ai_inf,
    ar_neg,
    ai_neg,
    pr,
    pi,
    pr_inf,
    pi_inf,
    pr_nan,
    pi_nan,
    pr_neg,
    pi_neg,
):
    # Classify the nonfinite input before interpreting the complex product.
    phase = tl.where(
        a_zero | a_inf,
        _phase_for_special(ar_neg, ai_neg, ar_inf, ai_inf),
        theta + theta_lo,
    )
    phase = tl.where(a_nan, float("nan"), phase)
    magnitude = (lm + lml) * 0.6931471805599453
    magnitude = tl.where(a_zero, -float("inf"), magnitude)
    magnitude = tl.where(a_inf, float("inf"), magnitude)
    magnitude = tl.where(a_nan & ~a_inf, float("nan"), magnitude)
    pr = tl.where(pr_inf, tl.where(pr_neg, -float("inf"), float("inf")), pr)
    pi = tl.where(pi_inf, tl.where(pi_neg, -float("inf"), float("inf")), pi)
    pr = tl.where(pr_nan, float("nan"), pr)
    pi = tl.where(pi_nan, float("nan"), pi)
    real = pr * magnitude - pi * phase
    imag = pr * phase + pi * magnitude
    # The C complex multiply recovers a signed infinity from both-NaN
    # products when the infinite operand has a NaN in the other component.
    recover = a_inf & a_nan
    real = tl.where(recover & (pr != 0) & ~pr_nan, pr * magnitude, real)
    imag = tl.where(recover & (pi != 0) & ~pi_nan, pi * magnitude, imag)
    return real, imag


@triton.jit
def _complex_power_words(
    lm,
    lml,
    theta,
    theta_lo,
    flags,
    c,
    cl,
    ce,
    cn,
    cz,
    ci,
    cq,
    d,
    dl,
    de,
    dn,
    dz,
    di,
    dq,
):
    zero = (flags & 1) != 0
    ai, bi = (flags & 2) != 0, (flags & 4) != 0
    has_nan = (flags & 8) != 0
    an, bn = (flags & 16) != 0, (flags & 32) != 0
    cx, cxl, dx, dxl, w_scale = _align_parts(c, cl, ce, cz, d, dl, de, dz)
    cx = tl.where(cn, -cx, cx)
    cxl = tl.where(cn, -cxl, cxl)
    dx = tl.where(dn, -dx, dx)
    dxl = tl.where(dn, -dxl, dxl)
    w_scale = tl.where(cz & dz, 0, w_scale)

    theta2, theta2lo = _mul_pair(
        theta, theta_lo, 1.4426950216293335, 1.925962991257371e-8
    )
    ln, lnlo = _mul_pair(lm, lml, 0.6931471824645996, -1.904654323148236e-9)
    first, first_lo = _mul_pair(cx, cxl, lm, lml)
    second, second_lo = _mul_pair(dx, dxl, theta2, theta2lo)
    real, real_lo = _add_pair(first, first_lo, -second, -second_lo)
    first, first_lo = _mul_pair(cx, cxl, theta, theta_lo)
    second, second_lo = _mul_pair(dx, dxl, ln, lnlo)
    phase, phase_lo = _add_pair(first, first_lo, second, second_lo)
    real, real_lo = _restore_part(real, w_scale), _restore_part(real_lo, w_scale)
    phase, phase_lo = _restore_part(phase, w_scale), _restore_part(phase_lo, w_scale)

    special = zero | ai | bi | has_nan | ci | di | cq | dq
    special_real, special_phase = _absolute_log_words(
        lm,
        lml,
        theta,
        theta_lo,
        zero,
        ai | bi,
        has_nan,
        ai,
        bi,
        an,
        bn,
        _restore_part(cx, w_scale),
        _restore_part(dx, w_scale),
        ci,
        di,
        cq,
        dq,
        cn,
        dn,
    )
    real = tl.where(special, special_real, real)
    phase = tl.where(special, special_phase, phase)
    real_lo = tl.where(special, 0.0, real_lo)
    phase_lo = tl.where(special, 0.0, phase_lo)

    phase_finite = tl.abs(phase) < float("inf")
    imag_zero = (phase == 0) & (phase_lo == 0)
    cosine, cosine_lo, sine, sine_lo = _trig_pair(
        tl.where(phase_finite, phase, 0.0), tl.where(phase_finite, phase_lo, 0.0), True
    )
    sine = tl.where(imag_zero, phase, sine)
    bounded = tl.minimum(tl.maximum(real, -4096.0), 4096.0)
    scale = tl.floor(bounded + 0.5).to(tl.int32)
    m, ml = _exp2_reduced(
        bounded - scale.to(tl.float32) + tl.where(bounded == real, real_lo, 0.0)
    )
    cr, crl = _mul_pair(m, ml, cosine, cosine_lo)
    si, sil = _mul_pair(m, ml, sine, sine_lo)
    re, relo = _component_words(cr, crl, scale)
    im, imlo = _component_words(si, sil, scale)

    nonfinite_real = tl.abs(real) == float("inf")
    real_down = real == -float("inf")
    real_up = real == float("inf")
    nan_word = 0x7FF80000
    phase_sign = phase.to(tl.uint32, bitcast=True) & 0x80000000
    real_word = tl.where(real_down, 0, tl.where(real_up, 0x7FF00000, nan_word))
    imag_word = tl.where(real_down, phase_sign, nan_word)
    imag_word = tl.where((real != real) & imag_zero, phase_sign, imag_word)
    use_class = (~phase_finite) | ((real != real) & ~nonfinite_real)
    return (
        tl.where(use_class, real_word, re),
        tl.where(use_class, 0, relo),
        tl.where(use_class, imag_word, im),
        tl.where(use_class, 0, imlo),
    )


@triton.jit(do_not_specialize=["n", "shape", "strides"])
def _complex_log_kernel(
    source,
    tmp,
    n,
    shape,
    strides,
    WIDE: tl.constexpr,
    COMPLEX: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = n.to(tl.int64) if LARGE else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if LARGE else tile) * BLOCK
        index = start + tl.arange(0, BLOCK)
        valid = index < count
        pos = index
        if len(shape):
            remaining = index
            pos = tl.full(index.shape, 0, index.dtype)
            for dim in tl.static_range(len(shape) - 1, -1, -1):
                if dim == 0:
                    coordinate = remaining
                else:
                    size = _layout_value(shape[dim])
                    coordinate = remaining % size
                    remaining //= size
                pos += coordinate * _layout_value(strides[dim])
        a, al, ae, an, az, ai, aq, b, bl, be, bn, bz, bi, bq = _read_complex(
            source, pos, valid, WIDE, NEG, CONJ, COMPLEX
        )
        ax, axl, bx, bxl, common = _align_parts(a, al, ae, az, b, bl, be, bz)
        lm, lml, theta, theta_lo = _polar(ax, axl, bx, bxl, common, an, bn)
        flags = (
            (az & bz).to(tl.int32)
            | (ai.to(tl.int32) << 1)
            | (bi.to(tl.int32) << 2)
            | ((aq | bq).to(tl.int32) << 3)
            | (an.to(tl.int32) << 4)
            | (bn.to(tl.int32) << 5)
        )
        tl.store(tmp + index, lm, valid)
        tl.store(tmp + count + index, lml, valid)
        tl.store(tmp + 2 * count + index, theta, valid)
        tl.store(tmp + 3 * count + index, theta_lo, valid)
        tl.store(tmp + 4 * count + index, flags.to(tl.float32), valid)


@triton.jit(do_not_specialize=["n", "shape", "strides"])
def _complex_exp_kernel(
    source,
    tmp,
    out,
    n,
    shape,
    strides,
    WIDE: tl.constexpr,
    COMPLEX: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = n.to(tl.int64) if LARGE else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if LARGE else tile) * BLOCK
        index = start + tl.arange(0, BLOCK)
        valid = index < count
        pos = index
        if len(shape):
            remaining = index
            pos = tl.full(index.shape, 0, index.dtype)
            for dim in tl.static_range(len(shape) - 1, -1, -1):
                if dim == 0:
                    coordinate = remaining
                else:
                    size = _layout_value(shape[dim])
                    coordinate = remaining % size
                    remaining //= size
                pos += coordinate * _layout_value(strides[dim])
        c, cl, ce, cn, cz, ci, cq, d, dl, de, dn, dz, di, dq = _read_complex(
            source, pos, valid, WIDE, NEG, CONJ, COMPLEX
        )
        lm = tl.load(tmp + index, valid, 0.0)
        lml = tl.load(tmp + count + index, valid, 0.0)
        theta = tl.load(tmp + 2 * count + index, valid, 0.0)
        theta_lo = tl.load(tmp + 3 * count + index, valid, 0.0)
        flags = tl.load(tmp + 4 * count + index, valid, 0.0).to(tl.int32)
        re, relo, im, imlo = _complex_power_words(
            lm,
            lml,
            theta,
            theta_lo,
            flags,
            c,
            cl,
            ce,
            cn,
            cz,
            ci,
            cq,
            d,
            dl,
            de,
            dn,
            dz,
            di,
            dq,
        )
        _store_complex(out, start, count, re, relo, im, imlo, BLOCK)


def _complex_source(tensor):
    if not tensor.is_complex():
        return _source_view(tensor)
    span = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    source = tensor
    if source.is_neg():
        source = source._neg_view()
    if source.is_conj():
        source = source.conj()
    if source.dtype == torch.complex128:
        return source.as_strided((span,), (1,)).view(torch.int32), "double", span * 4
    dtype = torch.float32 if source.dtype == torch.complex64 else torch.float16
    return source.as_strided((span,), (1,)).view(dtype), "", span * 2


def _complex_power(base, exponent):
    shape = torch.broadcast_shapes(base.shape, exponent.shape)
    out = torch.empty(shape, device=base.device, dtype=torch.complex128)
    n = out.numel()
    if not n:
        return out
    dims, a_strides, w_strides = _layout(base, exponent, shape)
    a, a_wide, a_span = _complex_source(base)
    w, w_wide, w_span = _complex_source(exponent)
    block = 64
    grid = min(CORE_NUM, triton.cdiv(n, block))
    with torch_device_fn.device(base.device):
        tmp = torch.empty((5, n), device=base.device, dtype=torch.float32)
        large = max(5 * (n + block), a_span, w_span) >= 2**31
        _complex_log_kernel[(grid,)](
            a,
            tmp,
            n,
            dims,
            a_strides,
            a_wide,
            base.is_complex(),
            base.is_neg(),
            base.is_conj(),
            large,
            block,
            enable_fp_fusion=False,
        )
        _complex_exp_kernel[(grid,)](
            w,
            tmp,
            out.reshape(-1).view(torch.int32),
            n,
            dims,
            w_strides,
            w_wide,
            exponent.is_complex(),
            exponent.is_neg(),
            exponent.is_conj(),
            large,
            block,
            enable_fp_fusion=False,
        )
    return out
