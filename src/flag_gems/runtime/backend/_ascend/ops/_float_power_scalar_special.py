# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Principal roots and integer powers with the Tensor_Scalar contract."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM

from ._float_power_tensor_tensor_complex import (
    _add_pair,
    _align_parts,
    _complex_source,
    _component_words,
    _div_pair,
    _mul_pair,
    _read_complex,
    _store_complex,
)
from .float_power_tensor_tensor import _layout, _layout_value, _multiply_with_residual


@triton.jit
def _sqrt_pair(a, al):
    s = tl.sqrt(a)
    p, residual = _multiply_with_residual(s, s)
    correction = ((a - p) - residual + al) / (2.0 * s)
    return s, correction


@triton.jit
def _complex_arithmetic(
    a, al, b, bl, exponent, negative_real, negative_imag, MODE: tl.constexpr
):
    x = tl.where(negative_real, -a, a)
    xl = tl.where(negative_real, -al, al)
    y = tl.where(negative_imag, -b, b)
    yl = tl.where(negative_imag, -bl, bl)
    if MODE == "root" or MODE == "inv_root":
        aa, aal = _mul_pair(a, al, a, al)
        bb, bbl = _mul_pair(b, bl, b, bl)
        norm, norm_lo = _add_pair(aa, aal, bb, bbl)
        hyp, hypl = _sqrt_pair(norm, norm_lo)
        main, mainl = _add_pair(hyp, hypl, a, al)
        factor = tl.where((exponent & 1) != 0, 1.0, 0.5)
        large, large_lo = _sqrt_pair(main * factor, mainl * factor)
        small, small_lo = _div_pair(b * factor, bl * factor, large, large_lo)
        x = tl.where(negative_real, small, large)
        xl = tl.where(negative_real, small_lo, large_lo)
        y = tl.where(negative_real, large, small)
        yl = tl.where(negative_real, large_lo, small_lo)
        y = tl.where(negative_imag, -y, y)
        yl = tl.where(negative_imag, -yl, yl)
        exponent = exponent >> 1
    elif MODE == "square" or MODE == "cube" or MODE == "inv_square":
        xx, xxl = _mul_pair(x, xl, x, xl)
        yy, yyl = _mul_pair(y, yl, y, yl)
        xr, xrl = _add_pair(xx, xxl, -yy, -yyl)
        yi, yil = _mul_pair(x, xl, y, yl)
        yi *= 2.0
        yil *= 2.0
        if MODE == "cube":
            h, hl = _mul_pair(xr, xrl, x, xl)
            j, jl = _mul_pair(yi, yil, y, yl)
            m, ml = _mul_pair(xr, xrl, y, yl)
            n, nl = _mul_pair(yi, yil, x, xl)
            xr, xrl = _add_pair(h, hl, -j, -jl)
            yi, yil = _add_pair(m, ml, n, nl)
            exponent *= 3
        else:
            exponent *= 2
        x, xl, y, yl = xr, xrl, yi, yil
    if MODE == "inv_root" or MODE == "inv_square" or MODE == "inverse":
        xx, xxl = _mul_pair(x, xl, x, xl)
        yy, yyl = _mul_pair(y, yl, y, yl)
        norm, norm_lo = _add_pair(xx, xxl, yy, yyl)
        x, xl = _div_pair(x, xl, norm, norm_lo)
        y, yl = _div_pair(-y, -yl, norm, norm_lo)
        exponent = -exponent
    return x, xl, y, yl, exponent


@triton.jit(do_not_specialize=["n", "shape", "strides"])
def _complex_special_kernel(
    source,
    out,
    n,
    shape,
    strides,
    WIDE: tl.constexpr,
    COMPLEX: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    MODE: tl.constexpr,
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
        empty = tl.full(index.shape, 0, tl.uint32)
        a, al, b, bl, scale = _align_parts(a, al, ae, az, b, bl, be, bz)
        x, xl, y, yl, exponent = _complex_arithmetic(a, al, b, bl, scale, an, bn, MODE)
        re, relo = _component_words(x, xl, exponent)
        im, imlo = _component_words(y, yl, exponent)
        bad = aq | bq
        both_zero = az & bz
        infinite = ai | bi
        re = tl.where(bad, 0x7FF80000, re)
        im = tl.where(bad, 0x7FF80000, im)
        relo, imlo = tl.where(bad, 0, relo), tl.where(bad, 0, imlo)
        # Preserve exactly zero components on the axes. The FP32
        # residual renormalization can otherwise change a zero sign.
        sign_mask = 0x80000000
        real_sign = tl.where(an, sign_mask, 0).to(tl.uint32)
        imag_sign = tl.where(bn, sign_mask, 0).to(tl.uint32)
        axis_real = bz & ~az & ~bad & ~infinite
        axis_imag = az & ~bz & ~bad & ~infinite
        no_re = tl.full(index.shape, False, tl.int1)
        no_im = no_re
        zero_re = empty
        zero_im = empty
        if MODE == "square":
            no_im = axis_real | axis_imag
            zero_im = real_sign ^ imag_sign
        elif MODE == "cube":
            no_re = axis_imag
            no_im = axis_real
            zero_re = real_sign ^ sign_mask
            zero_im = imag_sign
        elif MODE == "inverse":
            no_re = axis_imag
            no_im = axis_real
            zero_re = imag_sign
            zero_im = real_sign
        elif MODE == "inv_square":
            no_im = axis_real | axis_imag
            zero_im = tl.where(axis_imag, sign_mask, 0).to(tl.uint32)
        elif MODE == "root":
            no_re = axis_real & an
            no_im = axis_real & ~an
            zero_im = imag_sign
        elif MODE == "inv_root":
            no_re = axis_real & an
            no_im = axis_real & ~an
            zero_re = imag_sign
        re = tl.where(no_re, zero_re, re)
        im = tl.where(no_im, zero_im, im)
        relo = tl.where(no_re, 0, relo)
        imlo = tl.where(no_im, 0, imlo)
        inf_word = tl.full(index.shape, 0x7FF00000, tl.uint32)
        nan_word = tl.full(index.shape, 0x7FF80000, tl.uint32)
        imag_sign = tl.where(bn, 0x80000000, 0).to(tl.uint32)
        product_sign = tl.where(an ^ bn, 0x80000000, 0).to(tl.uint32)
        if MODE == "square":
            rez, imz = empty, product_sign
            rei = tl.where(ai & bi, nan_word, tl.where(ai, inf_word, 0xFFF00000))
            imi = tl.where(az | bz, nan_word, inf_word | product_sign)
        elif MODE == "root":
            rez, imz = empty, imag_sign
            rei = tl.where(bi | ~an, inf_word, 0)
            imi = tl.where(bi | an, inf_word, 0) | imag_sign
        elif MODE == "inv_root":
            rez, imz = inf_word, nan_word
            neg_inf_real = ai & an
            rei = tl.where(bi, nan_word, tl.where(neg_inf_real, imag_sign, 0))
            imi = tl.where(
                bi, nan_word, tl.where(neg_inf_real, imag_sign ^ 0x80000000, 0)
            )
        elif MODE == "inverse":
            rez, imz = inf_word, nan_word
            real_sign = tl.where(an, 0x80000000, 0).to(tl.uint32)
            rei = tl.where(ai & bi, nan_word, tl.where(ai, real_sign, imag_sign))
            imi = tl.where(
                ai & bi,
                nan_word,
                tl.where(ai, real_sign, imag_sign ^ 0x80000000),
            )
        elif MODE == "inv_square":
            rez, imz = inf_word, nan_word
            rei, imi = nan_word, nan_word
        else:
            real_sign = tl.where(an, 0x80000000, 0).to(tl.uint32)
            rez, imz = empty, imag_sign
            # CPU cubing uses two complex multiplies, so indeterminate
            # components stay NaN when the other component overflows.
            rei = tl.where(
                bi & ~ai & ~az, inf_word | (real_sign ^ 0x80000000), nan_word
            )
            imi = tl.where(ai & ~bi & ~bz, inf_word | imag_sign, nan_word)
        re = tl.where(both_zero & ~bad, rez, tl.where(infinite & ~bad, rei, re))
        im = tl.where(both_zero & ~bad, imz, tl.where(infinite & ~bad, imi, im))
        if MODE == "root":
            root_inf_nan = infinite & bad
            re = tl.where(
                root_inf_nan,
                tl.where(bi | ~an, 0x7FF00000, 0x7FF80000),
                re,
            )
            im = tl.where(
                root_inf_nan,
                tl.where(bi | an, inf_word | imag_sign, 0x7FF80000),
                im,
            )
        relo = tl.where(both_zero | infinite, 0, relo)
        imlo = tl.where(both_zero | infinite, 0, imlo)
        _store_complex(out, start, count, re, relo, im, imlo, BLOCK)


def _complex_special(base, exponent, mode):
    out = torch.empty(base.shape, device=base.device, dtype=torch.complex128)
    n = out.numel()
    if not n:
        return out
    dims, strides, _ = _layout(base, base, base.shape)
    source, width, span = _complex_source(base)
    block = 64
    grid = min(CORE_NUM, triton.cdiv(n, block))
    with torch_device_fn.device(base.device):
        _complex_special_kernel[(grid,)](
            source,
            out.reshape(-1).view(torch.int32),
            n,
            dims,
            strides,
            width,
            base.is_complex(),
            base.is_neg(),
            base.is_conj(),
            mode,
            max(4 * (n + block), span) >= 2**31,
            block,
            enable_fp_fusion=False,
        )
    return out
