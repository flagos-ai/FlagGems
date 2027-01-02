# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend derivatives for float_power, keeping Double exponents in integer lanes."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils.shape_utils import broadcasted_stride

from ._float_power_tensor_tensor_complex import (
    _align_parts,
    _complex_source,
    _component_words,
    _polar,
    _read_complex,
    _restore_part,
    _store_complex,
)
from .float_power_tensor_tensor import (
    _layout_value,
    _load_base,
    _load_exponent,
    _log2_pair,
    _power_words,
    _unpack_double,
)


@triton.jit
def _signed(m, e, neg, zero, inf, nan):
    value = tl.where(zero, 0.0, tl.where(inf, float("inf"), m))
    value = tl.where(nan, float("nan"), value)
    return tl.where(neg, -value, value), tl.where(zero | inf | nan, 0, e)


@triton.jit
def _store_real(dst, start, n, value, scale, WIDE: tl.constexpr, BLOCK: tl.constexpr):
    if WIDE:
        high, low = _component_words(
            value, tl.full(value.shape, 0.0, tl.float32), scale
        )
        # The compensated add in _component_words has an inf - inf
        # residual for infinite inputs. Pack these lanes directly.
        infinity = tl.abs(value) == float("inf")
        high = tl.where(infinity, tl.where(value < 0, 0xFFF00000, 0x7FF00000), high)
        low = tl.where(infinity, 0, low)
        words = tl.interleave(low.to(tl.int32), high.to(tl.int32))
        pos = 2 * start + tl.arange(0, 2 * BLOCK)
        tl.store(dst + pos, words, pos < 2 * n)
    else:
        pos = start + tl.arange(0, BLOCK)
        tl.store(dst + pos, _restore_part(value, scale), pos < n)


@triton.jit
def _parts(
    p,
    offset,
    valid,
    WIDE: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    COMPLEX: tl.constexpr,
):
    r, rl, re, rn, rz, ri, rq, j, jl, je, jn, jz, ji, jq = _read_complex(
        p, offset, valid, WIDE, NEG, CONJ, COMPLEX
    )
    x, xl, y, yl, e = _align_parts(r, rl, re, rz, j, jl, je, jz)
    ar = tl.where(rn, -x, x)
    aj = tl.where(jn, -y, y)
    return ar, aj, e, x, xl, y, yl, rn, jn, rz & jz


@triton.jit
def _write_grad(
    p, start, n, r, j, e, WIDE: tl.constexpr, COMPLEX: tl.constexpr, BLOCK: tl.constexpr
):
    if COMPLEX:
        if WIDE:
            zero = tl.full(r.shape, 0.0, tl.float32)
            rh, rl = _component_words(r, zero, e)
            jh, jl = _component_words(j, zero, e)
            _store_complex(p, start, n, rh, rl, jh, jl, BLOCK)
        else:
            pos = 2 * start + tl.arange(0, 2 * BLOCK)
            tl.store(
                p + pos,
                tl.interleave(_restore_part(r, e), _restore_part(j, e)),
                pos < 2 * n,
            )
    else:
        _store_real(p, start, n, r, e, WIDE, BLOCK)


@triton.jit
def _complex_vjp(
    a,
    b,
    z,
    g,
    da,
    db,
    start,
    count,
    i,
    mask,
    ia,
    ib,
    ig,
    AW: tl.constexpr,
    BW: tl.constexpr,
    AN: tl.constexpr,
    BN: tl.constexpr,
    GN: tl.constexpr,
    AC: tl.constexpr,
    BC: tl.constexpr,
    AJ: tl.constexpr,
    BJ: tl.constexpr,
    GJ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ar, aj, ae, x, xl, y, yl, rn, jn, az = _parts(a, ia, mask, AW, AN, AJ, AC)
    zr, zj, ze, _, _, _, _, _, _, _ = _parts(z, i, mask, "double", False, False, True)
    gr, gj, ge, _, _, _, _, _, _, _ = _parts(g, ig, mask, "double", GN, GJ, True)
    # Both Wirtinger products contain g * conj(z), z = a**b.
    ur = gr * zr + gj * zj
    uj = gj * zr - gr * zj
    if da is not None:
        br, bj, be, _, _, _, _, _, _, bz = _parts(b, ib, mask, BW, BN, BJ, BC)
        norm = ar * ar + aj * aj
        qr = (ar * br + aj * bj) / norm
        qj = (aj * br - ar * bj) / norm
        dr = tl.where(bz, 0.0, ur * qr - uj * qj)
        dj = tl.where(bz, 0.0, uj * qr + ur * qj)
        _write_grad(
            da, start, count, dr, dj, ge + ze + be - ae, AW == "double", AC, BLOCK
        )
    if db is not None:
        lm, ll, t, tlower = _polar(x, xl, y, yl, ae, rn, jn)
        lr = (lm + ll) * 0.6931471805599453
        dr = tl.where(az, 0.0, ur * lr + uj * (t + tlower))
        dj = tl.where(az, 0.0, uj * lr - ur * (t + tlower))
        _write_grad(db, start, count, dr, dj, ge + ze, BW == "double", BC, BLOCK)


@triton.jit(do_not_specialize=["n", "shape", "sa", "sb", "sg"])
def _vjp(
    a,
    b,
    z,
    g,
    da,
    db,
    n,
    shape,
    sa,
    sb,
    sg,
    AW: tl.constexpr,
    BW: tl.constexpr,
    AN: tl.constexpr,
    BN: tl.constexpr,
    GN: tl.constexpr,
    AC: tl.constexpr,
    BC: tl.constexpr,
    AJ: tl.constexpr,
    BJ: tl.constexpr,
    GJ: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = n.to(tl.int64) if LARGE else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if LARGE else tile) * BLOCK
        i = start + tl.arange(0, BLOCK)
        mask = i < count
        remaining = i
        ia = tl.full(i.shape, 0, i.dtype)
        ib = tl.full(i.shape, 0, i.dtype)
        ig = tl.full(i.shape, 0, i.dtype)
        for dim in tl.static_range(len(shape) - 1, -1, -1):
            if dim == 0:
                coord = remaining
            else:
                size = _layout_value(shape[dim])
                coord = remaining % size
                remaining //= size
            ia += coord * _layout_value(sa[dim])
            ib += coord * _layout_value(sb[dim])
            ig += coord * _layout_value(sg[dim])
        if AC or BC:
            _complex_vjp(
                a,
                b,
                z,
                g,
                da,
                db,
                start,
                count,
                i,
                mask,
                ia,
                ib,
                ig,
                AW,
                BW,
                AN,
                BN,
                GN,
                AC,
                BC,
                AJ,
                BJ,
                GJ,
                BLOCK,
            )
        else:
            am, at, ae, an, az, ai, aq = _load_base(a, ia, mask, AW, AN)
            zm, _, ze, zn, zz, zi, zq = _load_base(z, i, mask, "double", False)
            gm, _, ge, gn, gz, gi, gq = _load_base(g, ig, mask, "double", GN)
            u, ue = _signed(zm, ze, zn, zz, zi, zq)
            v, ve = _signed(gm, ge, gn, gz, gi, gq)
            if da is not None:
                bm, _, be, bn, bz, bi, bq = _load_base(b, ib, mask, BW, BN)
                y, ye = _signed(bm, be, bn, bz, bi, bq)
                # Evaluate b * a**(b-1) directly for Double. Dividing the
                # rounded forward result by a loses finite derivatives if
                # a**b has already overflowed or underflowed.
                exp, tail, _, _, _, _, integer, odd = _load_exponent(
                    b, ib, mask, BW, BN
                )
                shifted = exp - 1.0
                rest = (
                    tl.where(
                        tl.abs(exp) >= 1.0, (exp - shifted) - 1.0, exp - (shifted + 1.0)
                    )
                    + tail
                )
                if AW == "double":
                    high, low = _power_words(am, at, ae, shifted, rest, False, False)
                    m, _, e, _, zero, inf, nan = _unpack_double(high, low)
                    factor, fe = _signed(m, e, an & integer & ~odd, zero, inf, nan)
                    dx = tl.where(an & ~integer, float("nan"), factor * y)
                    de = fe + ye
                else:
                    x, xe = _signed(am, ae, an, az, ai, aq)
                    dx = u * y / x
                    de = ue + ye - xe
                one = (shifted == 0.0) & (rest == 0.0)
                greater = (shifted > 0.0) | ((shifted == 0.0) & (rest > 0.0))
                negative = bn ^ (an & integer & ~odd)
                edge = tl.where(greater ^ ai, 0.0, float("inf"))
                edge = tl.where(negative, -edge, edge)
                dx = tl.where(az | ai, edge, dx)
                dx = tl.where(aq | bq, float("nan"), dx)
                dx = tl.where(one, 1.0, tl.where(bz, 0.0, dx))
                de = tl.where(az | ai | bz | one, 0, de)
                _store_real(da, start, count, v * dx, ve + de, AW == "double", BLOCK)
            if db is not None:
                lh, ll = _log2_pair(am, at, ae)
                loga = (lh + ll) * 0.6931471805599453
                loga = tl.where(ai, float("inf"), loga)
                loga = tl.where(an | aq, float("nan"), loga)
                dy = tl.where(
                    az & ~zq & ~zi, 0.0, u * tl.where(az, -float("inf"), loga)
                )
                _store_real(db, start, count, v * dy, ve + ue, BW == "double", BLOCK)


def _grad_buffer(x, z, needed):
    if not needed:
        return None
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if x.is_complex():
        dtype = torch.complex128 if x.dtype == torch.complex128 else torch.complex64
    return torch.empty(z.shape, device=z.device, dtype=dtype)


class _FloatPower(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, fn):
        z = fn(a, b)
        ctx.save_for_backward(a, b, z)
        return z

    @staticmethod
    def backward(ctx, g):
        a, b, z = ctx.saved_tensors
        da, db = (
            _grad_buffer(x, z, need) for x, need in zip((a, b), ctx.needs_input_grad)
        )
        n = z.numel()
        if n:
            shape = tuple(2 * s + 3 for s in z.shape)
            strides = [
                tuple(
                    2 * s + 3 for s in broadcasted_stride(t.shape, t.stride(), z.shape)
                )
                for t in (a, b, g)
            ]
            ap, aw, al = _complex_source(a)
            bp, bw, bl = _complex_source(b)
            gp, _, gl = _complex_source(g)
            block = 64
            large = max(al, bl, gl, 4 * (n + block)) >= 2**31
            with torch_device_fn.device(z.device):
                _vjp[(min(CORE_NUM, triton.cdiv(n, block)),)](
                    ap,
                    bp,
                    z.reshape(-1).view(torch.int32),
                    gp,
                    None if da is None else _complex_source(da)[0],
                    None if db is None else _complex_source(db)[0],
                    n,
                    shape,
                    *strides,
                    aw,
                    bw,
                    a.is_neg(),
                    b.is_neg(),
                    g.is_neg(),
                    a.is_complex(),
                    b.is_complex(),
                    a.is_conj(),
                    b.is_conj(),
                    g.is_conj(),
                    large,
                    block,
                    enable_fp_fusion=False,
                )
        # The autograd engine reduces broadcast dimensions and casts to the
        # original leaf types after the elementwise derivatives are formed.
        return da, db, None
