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

"""Kunlunxin (XPU) optimized implementation of
``fake_quantize_per_channel_affine_cachemask`` / ``..._out``.

Shared geometry: a flat 1-D kernel over ``numel`` whose channel is derived from
the genuine per-lane offset vector (``(offs // INNER) % C`` with ``INNER`` /
``C`` compile-time constants), so ``scale`` / ``zero_point`` are real per-lane
gathers; a flat geometry keeps one wide contiguous tile per CTA (measured much
faster than a per-row grid on this backend).

Non-out, ``n > _TINY_N``: a single flat pass (``_fq_direct_kernel``) writes the
dequantised output and the byte mask together, so there is no mask temporary
and no second launch.  The in-range flag is obtained from the isnan intrinsic
on ``(q - qc) * inf``: q is integer-valued and clamped finite by ``_rne``, so
the product is NaN exactly when the clamp did not change q (in range) and
+/-inf otherwise.  This keeps the byte stores efficient (a value conversion
through ``.to(uint8)`` would serialise them).  Non-finite inputs follow the
ATen reference: the folded clamp maps +inf/-inf/NaN to the quant_min side, so
their dequant value is ``(quant_min - zero_point) * scale`` and the mask is 0.
Non-out is ~20-35% faster than the previous two-pass pipeline on large shapes.

Tiny non-out inputs (``n <= _TINY_N``) take the single-launch flat kernel that
writes the byte mask directly with saturating arithmetic.  The ``.out`` entry
keeps its previous design: ``_fq_flat_kernel`` writes a ``float16`` 0/1 mask
(exact for {0.0, 1.0}) and ``_fq_f16_to_bool_kernel`` value-converts it to the
byte buffer (bool viewed as ``uint8``).  No ATen/vendor compute, copy or
conversion operator is used on the data path.  Launch grids are constant tuples
(never a ``lambda``).

Non-out entry: quotient is ``x * (1.0f / scale)`` with half-to-even rounding
via the fp32 magic constant, i.e. the ATen reference formula.  Plain fp32 ``/``
is correctly rounded on this backend (checked against ``tl.div_rn`` and a
double-precision oracle), so the reciprocal multiply reproduces the reference
value and is cheaper than a per-lane divide; a per-lane ``tl.div_rn`` is
orders of magnitude slower on this backend and is not needed here.

Out entry: the ATen reference for the ``.out`` variant rounds
``x * (1 / scale)`` (measured tie cases agree with a correctly rounded
reciprocal multiply), so the reciprocal must be produced by ``tl.div_rn``.
A per-lane ``tl.div_rn`` is catastrophic at scale (measured ~786 us at 1M
elements), so for large inputs ``1 / scale`` is precomputed once for the C
channel values by a one-CTA kernel and the compute kernel multiplies by it;
small inputs (``n <= _OUT_FUSED_N``) keep the single-launch fused kernel with
the per-lane ``tl.div_rn`` (launch overhead dominates there).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim

logger = logging.getLogger(__name__)

_isnan = tl_extra_shim.isnan

# n <= _TINY_N: single-launch path that writes the byte mask directly with
# saturating arithmetic.  Larger non-out inputs use the single-pass direct
# kernel; only the .out entry still pays the fp16-temporary + conversion launch.
_TINY_N = 512
_MAX_BLOCK = 8192
# Widest tile of the single-pass kernel.
_DIRECT_MAX_BLOCK = 16384
# Out variant: below this size the single-launch fused kernel (per-lane
# tl.div_rn + direct byte store) beats the 3-launch
# (reciprocal / compute / convert) pipeline.
_OUT_FUSED_N = 8192


def _conv_block_for(n):
    # Tile width of the fp16 -> byte conversion kernel.  Measured (fp16,
    # n=4096: 2048 -> 8.2 us vs 8192 -> 9.1 us; n=32768: 4096 -> 9.6 us vs
    # 8192 -> 9.9 us): a smaller tile splits the byte-store work over more
    # CTAs, which helps the launch-bound sizes; large inputs keep the wide
    # tile.
    if n < 8192:
        return 2048
    if n < 65536:
        return 4096
    return _MAX_BLOCK


@triton.jit
def _rne(x):
    # round-to-nearest, ties-to-even (matches std::nearbyint in fp32).  The
    # clamp defeats FMA contraction of ``x * inv + magic`` (which would skip the
    # rounding of the product); quantised quotients stay far below 2**22.
    big = 2147483648.0
    x = tl.minimum(tl.maximum(x, -big), big)
    return (x + 12582912.0) - 12582912.0


@triton.jit
def _rne_inf(x):
    # _rne with the non-finite clamp folded in.  For +inf, ``x + (x - x)`` is
    # inf + NaN = NaN and maximum selects the non-NaN operand, so +inf (like
    # -inf and NaN) lands on -big, i.e. the quant_min side.  That reproduces the
    # ATen reference dequant value (quant_min - zero_point) * scale for
    # non-finite inputs.  For finite x the added term is exactly +/-0 and
    # maximum only clamps values already below -big, so finite inputs are
    # bitwise unchanged.
    big = 2147483648.0
    x = tl.maximum(x + (x - x), -big)
    x = tl.minimum(x, big)
    return (x + 12582912.0) - 12582912.0


@triton.jit
def _mask_f32(nudge, quant_min, quant_max):
    # 1.0 iff quant_min <= nudge <= quant_max, else 0.0, computed with pure
    # fp32 saturating arithmetic (no i1 comparisons, no select). nudge is
    # integer-valued (RNE + integer zero_point), so (nudge - quant_min + 1)
    # is an integer and the clamp is exact 0.0/1.0.  NaN saturates to 0.0
    # because tl.minimum/tl.maximum do not propagate NaN (matches the ATen
    # reference, where a NaN quotient is out of range).
    m1 = (nudge - (quant_min - 1)) * 1e30
    m1 = tl.minimum(tl.maximum(m1, 0.0), 1.0)
    m2 = ((quant_max + 1) - nudge) * 1e30
    m2 = tl.minimum(tl.maximum(m2, 0.0), 1.0)
    return m1 * m2


def _direct_block_for(n):
    # Tile width of the single-pass kernel.  Measured: 4096 is the smallest
    # masked tile that compiles for every dtype; 32768 -> 8192, >=65536 -> 16384.
    if n >= 65536:
        return _DIRECT_MAX_BLOCK
    if n >= 8192:
        return 8192
    return 4096


def _direct_warps(block):
    return 2 if block >= _DIRECT_MAX_BLOCK else 4


@triton.jit
def _fq_direct_kernel(
    input_ptr,
    scale_ptr,
    zero_point_ptr,
    output_ptr,
    mask_ptr,
    n_elements,
    qmin,
    qmax,
    INNER: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    # Single flat pass: the dequantised output and the boolean (uint8-view)
    # cachemask are written by the same kernel.  ``(q - qc) * inf`` is NaN
    # exactly when the clamp did not change q (in range) and +/-inf otherwise;
    # q is integer-valued and _rne_inf maps non-finite inputs to the quant_min
    # side, so a NaN input can never reach the probe and the mask stays 0 there,
    # as the ATen reference does.
    # Writing the flag through isnan keeps the byte stores efficient, while a
    # direct ``.to(uint8)`` conversion serialises them.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ch = (offs // INNER) % C
    if MASKED:
        ok = offs < n_elements
        x = tl.load(input_ptr + offs, mask=ok, other=0.0)
        s = tl.load(scale_ptr + ch, mask=ok, other=1.0).to(tl.float32)
        z = tl.load(zero_point_ptr + ch, mask=ok, other=0.0).to(tl.float32)
    else:
        x = tl.load(input_ptr + offs)
        s = tl.load(scale_ptr + ch).to(tl.float32)
        z = tl.load(zero_point_ptr + ch).to(tl.float32)
    q = _rne_inf(x.to(tl.float32) * (1.0 / s)) + z
    qc = tl.minimum(tl.maximum(q, qmin), qmax)
    inf = float("inf")
    nm = _isnan((q - qc) * inf).to(tl.int8)
    od: tl.constexpr = output_ptr.dtype.element_ty
    ov = ((qc - z) * s).to(od)
    if MASKED:
        tl.store(output_ptr + offs, ov, mask=ok)
        tl.store(mask_ptr + offs, nm, mask=ok)
    else:
        tl.store(output_ptr + offs, ov)
        tl.store(mask_ptr + offs, nm)


@triton.jit
def _fq_flat_kernel(
    input_ptr,
    scale_ptr,
    zero_point_ptr,
    inv_ptr,
    output_ptr,
    mask_ptr,
    n_elements,
    qmin,
    qmax,
    INNER: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    DIRECT: tl.constexpr,
    INV: tl.constexpr,
    FIN_INF: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ch = (offs // INNER) % C
    if MASKED:
        ok = offs < n_elements
        x = tl.load(input_ptr + offs, mask=ok, other=0.0)
        s = tl.load(scale_ptr + ch, mask=ok, other=1.0).to(tl.float32)
        z = tl.load(zero_point_ptr + ch, mask=ok, other=0.0).to(tl.float32)
        if INV:
            iv = tl.load(inv_ptr + ch, mask=ok, other=1.0).to(tl.float32)
    else:
        x = tl.load(input_ptr + offs)
        s = tl.load(scale_ptr + ch).to(tl.float32)
        z = tl.load(zero_point_ptr + ch).to(tl.float32)
        if INV:
            iv = tl.load(inv_ptr + ch).to(tl.float32)

    if INV:
        # Out-variant semantics: correctly rounded reciprocal multiply.
        qf = x.to(tl.float32) * iv
    else:
        # ATen reference formula: x * (1.0f / scale).  Plain fp32 ``/`` is
        # correctly rounded here, so ``1.0 / s`` equals ``tl.div_rn(1.0, s)``
        # while the multiply is cheaper than a per-lane divide; a per-lane
        # ``tl.div_rn`` is orders of magnitude slower on this backend.
        qf = x.to(tl.float32) * (1.0 / s)
    if FIN_INF:
        q = _rne_inf(qf) + z
    else:
        q = _rne(qf) + z
    cm = _mask_f32(q, qmin, qmax)
    qc = tl.minimum(tl.maximum(q, qmin), qmax)
    od: tl.constexpr = output_ptr.dtype.element_ty
    ov = ((qc - z) * s).to(od)

    if MASKED:
        tl.store(output_ptr + offs, ov, mask=ok)
        if DIRECT:
            tl.store(mask_ptr + offs, cm.to(tl.uint8), mask=ok)
        else:
            tl.store(mask_ptr + offs, cm.to(tl.float16), mask=ok)
    else:
        tl.store(output_ptr + offs, ov)
        if DIRECT:
            tl.store(mask_ptr + offs, cm.to(tl.uint8))
        else:
            tl.store(mask_ptr + offs, cm.to(tl.float16))


@triton.jit
def _fq_recip_kernel(scale_ptr, inv_ptr, n_channels, BLOCK: tl.constexpr):
    # 1 / scale for the C channel values, correctly rounded (tl.div_rn) so the
    # out-variant tie behaviour is unchanged; one CTA, cost is negligible.
    off = tl.arange(0, BLOCK)
    ok = off < n_channels
    s = tl.load(scale_ptr + off, mask=ok, other=1.0)
    tl.store(inv_ptr + off, tl.div_rn(1.0, s), mask=ok)


@triton.jit
def _fq_f16_to_bool_kernel(
    src_ptr, dst_u8_ptr, n_elements, BLOCK: tl.constexpr, FULL: tl.constexpr
):
    # Elementwise fp16 0/1 -> byte conversion; exact for {0.0, 1.0}.  Standalone
    # so the byte store is not fused into the compute kernel (where it would hit
    # the per-lane byte-store slow path together with the other stores).  Used
    # only by the .out entry, which keeps its round-3 behaviour.
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        v = tl.load(src_ptr + off)
        tl.store(dst_u8_ptr + off, v.to(tl.uint8))
    else:
        ok = off < n_elements
        v = tl.load(src_ptr + off, mask=ok, other=0.0)
        tl.store(dst_u8_ptr + off, v.to(tl.uint8), mask=ok)


def _block_for(n):
    # Tile width is the dominant knob on this backend.  Measured optima (fp16,
    # flat + fp16 mask): 4096 -> 2048, 32768 -> 4096, 98304..1M -> 8192.  Narrow
    # tiles are catastrophic once the CTA count explodes, so the ladder is
    # bounded below by the small-shape rule (widest tile leaving ~4 programs,
    # which wins the launch-bound shapes).
    if n >= 65536:
        return _MAX_BLOCK
    if n >= 8192:
        return 4096
    if n >= 2048:
        return 2048
    block = 128
    quarter = n >> 2
    while block < 2048 and block * 2 <= quarter:
        block *= 2
    return block


def _num_warps(block):
    if block < 256:
        return 1
    if block < 1024:
        return 4
    if block >= 4096:
        return 16
    return 8


def _in_channels(input, axis):
    nd = input.dim()
    a = axis + nd if axis < 0 else axis
    n_channels = input.shape[a]
    inner = 1
    for size in input.shape[a + 1 :]:
        inner *= size
    return n_channels, inner


def _fake_quantize_per_channel_affine_cachemask_impl(
    input,
    scale,
    zero_point,
    axis,
    quant_min,
    quant_max,
    output=None,
    cachemask=None,
):
    input = input.contiguous()
    scale = scale.contiguous()
    zero_point = zero_point.contiguous()

    if output is None:
        output = torch.empty_like(input)
    if cachemask is None:
        cachemask = torch.empty_like(input, dtype=torch.bool)

    n_elements = input.numel()
    if n_elements == 0:
        return output, cachemask

    n_channels, inner = _in_channels(input, axis)
    qmin = float(quant_min)
    qmax = float(quant_max)

    cachemask_u8 = cachemask.view(torch.uint8)
    with torch_device_fn.device(input.device):
        if n_elements <= _TINY_N:
            # Tiny inputs: single flat launch writing the byte mask directly.
            block = _block_for(n_elements)
            _fq_flat_kernel[(triton.cdiv(n_elements, block),)](
                input,
                scale,
                zero_point,
                scale,
                output,
                cachemask_u8,
                n_elements,
                qmin,
                qmax,
                INNER=inner,
                C=n_channels,
                BLOCK=block,
                MASKED=(n_elements % block) != 0,
                DIRECT=True,
                INV=False,
                FIN_INF=True,
                num_warps=_num_warps(block),
            )
        else:
            # Single pass: output and mask in one kernel, no temporary and no
            # conversion launch.
            block = _direct_block_for(n_elements)
            _fq_direct_kernel[(triton.cdiv(n_elements, block),)](
                input,
                scale,
                zero_point,
                output,
                cachemask_u8,
                n_elements,
                qmin,
                qmax,
                INNER=inner,
                C=n_channels,
                BLOCK=block,
                MASKED=(n_elements % block) != 0,
                num_warps=_direct_warps(block),
            )
    return output, cachemask


def fake_quantize_per_channel_affine_cachemask(
    input, scale, zero_point, axis, quant_min, quant_max
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_CHANNEL_AFFINE_CACHEMASK")
    return _fake_quantize_per_channel_affine_cachemask_impl(
        input, scale, zero_point, axis, quant_min, quant_max
    )


# --- Out variant -------------------------------------------------------------
# Semantics reproduced from the ATen reference (verified on this target):
#   q   = nearbyint_(half-to-even)(x * (1 / scale)) + zero_point   # fp32 opmath
#   m   = (q >= quant_min) & (q <= quant_max)                      # inclusive
#   out = (clamp(q, quant_min, quant_max) - zero_point) * scale
# The quotient must match the ATen CPU reference: measured tie cases show it
# uses a correctly rounded reciprocal multiply ``x * (1 / scale)`` (the master
# CPU reference and the old kunlunxin path agree on all 48 diagnostic cases).
# Ties round half-to-even (no native rint on this backend) via the
# magic-constant RNE that also defeats FMA contraction of the product into the
# rounding add.
# Both destinations (out0, out1) are written in place and returned.

_OUT_NDIM_MAX = 8


@triton.jit
def _out_round_half_to_even(x):
    """round-to-nearest, ties-to-even (matches std::nearbyint in fp32).

    The clamp is required, not decorative: without it the compiler contracts
    ``x * inv + 12582912`` into an FMA, skipping the rounding of the product,
    and exact half-way quotients drift one step from the ATen reference.
    Quantised quotients stay far below 2**22, where the trick is exact; larger
    quotients still clamp to quant_max.
    """
    big = 2147483648.0
    x = tl.minimum(tl.maximum(x, -big), big)
    return (x + 12582912.0) - 12582912.0


@triton.jit
def _fq_cachemask_kernel(
    x_ptr,
    s_ptr,
    z_ptr,
    o_ptr,
    m_ptr,
    n_elements,
    qmin,
    qmax,
    INNER: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    MB: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if INNER == 1:
        ch = off % C
    else:
        ch = (off // INNER) % C

    if FULL:
        # n_elements is an exact multiple of BLOCK: no lane is ever out of
        # bounds, so neither the loads nor the stores need predication.
        s = tl.load(s_ptr + ch).to(tl.float32)
        z = tl.load(z_ptr + ch).to(tl.float32)
        x = tl.load(x_ptr + off).to(tl.float32)
        inv = tl.div_rn(1.0, s)
        q = _out_round_half_to_even(x * inv) + z
        qc = tl.minimum(tl.maximum(q, qmin), qmax)
        # in-range == clamp did not change the value (identical to the inclusive
        # qmin/qmax test, and False for NaN), so reuse the clamp result.
        if MB:
            tl.store(m_ptr + off, q == qc)
        else:
            tl.store(m_ptr + off, (q == qc).to(tl.uint8))
        tl.store(o_ptr + off, ((qc - z) * s).to(o_ptr.dtype.element_ty))
    else:
        ok = off < n_elements
        s = tl.load(s_ptr + ch, mask=ok, other=1.0).to(tl.float32)
        z = tl.load(z_ptr + ch, mask=ok, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=ok, other=0.0).to(tl.float32)
        inv = tl.div_rn(1.0, s)
        q = _out_round_half_to_even(x * inv) + z
        qc = tl.minimum(tl.maximum(q, qmin), qmax)
        if MB:
            tl.store(m_ptr + off, q == qc, mask=ok)
        else:
            tl.store(m_ptr + off, (q == qc).to(tl.uint8), mask=ok)
        tl.store(o_ptr + off, ((qc - z) * s).to(o_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _fq_cachemask_strided_kernel(
    x_ptr,
    s_ptr,
    z_ptr,
    o_ptr,
    m_ptr,
    n_elements,
    inner,
    C,
    qmin,
    qmax,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    os6,
    os7,
    ms0,
    ms1,
    ms2,
    ms3,
    ms4,
    ms5,
    ms6,
    ms7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    ok = off < n_elements
    ch = (off // inner) % C
    s = tl.load(s_ptr + ch, mask=ok, other=1.0).to(tl.float32)
    z = tl.load(z_ptr + ch, mask=ok, other=0.0).to(tl.float32)
    inv = tl.div_rn(1.0, s)

    xo = tl.zeros([BLOCK], dtype=tl.int64)
    oo = tl.zeros([BLOCK], dtype=tl.int64)
    mo = tl.zeros([BLOCK], dtype=tl.int64)
    rem = off
    if NDIM > 7:
        i7 = rem % d7
        rem = rem // d7
        xo += i7 * xs7
        oo += i7 * os7
        mo += i7 * ms7
    if NDIM > 6:
        i6 = rem % d6
        rem = rem // d6
        xo += i6 * xs6
        oo += i6 * os6
        mo += i6 * ms6
    if NDIM > 5:
        i5 = rem % d5
        rem = rem // d5
        xo += i5 * xs5
        oo += i5 * os5
        mo += i5 * ms5
    if NDIM > 4:
        i4 = rem % d4
        rem = rem // d4
        xo += i4 * xs4
        oo += i4 * os4
        mo += i4 * ms4
    if NDIM > 3:
        i3 = rem % d3
        rem = rem // d3
        xo += i3 * xs3
        oo += i3 * os3
        mo += i3 * ms3
    if NDIM > 2:
        i2 = rem % d2
        rem = rem // d2
        xo += i2 * xs2
        oo += i2 * os2
        mo += i2 * ms2
    if NDIM > 1:
        i1 = rem % d1
        rem = rem // d1
        xo += i1 * xs1
        oo += i1 * os1
        mo += i1 * ms1
    i0 = rem % d0
    xo += i0 * xs0
    oo += i0 * os0
    mo += i0 * ms0

    x = tl.load(x_ptr + xo, mask=ok, other=0.0).to(tl.float32)
    q = _out_round_half_to_even(x * inv) + z
    qc = tl.minimum(tl.maximum(q, qmin), qmax)
    tl.store(m_ptr + mo, (q == qc).to(tl.uint8), mask=ok)
    tl.store(o_ptr + oo, ((qc - z) * s).to(o_ptr.dtype.element_ty), mask=ok)


def _out_run(
    input,
    scale,
    zero_point,
    axis,
    quant_min,
    quant_max,
    *,
    out0,
    out1,
):
    n_elements = input.numel()
    if n_elements == 0:
        return out0, out1

    nd = input.dim()
    shape = input.shape
    n_channels, inner = _in_channels(input, axis)

    if out1.dtype == torch.bool:
        mask_bool = True
        mask_arg = out1
    else:
        mask_bool = False
        mask_arg = out1.view(torch.uint8)

    qmin = float(quant_min)
    qmax = float(quant_max)

    if input.is_contiguous() and out0.is_contiguous() and mask_arg.is_contiguous():
        if n_elements <= _OUT_FUSED_N:
            # Single launch: per-lane tl.div_rn + direct byte mask store.  The
            # reciprocal cost is negligible at this size and wins one launch.
            if n_elements <= 2048:
                BLOCK = 128 if n_elements <= 512 else 1024
            else:
                BLOCK = 1024
            with torch_device_fn.device(input.device):
                _fq_cachemask_kernel[(triton.cdiv(n_elements, BLOCK),)](
                    input,
                    scale,
                    zero_point,
                    out0,
                    mask_arg,
                    n_elements,
                    qmin,
                    qmax,
                    INNER=inner,
                    C=n_channels,
                    BLOCK=BLOCK,
                    FULL=(n_elements % BLOCK == 0),
                    MB=mask_bool,
                    num_warps=1 if BLOCK < 256 else 4,
                )
            return out0, out1

        # Large: precompute 1/scale once (correctly rounded), then the flat
        # compute kernel (fp16 temporary mask) plus the byte conversion.
        inv = torch.empty(n_channels, dtype=torch.float32, device=input.device)
        inv_block = max(32, 1 << max(0, (n_channels - 1).bit_length()))
        BLOCK = _block_for(n_elements)
        mask_u8 = mask_arg.view(torch.uint8).view(-1)
        tmp_mask = torch.empty(n_elements, dtype=torch.float16, device=input.device)
        with torch_device_fn.device(input.device):
            _fq_recip_kernel[(1,)](scale, inv, n_channels, BLOCK=inv_block, num_warps=1)
            _fq_flat_kernel[(triton.cdiv(n_elements, BLOCK),)](
                input,
                scale,
                zero_point,
                inv,
                out0,
                tmp_mask,
                n_elements,
                qmin,
                qmax,
                INNER=inner,
                C=n_channels,
                BLOCK=BLOCK,
                MASKED=(n_elements % BLOCK != 0),
                DIRECT=False,
                INV=True,
                FIN_INF=False,
                num_warps=_num_warps(BLOCK),
            )
            conv_block = _conv_block_for(n_elements)
            _fq_f16_to_bool_kernel[(triton.cdiv(n_elements, conv_block),)](
                tmp_mask,
                mask_u8,
                n_elements,
                BLOCK=conv_block,
                FULL=(n_elements % conv_block == 0),
                num_warps=4,
            )
        return out0, out1

    # general strided fallback (no layout conversion on the data path)
    def _pad(seq):
        seq = list(seq) + [1] * (_OUT_NDIM_MAX - len(seq))
        return seq

    ds = _pad(shape)
    xs = _pad(input.stride())
    os_ = _pad([s // out0.element_size() for s in out0.stride()])
    mask_view = out1.view(torch.uint8) if mask_bool else out1
    ms = _pad(mask_view.stride())
    BLOCK = 1024
    with torch_device_fn.device(input.device):
        _fq_cachemask_strided_kernel[(triton.cdiv(n_elements, BLOCK),)](
            input,
            scale,
            zero_point,
            out0,
            mask_view,
            n_elements,
            inner,
            n_channels,
            qmin,
            qmax,
            *ds,
            *xs,
            *os_,
            *ms,
            NDIM=nd,
            BLOCK=BLOCK,
            num_warps=4,
        )
    return out0, out1


def fake_quantize_per_channel_affine_cachemask_out(
    input, scale, zero_point, axis, quant_min, quant_max, *, out0, out1
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_CHANNEL_AFFINE_CACHEMASK_OUT")
    return _out_run(
        input, scale, zero_point, axis, quant_min, quant_max, out0=out0, out1=out1
    )
