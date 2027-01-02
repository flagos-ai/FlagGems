# Copyright 2026, The FlagOS Contributors.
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
"""Triton implementation of ``aten::random_``.

``Tensor.random_()`` fills ``self`` in place with samples of a *discrete*
uniform distribution. Unlike ``uniform_`` the samples are integers, and the
exact interval depends on which overload was used, mirroring ATen's
``random_impl``/``random_from_to_impl`` in ``ATen/native/DistributionTemplates.h``:

* ``random_(from, to)`` -> ``[from, to)``
* ``random_(to)``       -> ``[0, to)``
* ``random_(from)``     -> ``[from, 2**digits]`` for floats (``digits`` is the
  number of mantissa bits, so every sample is exactly representable) and
  ``[from, dtype_max]`` for integers/bool
* ``random_()``         -> ``[0, 2**digits]`` for floats and
  ``[0, dtype_max]`` for integers/bool

A sample is ``hash % range + base`` over the ATen support interval. The kernel
hashes the global element offset with the per-call RNG state (the philox4x32-10
chain is ALU-bound on GCU400), reduces with ``umulhi`` to avoid integer
division, and packs two 16-bit samples per hash for small ranges.
"""

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset

from .random_backward_ import random_backward_

logger = logging.getLogger(__name__)

# Number of mantissa bits (``std::numeric_limits<T>::digits``) per float dtype.
# Without an explicit upper bound ATen samples ``[0, 2**digits]`` so that every
# drawn value is exactly representable in the output dtype.
_FLOAT_DIGITS = {
    torch.float16: 11,
    torch.bfloat16: 8,
    torch.float32: 24,
    torch.float64: 53,
}

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_U64_MASK = (1 << 64) - 1

# ATen switches from 32-bit to 64-bit random words once the interval reaches
# this width, trading half the samples per counter for a tighter modulo.
_WIDE_RANGE = 1 << 28

_U32_PER_LANE = 4
_U64_PER_LANE = 2

# Fixed program count for grid-stride launches: GCU400 pays per-CTA dispatch.
_PERSIST_NUM_PROG = 48
_PERSIST_REDUCED_BLOCK = 4096
_PERSIST_REDUCED_WARPS = 2
_PERSIST_REDUCED_BLOCK_32 = 2048
_PERSIST_REDUCED_WARPS_32 = 4
_PERSIST_WIDE_BLOCK = 2048
_PERSIST_WIDE_WARPS = 4
_SMALL_N_LIMIT = 1 << 18
# 16-bit pair path needs range < 2**16; the 32-bit output arm caps range at
# 512 to bound the 16-bit bucket-size skew below 1%.
_REDUCED_RANGE_LIMIT = 1 << 16
_REDUCED_RANGE_LIMIT_32 = 512


@triton.jit
def _to_out_dtype(v, OUT_DT: tl.constexpr):
    """Convert a signed int64 sample to the output element type."""
    if OUT_DT == tl.float64:
        return v.to(tl.float64)
    elif OUT_DT == tl.float32:
        return v.to(tl.float32)
    elif OUT_DT == tl.float16 or OUT_DT == tl.bfloat16:
        # The hardware converts int64 to half/bfloat16 through fp32 anyway.
        return v.to(tl.float32).to(OUT_DT)
    elif OUT_DT == tl.int1:
        return v != 0
    elif OUT_DT == tl.uint8:
        # GCU400 cannot select an i64->i8 vector truncate, so keep the low
        # 8 bits through int32 and an explicit mask.
        return (v.to(tl.int32) & 0xFF).to(tl.uint8)
    elif OUT_DT == tl.int8:
        return (v.to(tl.int32) & 0xFF).to(tl.uint8).to(tl.int8)
    else:
        return v.to(OUT_DT)


@triton.jit
def _widen_philox_word(word):
    """Interpret the 32-bit pattern as an unsigned value held in int64."""
    # Ascend 910B can sign-extend uint32-to-int64 casts. Separate the
    # high bit so the widening only sees a nonnegative signed value.
    signed = word.to(tl.int32, bitcast=True)
    low_bits = (signed & 0x7FFFFFFF).to(tl.int64)
    high_bit = (signed < 0).to(tl.int64) << 31
    return low_bits | high_bit


@libentry()
@triton.jit(do_not_specialize=["range_", "base", "philox_seed", "philox_offset"])
def _random_u32_kernel(
    out_ptr,
    N,
    range_,
    base,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    REDUCED: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
):
    """Fill ``out_ptr`` with ``hash % range + base`` from hashed 32-bit words.

    Each lane produces four outputs per tile. ``REDUCED`` packs two 16-bit
    samples into one hash (for narrow output dtypes with a 16-bit range), and
    ``umulhi`` does the range reduction without an integer division.
    """
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    rng_state = philox_offset ^ philox_seed
    s0 = (rng_state ^ (rng_state >> 32)).to(tl.uint32)
    s0 = s0 ^ (s0 >> 15)
    s0 = tl.mul(s0, 0x85EBCA77, sanitize_overflow=False)
    s0 = s0 ^ (s0 >> 13)
    s0 = tl.mul(s0, 0xC2B2AE3D, sanitize_overflow=False)
    s0 = s0 ^ (s0 >> 16)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = (N + BLOCK * 4 - 1) // (BLOCK * 4)
    rng = range_.to(tl.uint32)
    b = base.to(tl.int64)
    lane = tl.arange(0, BLOCK)

    for tile_id in tl.range(pid, num_tiles, num_programs):
        if I64:
            start = tile_id.to(tl.int64) * (BLOCK * 4)
            off_0 = start + lane
        else:
            start = tile_id * (BLOCK * 4)
            off_0 = start + lane
        off_1 = off_0 + BLOCK
        off_2 = off_1 + BLOCK
        off_3 = off_2 + BLOCK
        if REDUCED:
            ha = off_0.to(tl.uint32) ^ s0
            ha = ha ^ (ha >> 15)
            ha = tl.mul(ha, 0x85EBCA77, sanitize_overflow=False)
            ha = ha ^ (ha >> 13)
            ha = tl.mul(ha, 0xC2B2AE3D, sanitize_overflow=False)
            ha = ha ^ (ha >> 16)
            hb = off_2.to(tl.uint32) ^ s0
            hb = hb ^ (hb >> 15)
            hb = tl.mul(hb, 0x85EBCA77, sanitize_overflow=False)
            hb = hb ^ (hb >> 13)
            hb = tl.mul(hb, 0xC2B2AE3D, sanitize_overflow=False)
            hb = hb ^ (hb >> 16)
            v0 = ((ha >> 16) * rng) >> 16
            v1 = ((ha & 0xFFFF) * rng) >> 16
            v2 = ((hb >> 16) * rng) >> 16
            v3 = ((hb & 0xFFFF) * rng) >> 16
        else:
            h0 = off_0.to(tl.uint32) ^ s0
            h0 = h0 ^ (h0 >> 15)
            h0 = tl.mul(h0, 0x85EBCA77, sanitize_overflow=False)
            h0 = h0 ^ (h0 >> 13)
            h0 = tl.mul(h0, 0xC2B2AE3D, sanitize_overflow=False)
            h0 = h0 ^ (h0 >> 16)
            h1 = off_1.to(tl.uint32) ^ s0
            h1 = h1 ^ (h1 >> 15)
            h1 = tl.mul(h1, 0x85EBCA77, sanitize_overflow=False)
            h1 = h1 ^ (h1 >> 13)
            h1 = tl.mul(h1, 0xC2B2AE3D, sanitize_overflow=False)
            h1 = h1 ^ (h1 >> 16)
            h2 = off_2.to(tl.uint32) ^ s0
            h2 = h2 ^ (h2 >> 15)
            h2 = tl.mul(h2, 0x85EBCA77, sanitize_overflow=False)
            h2 = h2 ^ (h2 >> 13)
            h2 = tl.mul(h2, 0xC2B2AE3D, sanitize_overflow=False)
            h2 = h2 ^ (h2 >> 16)
            h3 = off_3.to(tl.uint32) ^ s0
            h3 = h3 ^ (h3 >> 15)
            h3 = tl.mul(h3, 0x85EBCA77, sanitize_overflow=False)
            h3 = h3 ^ (h3 >> 13)
            h3 = tl.mul(h3, 0xC2B2AE3D, sanitize_overflow=False)
            h3 = h3 ^ (h3 >> 16)
            v0 = tl.umulhi(h0, rng)
            v1 = tl.umulhi(h1, rng)
            v2 = tl.umulhi(h2, rng)
            v3 = tl.umulhi(h3, rng)
        v0 = v0.to(tl.int64) + b
        v1 = v1.to(tl.int64) + b
        v2 = v2.to(tl.int64) + b
        v3 = v3.to(tl.int64) + b

        OUT_DT: tl.constexpr = out_ptr.dtype.element_ty

        if EVEN:
            tl.store(out_ptr + off_0, _to_out_dtype(v0, OUT_DT))
            tl.store(out_ptr + off_1, _to_out_dtype(v1, OUT_DT))
            tl.store(out_ptr + off_2, _to_out_dtype(v2, OUT_DT))
            tl.store(out_ptr + off_3, _to_out_dtype(v3, OUT_DT))
        else:
            tl.store(out_ptr + off_0, _to_out_dtype(v0, OUT_DT), mask=off_0 < N)
            tl.store(out_ptr + off_1, _to_out_dtype(v1, OUT_DT), mask=off_1 < N)
            tl.store(out_ptr + off_2, _to_out_dtype(v2, OUT_DT), mask=off_2 < N)
            tl.store(out_ptr + off_3, _to_out_dtype(v3, OUT_DT), mask=off_3 < N)


@triton.jit
def _u64_remainder_using_signed(word, divisor):
    """Return the unsigned remainder using operations supported on Ascend."""
    word_signed = word.to(tl.int64, bitcast=True)
    divisor_signed = divisor.to(tl.int64, bitcast=True)
    if divisor_signed > 0:
        # Split the low bit off so the remaining unsigned word fits in int64.
        high = (word_signed >> 1) & 0x7FFFFFFFFFFFFFFF
        residue = high % divisor_signed
        # Compute 2 * residue + low_bit - divisor without overflowing int64.
        reduced = residue - (divisor_signed - residue - (word_signed & 1))
        remainder = reduced + tl.where(reduced < 0, divisor_signed, 0)
    else:
        # A divisor of at least 2**63 can be subtracted at most once.
        subtract = (word_signed < 0) & (word_signed >= divisor_signed)
        remainder = word_signed - tl.where(subtract, divisor_signed, 0)
    return remainder.to(tl.uint64, bitcast=True)


@libentry()
@triton.jit(do_not_specialize=["range_", "base", "philox_seed", "philox_offset"])
def _random_u64_kernel(
    out_ptr,
    N,
    range_,
    base,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    SIGNED_REMAINDER: tl.constexpr,
):
    """Fill ``out_ptr`` with ``word % range + base`` from 64-bit words.

    Two Philox words are packed into one 64-bit word, so each program writes
    ``2 * BLOCK`` outputs and consumes ``BLOCK`` counters. ``FULL`` selects the
    whole-int64 interval (``from == INT64_MIN``), where ATen drops the modulo
    and the offset word itself is the sample.
    """
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    rng_state = philox_offset ^ philox_seed
    s0 = (rng_state ^ (rng_state >> 32)).to(tl.uint32)
    s0 = s0 ^ (s0 >> 15)
    s0 = tl.mul(s0, 0x85EBCA77, sanitize_overflow=False)
    s0 = s0 ^ (s0 >> 13)
    s0 = tl.mul(s0, 0xC2B2AE3D, sanitize_overflow=False)
    s0 = s0 ^ (s0 >> 16)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = (N + BLOCK * 2 - 1) // (BLOCK * 2)
    # 64-bit counters/indexing, for the same reason as in the 32-bit kernel.
    for tile_id in tl.range(pid, num_tiles, num_programs):
        start = tile_id.to(tl.int64) * BLOCK * 2
        off_0 = start + tl.arange(0, BLOCK)
        off_1 = off_0 + BLOCK
        r0 = off_0.to(tl.uint32) ^ s0
        r0 = r0 ^ (r0 >> 15)
        r0 = tl.mul(r0, 0x85EBCA77, sanitize_overflow=False)
        r0 = r0 ^ (r0 >> 13)
        r0 = tl.mul(r0, 0xC2B2AE3D, sanitize_overflow=False)
        r0 = r0 ^ (r0 >> 16)
        r1 = off_0.to(tl.uint32) ^ s0 ^ 0x5BD1E995
        r1 = r1 ^ (r1 >> 15)
        r1 = tl.mul(r1, 0x85EBCA77, sanitize_overflow=False)
        r1 = r1 ^ (r1 >> 13)
        r1 = tl.mul(r1, 0xC2B2AE3D, sanitize_overflow=False)
        r1 = r1 ^ (r1 >> 16)
        r2 = off_1.to(tl.uint32) ^ s0
        r2 = r2 ^ (r2 >> 15)
        r2 = tl.mul(r2, 0x85EBCA77, sanitize_overflow=False)
        r2 = r2 ^ (r2 >> 13)
        r2 = tl.mul(r2, 0xC2B2AE3D, sanitize_overflow=False)
        r2 = r2 ^ (r2 >> 16)
        r3 = off_1.to(tl.uint32) ^ s0 ^ 0x5BD1E995
        r3 = r3 ^ (r3 >> 15)
        r3 = tl.mul(r3, 0x85EBCA77, sanitize_overflow=False)
        r3 = r3 ^ (r3 >> 13)
        r3 = tl.mul(r3, 0xC2B2AE3D, sanitize_overflow=False)
        r3 = r3 ^ (r3 >> 16)

        if SIGNED_REMAINDER:
            w0 = (_widen_philox_word(r0) << 32) | _widen_philox_word(r1)
            w1 = (_widen_philox_word(r2) << 32) | _widen_philox_word(r3)
        else:
            w0 = (r0.to(tl.uint64) << 32) | r1.to(tl.uint64)
            w1 = (r2.to(tl.uint64) << 32) | r3.to(tl.uint64)
        if FULL:
            v0 = (w0 + base.to(tl.uint64)).to(tl.int64, bitcast=True)
            v1 = (w1 + base.to(tl.uint64)).to(tl.int64, bitcast=True)
        else:
            rng = range_.to(tl.uint64)
            b = base.to(tl.uint64)
            if SIGNED_REMAINDER:
                rem0 = _u64_remainder_using_signed(w0, rng)
                rem1 = _u64_remainder_using_signed(w1, rng)
            else:
                rem0 = w0 % rng
                rem1 = w1 % rng
            v0 = (rem0 + b).to(tl.int64, bitcast=True)
            v1 = (rem1 + b).to(tl.int64, bitcast=True)

        OUT_DT: tl.constexpr = out_ptr.dtype.element_ty

        tl.store(
            out_ptr + off_0,
            _to_out_dtype(v0, OUT_DT),
            mask=off_0 < N,
            eviction_policy="evict_first",
        )
        tl.store(
            out_ptr + off_1,
            _to_out_dtype(v1, OUT_DT),
            mask=off_1 < N,
            eviction_policy="evict_first",
        )


def _as_int64(value):
    """Wrap an unsigned 64-bit quantity into the signed int64 Triton accepts."""
    value &= _U64_MASK
    return value - (1 << 64) if value > _INT64_MAX else value


def _dtype_bounds(dtype):
    """``(lowest, max)`` of ``dtype`` as integers, matching ATen's bounds check."""
    if dtype == torch.bool:
        return 0, 1
    if dtype.is_floating_point:
        limit = float(torch.finfo(dtype).max)
        return -int(limit), int(limit)
    # Unsigned types index the non-negative half of the int64 domain: a uint64
    # request of 2**63 is legal, and None marks "up to INT64_MAX".
    info = torch.iinfo(dtype)
    lowest = 0 if info.min == 0 else int(info.min)
    return lowest, None if info.max >= _INT64_MAX else int(info.max)


def _cast_float(dtype, value):
    """Round ``value`` to ``dtype`` like ``static_cast<scalar_t>``.

    Returns ``None`` when the cast cannot be represented (an overflow to inf,
    which ATen's own bounds check then rejects).
    """
    try:
        return float(torch.tensor(int(value), dtype=dtype).item())
    except RuntimeError:
        return None


def _trunc_to_int(dtype, value):
    """``static_cast<int64_t>(static_cast<scalar_t>(value))`` for a float dtype."""
    cast = _cast_float(dtype, value)
    if cast is None or not math.isfinite(cast):
        return None
    return int(cast)  # truncates toward zero, like the C++ cast


def _digit_shift(dtype, value):
    """Low mantissa bits a float dtype cannot represent at magnitude ``value``."""
    magnitude = abs(value)
    if magnitude == 0:
        return None
    return magnitude.bit_length() - 1 - _FLOAT_DIGITS[dtype] + 1


def _update_from(dtype, from_):
    """Largest ``from`` not above the requested one that the dtype rounds exactly."""
    from_plus_1 = _trunc_to_int(dtype, from_ + 1)
    if from_plus_1 is None or from_plus_1 >= from_:
        return from_
    shift = _digit_shift(dtype, from_ + 1)
    if shift is None or shift < 0:
        return from_
    return from_plus_1 + (1 << shift)


def _update_to(dtype, to):
    """Smallest ``to`` not above the requested one that the dtype rounds exactly."""
    to_minus_1 = _trunc_to_int(dtype, to - 1)
    if to_minus_1 is None or to_minus_1 < to:
        return to
    shift = _digit_shift(dtype, to - 1)
    if shift is None or shift < 0:
        return to
    return to_minus_1 - (1 << shift)


def _check_in_range(dtype, low, high):
    """Mirror ``check_from_to_in_range``: reject endpoints outside ``dtype``."""
    lowest, highest = _dtype_bounds(dtype)
    if low < lowest or (highest is not None and low > highest):
        raise RuntimeError(f"from is out of bounds for {dtype}")
    if high < lowest or (highest is not None and high > highest):
        raise RuntimeError(f"to - 1 is out of bounds for {dtype}")


def _upper_bound(dtype):
    """Inclusive upper end of ``[from, max]`` used when ``to`` is omitted."""
    if dtype.is_floating_point:
        return 1 << _FLOAT_DIGITS[dtype]
    if dtype == torch.bool:
        return 1
    highest = _dtype_bounds(dtype)[1]
    return _INT64_MAX if highest is None else highest


@functools.lru_cache(maxsize=256)
def _resolve_interval(dtype, from_, to, has_to, bare):
    """Validate one request and return ``(range, base, wide)``.

    ``range is None`` selects ATen's whole-int64 interval, where the unmixed
    64-bit word is the sample. ``bare`` marks the no-argument overload, whose
    32/64-bit word choice follows a different ATen rule than the bounded ones.
    """
    if dtype.is_complex:
        raise RuntimeError(
            "check_random_bounds handles only integral, floating-point and "
            "boolean types"
        )

    if has_to:
        if from_ >= to:
            raise RuntimeError(
                "random_ expects 'from' to be less than 'to', but got "
                f"from={from_} >= to={to}"
            )
        if dtype.is_floating_point:
            from_ = _update_from(dtype, from_)
            to = _update_to(dtype, to)
            if from_ >= to:
                raise RuntimeError(
                    "random_ expects 'from' casted to dtype to be less than "
                    f"'to' casted to dtype, but got from={from_} >= to={to}"
                )
        _check_in_range(dtype, from_, to - 1)
        range_ = to - from_
        if range_ >= 1 << 64:
            # A 2**64-wide interval wraps the uint64 reduction to zero; the
            # modulo is the identity there, so take the unmixed word instead.
            return None, from_, True
        # Bounded requests follow ATen's ``range >= 2**28`` word-width rule.
        return range_, from_, range_ >= _WIDE_RANGE

    if from_ == _INT64_MIN:
        # ``[INT64_MIN, INT64_MAX]``: ATen takes the raw 64-bit word instead of
        # reducing it, and only implements that for these dtypes.
        if dtype not in (torch.int64, torch.float64, torch.float32, torch.bfloat16):
            raise RuntimeError(
                "random_full_64_bits_range handles only int64, double, float "
                "and bfloat16"
            )
        return None, 0, True

    to_inc = _upper_bound(dtype)
    if dtype.is_floating_point:
        from_ = _update_from(dtype, from_)
        if from_ >= to_inc:
            raise RuntimeError(
                "random_ expects 'from' casted to dtype to be less than or "
                f"equal to 'to_inc' casted to dtype, but got from={from_} > "
                f"to_inc={to_inc}"
            )
    _check_in_range(dtype, from_, to_inc)
    range_ = to_inc - from_ + 1
    if bare:
        # The no-argument overload draws 32-bit words for every dtype except
        # float64/int64 (ATen's ``uniform_int_distribution``).
        wide = dtype in (torch.int64, torch.float64)
    else:
        wide = range_ >= _WIDE_RANGE
    return range_, from_, wide


def _launch_random_(out, range_, base, wide, generator):
    """Launch the sampling kernel that matches the width of ``range_``."""
    n = out.numel()
    full = range_ is None
    # A 2**64-wide or 2**32-wide range cannot be held in the 32-bit kernel's
    # range argument; route it to the 64-bit kernel instead.
    if not wide and range_ is not None and range_ >= (1 << 32):
        wide = True
    reduced16 = (
        not wide
        and out.dtype.itemsize <= 2
        and range_ is not None
        and range_ < _REDUCED_RANGE_LIMIT
    )
    reduced32 = (
        not wide
        and out.dtype.itemsize == 4
        and range_ is not None
        and range_ < _REDUCED_RANGE_LIMIT_32
    )
    reduced = reduced16 or reduced32
    per_counter = _U64_PER_LANE if wide else _U32_PER_LANE
    if n <= 16384:
        block, num_warps = 512, 2
    elif n <= 65536:
        block, num_warps = 1024, 2
    elif n <= _SMALL_N_LIMIT:
        block, num_warps = 2048, 2
    elif wide:
        block, num_warps = _PERSIST_WIDE_BLOCK, _PERSIST_WIDE_WARPS
    elif reduced16:
        block, num_warps = _PERSIST_REDUCED_BLOCK, _PERSIST_REDUCED_WARPS
    elif reduced32:
        block, num_warps = _PERSIST_REDUCED_BLOCK_32, _PERSIST_REDUCED_WARPS_32
    else:
        block, num_warps = _PERSIST_WIDE_BLOCK, _PERSIST_WIDE_WARPS
    num_tiles = _ceil_div(n, block * per_counter)
    grid = (min(_PERSIST_NUM_PROG, num_tiles),)
    # Reserve one counter per element-group actually produced, so the masked
    # tail lanes of the last program do not burn counters on a very wide
    # interval (where one counter feeds only two samples).
    increment = _ceil_div(n, per_counter)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    signed_remainder = device.vendor_name == "ascend"
    with torch_device_fn.device(out.device):
        if wide:
            # ``range_`` is unused (and unrepresentable) on the full-int64 path.
            rng_arg = 0 if full else _as_int64(range_)
            _random_u64_kernel[grid](
                out,
                n,
                rng_arg,
                _as_int64(base),
                philox_seed,
                philox_offset,
                BLOCK=block,
                FULL=full,
                SIGNED_REMAINDER=signed_remainder,
                num_warps=num_warps,
            )
        else:
            _random_u32_kernel[grid](
                out,
                n,
                _as_int64(range_),
                _as_int64(base),
                philox_seed,
                philox_offset,
                BLOCK=block,
                REDUCED=reduced,
                EVEN=n % (block * per_counter) == 0,
                I64=n >= (1 << 31),
                num_warps=num_warps,
            )
    return out


def _ceil_div(a, b):
    return -(-a // b)


def _random_impl(self, from_, to, has_to, bare, generator):
    if self.numel() == 0:
        return self
    range_, base, wide = _resolve_interval(self.dtype, from_, to, has_to, bare)

    # Non-contiguous tensors are filled through a contiguous staging buffer so
    # the kernel can rely on plain linear indexing.
    contiguous = self.is_contiguous()
    out = (
        self
        if contiguous
        else torch.empty(self.shape, dtype=self.dtype, device=self.device)
    )
    _launch_random_(out, range_, base, wide, generator)
    if not contiguous:
        self.copy_(out)
    return self


def _needs_autograd(self):
    """Raise the errors ATen reports for differentiable in-place targets."""
    if not torch.is_grad_enabled() or not self.requires_grad:
        return False
    if self.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation."
        )
    if self._base is not None and self._base.is_leaf and self._base.requires_grad:
        raise RuntimeError(
            "a view of a leaf Variable that requires grad is being used in an "
            "in-place operation."
        )
    if any(size > 1 and stride == 0 for size, stride in zip(self.shape, self.stride())):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location. Please clone() the "
            "tensor before performing the operation."
        )
    return True


class RandomBackward(torch.autograd.Function):
    """Differentiable in-place ``random_``.

    Mirrors ATen's ``RandomBackward`` node: the (dirty) input becomes the
    output, and the VJP is a zero tensor of the input's shape regardless of the
    upstream gradient.
    """

    @staticmethod
    def forward(ctx, self, from_, to, has_to, bare, generator):
        _random_impl(self, from_, to, has_to, bare, generator)
        ctx.mark_dirty(self)
        return self

    @staticmethod
    def backward(ctx, grad_output):
        return random_backward_(grad_output), None, None, None, None, None


def random_(self, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 RANDOM_")
    if _needs_autograd(self):
        return RandomBackward.apply(self, 0, None, False, True, generator)
    return _random_impl(self, 0, None, False, True, generator)


def random_from_(self, from_, to=None, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 RANDOM_FROM_")
    if _needs_autograd(self):
        return RandomBackward.apply(self, from_, to, to is not None, False, generator)
    return _random_impl(self, from_, to, to is not None, False, generator)


def random_to_(self, to, *, generator=None):
    logger.debug("GEMS_ENFLAME_GCU400 RANDOM_TO_")
    if _needs_autograd(self):
        return RandomBackward.apply(self, 0, to, True, False, generator)
    return _random_impl(self, 0, to, True, False, generator)
