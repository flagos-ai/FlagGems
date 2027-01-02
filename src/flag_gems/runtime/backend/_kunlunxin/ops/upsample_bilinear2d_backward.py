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

"""Kunlunxin backend override for ``upsample_bilinear2d_backward``.

The generic implementation clamps source coordinates inside load addresses,
which defeats XPU address vectorization; atomics are simulated on this backend
and unusably slow.  The kernels below keep every load address affine (masking
out-of-range taps instead of clamping), use separable passes, and fall back to
the generic implementation for inputs these paths decline.
"""

import logging
import math
import struct
import warnings
from collections import OrderedDict

import torch
import triton
import triton.language as tl

from flag_gems.ops.upsample_bilinear2d_backward import (
    _bilinear_backward_fill_or_copy,
    _bilinear_backward_isinf,
    _bilinear_backward_weight,
)
from flag_gems.ops.upsample_bilinear2d_backward import (
    upsample_bilinear2d_backward as _generic_upsample_bilinear2d_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _klx_bilinear_window(size_in, size_out, scale, align_corners):
    """Bounded tap count for one unclamped inverse axis.

    Each input index owns every output whose source coordinate lands in
    ``[i - 1, i + 1)``; the last index additionally absorbs the clamped tail.
    """
    if size_in == 1:
        return size_out
    shift = 0.0 if align_corners else 0.5
    taps = math.floor(2.0 / scale) + 2
    start_last = math.floor((size_in - 2 + shift) / scale - shift)
    return max(taps, size_out - start_last)


# ---------------------------------------------------------------------------
# Kunlunxin (XPU Triton) paths.
#
# The generic kernels issue one masked gather per candidate tap. On XPU the
# vectorizer only keeps loads coalesced while the address stays an affine
# expression of the lane id; clamping the coordinate (`tl.minimum` /
# `tl.maximum` inside the address) or using atomics (simulated on this
# backend) makes the kernel 10-100x slower. The kernels below keep every
# address affine and mask the taps instead; out-of-range lanes are predicated
# off by the load mask, so a negative coordinate never touches memory.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _klx_bilinear_backward_copy_kernel(
    Source,
    Destination,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
    PROGRAMS: tl.constexpr,
):
    # Identical physical layouts: copy the storage in linear tiles.
    for tile in range(tl.cdiv(TOTAL, PROGRAMS * BLOCK)):
        offsets = (tl.program_id(0) + tile * PROGRAMS) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < TOTAL
        tl.store(
            Destination + offsets, tl.load(Source + offsets, valid, other=0), valid
        )


@libentry()
@triton.jit
def _klx_bilinear_backward_axis_kernel(
    Source,
    Destination,
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    SS3: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    DS2: tl.constexpr,
    DS3: tl.constexpr,
    HORIZONTAL: tl.constexpr,
    SCALE: tl.constexpr,
    ALIGN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    PROGRAMS: tl.constexpr,
):
    for tile in range(tl.cdiv(N * C * H * W, PROGRAMS * BLOCK)):
        block_id = tl.program_id(0) + tile * PROGRAMS
        offsets = block_id * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < N * C * H * W
        x = offsets % W
        y = offsets // W % H
        c = offsets // (W * H) % C
        n = offsets // (W * H * C)
        if HORIZONTAL:
            index = x
            source = Source + n * SS0 + c * SS1 + y * SS2
            destination = Destination + n * DS0 + c * DS1 + y * DS2
            step: tl.constexpr = SS3
            dst_off = x * DS3
        else:
            index = y
            source = Source + n * SS0 + c * SS1 + x * SS3
            destination = Destination + n * DS0 + c * DS1 + x * DS3
            step: tl.constexpr = SS2
            dst_off = y * DS2
        shift: tl.constexpr = 0.0 if ALIGN else 0.5
        if SCALE == 0.0 or INPUT == 1:
            start = tl.zeros((BLOCK,), tl.int32)
        else:
            # Keep the address affine: no min/max clamp here. Out-of-range
            # taps are masked and therefore never dereferenced.
            start = tl.floor(
                (index.to(tl.float32) - 1.0 + shift)
                * tl.full((), 1.0 / SCALE, tl.float32)
                - shift
            ).to(tl.int32)
        result = tl.zeros((BLOCK,), tl.float32)
        for delta in tl.static_range(K):
            output = start + delta
            weight, matches, zero_tap = _bilinear_backward_weight(
                output, index, INPUT, SCALE, ALIGN, tl.float32
            )
            active = valid & (output >= 0) & (output < OUTPUT) & matches
            value = tl.load(source + output * step, active, other=0.0).to(tl.float32)
            contribution = tl.where(
                zero_tap & _bilinear_backward_isinf(value),
                float("nan"),
                weight * value,
            )
            result += tl.where(active, contribution, 0.0)
        tl.store(destination + dst_off, result, valid)


# ---------------------------------------------------------------------------
# Kunlunxin optimized kernels (contiguous path).
#
# The XPU Triton backend vectorizes unit-stride loads; partially strided
# gathers and per-lane comparison chains are several times slower.  These
# kernels flatten the spatial grid over 1024-lane blocks, keep per-axis tap
# weights in small precomputed tables (or compile-time constants for the
# exact 2x cases) and use output-centric scatter where the mapping is
# disjoint.
# ---------------------------------------------------------------------------


def _klx_f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


_KLX_AXIS_TABLE_MAX_ELEMS = 1 << 20
_KLX_AXIS_TABLE_CACHE_MAX_ENTRIES = 16
_KLX_AXIS_TABLE_CACHE_MAX_ELEMS = 1 << 20
_KLX_AXIS_TABLE_CACHE = OrderedDict()
_KLX_AXIS_TABLE_CACHE_ELEMS = 0
_KLX_AXIS_TAP_COUNT_CACHE_MAX_ENTRIES = 256
_KLX_AXIS_TAP_COUNT_CACHE = OrderedDict()


def _klx_axis_candidate_range(i, size_in, size_out, scale, shift):
    if size_in == 1 or scale == 0.0 or i == 0 or i == size_in - 1:
        return range(size_out)
    lo_val = (i - 1.0 + shift) / scale - shift
    hi_val = (i + 1.0 + shift) / scale - shift
    if lo_val >= size_out:
        lo = size_out
    elif lo_val <= -2.0:
        lo = 0
    else:
        lo = max(0, math.floor(lo_val) - 2)
    if hi_val >= size_out:
        hi = size_out
    elif hi_val <= -3.0:
        hi = 0
    else:
        hi = min(size_out, math.floor(hi_val) + 3)
    return range(lo, hi)


def _klx_axis_output_tap(o, i, limit, s32, align_corners):
    if align_corners:
        real = _klx_f32(_klx_f32(float(o)) * s32)
    else:
        t = _klx_f32(float(o) + 0.5)
        t = _klx_f32(t * s32)
        t = _klx_f32(t - 0.5)
        real = t if t > 0.0 else 0.0
    capped = real if real < _klx_f32(float(limit)) else _klx_f32(float(limit))
    lower = int(capped)
    if lower > limit:
        lower = limit
    upper = lower + 1
    if upper > limit:
        upper = limit
    frac = _klx_f32(real - _klx_f32(float(lower)))
    if frac > 1.0:
        frac = 1.0
    if i != lower and i != upper:
        return None
    w = _klx_f32(1.0 - frac) if i == lower else 0.0
    if i == upper:
        w = _klx_f32(w + frac)
    zero_tap = ((i == lower) and frac == 1.0) or ((i == upper) and frac == 0.0)
    merged_z = zero_tap and (lower == upper)
    return w, merged_z


def _klx_axis_tap_count(size_in, size_out, scale, align_corners):
    key = (int(size_in), int(size_out), float(scale), bool(align_corners))
    cached = _KLX_AXIS_TAP_COUNT_CACHE.get(key)
    if cached is not None:
        _KLX_AXIS_TAP_COUNT_CACHE.move_to_end(key)
        return cached
    shift = 0.0 if align_corners else 0.5
    s32 = _klx_f32(float(scale))
    limit = size_in - 1
    kmax = 1
    for i in range(size_in):
        count = 0
        for o in _klx_axis_candidate_range(i, size_in, size_out, scale, shift):
            if _klx_axis_output_tap(o, i, limit, s32, align_corners) is not None:
                count += 1
        if count > kmax:
            kmax = count
    _KLX_AXIS_TAP_COUNT_CACHE[key] = kmax
    while len(_KLX_AXIS_TAP_COUNT_CACHE) > _KLX_AXIS_TAP_COUNT_CACHE_MAX_ENTRIES:
        _KLX_AXIS_TAP_COUNT_CACHE.popitem(last=False)
    return kmax


def _klx_axis_table_cache_get(key):
    cached = _KLX_AXIS_TABLE_CACHE.get(key)
    if cached is None:
        return None
    _KLX_AXIS_TABLE_CACHE.move_to_end(key)
    return cached[0]


def _klx_axis_table_cache_put(key, result, n):
    global _KLX_AXIS_TABLE_CACHE_ELEMS
    old = _KLX_AXIS_TABLE_CACHE.pop(key, None)
    if old is not None:
        _KLX_AXIS_TABLE_CACHE_ELEMS -= old[1]
    _KLX_AXIS_TABLE_CACHE[key] = (result, n)
    _KLX_AXIS_TABLE_CACHE_ELEMS += n
    while (
        len(_KLX_AXIS_TABLE_CACHE) > _KLX_AXIS_TABLE_CACHE_MAX_ENTRIES
        or _KLX_AXIS_TABLE_CACHE_ELEMS > _KLX_AXIS_TABLE_CACHE_MAX_ELEMS
    ):
        _, (_, evicted_n) = _KLX_AXIS_TABLE_CACHE.popitem(last=False)
        _KLX_AXIS_TABLE_CACHE_ELEMS -= evicted_n


def _klx_axis_table(size_in, size_out, scale, align_corners, device):
    key = (int(size_in), int(size_out), float(scale), bool(align_corners), device)
    cached = _klx_axis_table_cache_get(key)
    if cached is not None:
        return cached
    pad = max(1, triton.next_power_of_2(size_in))
    if _klx_axis_tap_count(size_in, size_out, scale, align_corners) * pad > (
        _KLX_AXIS_TABLE_MAX_ELEMS
    ):
        return None
    shift = 0.0 if align_corners else 0.5
    s32 = _klx_f32(float(scale))
    limit = size_in - 1
    taps_all = []
    zero_any = False
    for i in range(size_in):
        taps = []
        for o in _klx_axis_candidate_range(i, size_in, size_out, scale, shift):
            tap = _klx_axis_output_tap(o, i, limit, s32, align_corners)
            if tap is None:
                continue
            w, merged_z = tap
            if merged_z:
                zero_any = True
            taps.append((o, w, 1 if merged_z else 0))
        taps_all.append(taps)
    kmax = max(1, max(len(t) for t in taps_all))
    n = kmax * pad
    if n > _KLX_AXIS_TABLE_MAX_ELEMS:
        return None
    idx_rows = []
    w_rows = []
    z_rows = []
    for k in range(kmax):
        idx_row = [-1] * pad
        w_row = [0.0] * pad
        z_row = [0] * pad
        for i, taps in enumerate(taps_all):
            if k < len(taps):
                o, ww, zz = taps[k]
                idx_row[i] = o
                w_row[i] = ww
                z_row[i] = zz
        idx_rows.extend(idx_row)
        w_rows.extend(w_row)
        z_rows.extend(z_row)
    idx = torch.tensor(idx_rows, dtype=torch.int32, device=device).view(kmax, pad)
    w = torch.tensor(w_rows, dtype=torch.float32, device=device).view(kmax, pad)
    z = torch.tensor(z_rows, dtype=torch.int32, device=device).view(kmax, pad)
    result = (idx, w, z, kmax, pad, zero_any, n)
    _klx_axis_table_cache_put(key, result, n)
    return result


@triton.jit
def _klx_nonfinite(v):
    bits = v.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    return (bits & 0x7F800000) == 0x7F800000


@libentry()
@triton.jit
def _klx_bilinear_axis_v_kernel(
    Src,
    Dst,
    IdxTab,
    WTab,
    ZTab,
    TOTAL: tl.constexpr,
    IH: tl.constexpr,
    WIDTH: tl.constexpr,
    OH: tl.constexpr,
    K: tl.constexpr,
    PAD: tl.constexpr,
    HAS_ZT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // WIDTH
        x = offc - row * WIDTH
        y = row % IH
        plane = row // IH
        base = plane * (OH * WIDTH) + x
        acc = tl.zeros((BLOCK,), tl.float32)
        for k in tl.static_range(K):
            pos = k * PAD + y
            oy = tl.load(IdxTab + pos)
            w = tl.load(WTab + pos)
            oy_safe = tl.maximum(oy, 0)
            act = valid & (oy >= 0)
            val = tl.load(Src + base + oy_safe * WIDTH).to(tl.float32)
            contrib = w * val
            if HAS_ZT:
                z = tl.load(ZTab + pos)
                contrib = tl.where(
                    (z != 0) & _klx_nonfinite(val), float("nan"), contrib
                )
            acc += tl.where(act, contrib, 0.0)
        tl.store(Dst + off, acc, valid)


@libentry()
@triton.jit
def _klx_bilinear_axis_h_kernel(
    Src,
    Dst,
    IdxTab,
    WTab,
    ZTab,
    TOTAL: tl.constexpr,
    IW: tl.constexpr,
    OW: tl.constexpr,
    K: tl.constexpr,
    PAD: tl.constexpr,
    HAS_ZT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // IW
        x = offc - row * IW
        base = row * OW
        acc = tl.zeros((BLOCK,), tl.float32)
        for k in tl.static_range(K):
            pos = k * PAD + x
            ox = tl.load(IdxTab + pos)
            w = tl.load(WTab + pos)
            ox_safe = tl.maximum(ox, 0)
            act = valid & (ox >= 0)
            val = tl.load(Src + base + ox_safe).to(tl.float32)
            contrib = w * val
            if HAS_ZT:
                z = tl.load(ZTab + pos)
                contrib = tl.where(
                    (z != 0) & _klx_nonfinite(val), float("nan"), contrib
                )
            acc += tl.where(act, contrib, 0.0)
        tl.store(Dst + off, acc, valid)


@libentry()
@triton.jit
def _klx_bilinear_2x_up_v_kernel(
    Src,
    Dst,
    TOTAL: tl.constexpr,
    IH: tl.constexpr,
    OW: tl.constexpr,
    OH: tl.constexpr,
    YT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // OW
        x = offc - row * OW
        y = row % IH
        plane = row // IH
        base = 2 * row * OW + x
        top = y == 0
        bot = y == IH - 1
        p0 = base - tl.where(top, 0, OW)
        p3 = base + tl.where(bot, 0, 2 * OW)
        a0 = tl.where(top, 0.0, tl.load(Src + p0).to(tl.float32))
        a1 = tl.load(Src + base).to(tl.float32)
        a2 = tl.load(Src + base + OW).to(tl.float32)
        a3 = tl.where(bot, 0.0, tl.load(Src + p3).to(tl.float32))
        w1 = tl.where(top, 1.0, 0.75)
        w2 = tl.where(bot, 1.0, 0.75)
        acc = w1 * a1 + w2 * a2 + 0.25 * a0 + 0.25 * a3
        fix = tl.load(Src + plane * (OH * OW) + x).to(tl.float32)
        acc = tl.where((y == YT) & _klx_nonfinite(fix), float("nan"), acc)
        tl.store(Dst + off, acc, valid)


@libentry()
@triton.jit
def _klx_bilinear_2x_up_h_kernel(
    Src,
    Dst,
    TOTAL: tl.constexpr,
    IW: tl.constexpr,
    OW: tl.constexpr,
    XT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        x = offc % IW
        left = x == 0
        right = x == IW - 1
        base = 2 * offc
        p0 = base - tl.where(left, 0, 1)
        p3 = base + tl.where(right, 0, 2)
        a0 = tl.where(left, 0.0, tl.load(Src + p0))
        a1 = tl.load(Src + base)
        a2 = tl.load(Src + base + 1)
        a3 = tl.where(right, 0.0, tl.load(Src + p3))
        w1 = tl.where(left, 1.0, 0.75)
        w2 = tl.where(right, 1.0, 0.75)
        acc = w1 * a1 + w2 * a2 + 0.25 * a0 + 0.25 * a3
        fix = tl.load(Src + base - 2 * x)
        acc = tl.where(
            (x == XT) & _klx_nonfinite(fix),
            float("nan"),
            acc.to(tl.float32),
        )
        tl.store(Dst + off, acc, valid)


@libentry()
@triton.jit
def _klx_bilinear_down2_kernel(
    Src,
    Dst,
    TOTAL: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // IW
        x = offc - row * IW
        y = row % IH
        plane = row // IH
        sy = plane * (OH * OW) + (y >> 1) * OW + (x >> 1)
        value = tl.load(Src + sy).to(tl.float32) * 0.25
        tl.store(Dst + off, value, valid)


@libentry()
@triton.jit
def _klx_lean_h_kernel(
    Src,
    Dst,
    PLANES: tl.constexpr,
    ROWS: tl.constexpr,
    IW: tl.constexpr,
    OW: tl.constexpr,
    SCALE: tl.constexpr,
    INV_SCALE: tl.constexpr,
    ALIGN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    TOTAL: tl.constexpr = PLANES * ROWS * IW
    LIMIT: tl.constexpr = IW - 1
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // IW
        x = offc - row * IW
        plane = row // ROWS
        rr = row - plane * ROWS
        srcbase = (plane * ROWS + rr) * OW
        idx = x
        idx_f = idx.to(tl.float32)
        if SCALE == 0.0 or IW == 1:
            start = tl.zeros((BLOCK,), tl.int32)
        elif ALIGN:
            b = (idx_f - 1.0) * INV_SCALE
            fl = tl.floor(b)
            start = tl.where(idx > 0, fl + (b > fl).to(tl.int32), 0).to(tl.int32)
        else:
            b = (idx_f - 0.5) * INV_SCALE - 0.5
            fl = tl.floor(b)
            start = tl.where(idx <= 1, 0, fl + (b > fl).to(tl.int32)).to(tl.int32)
        res = tl.zeros((BLOCK,), tl.float32)
        for delta in tl.static_range(K):
            output = start + delta
            out_f = output.to(tl.float32)
            if ALIGN:
                real = out_f * SCALE
            else:
                raw = (out_f + 0.5) * SCALE - 0.5
                real = tl.where(raw > 0.0, raw, 0.0)
            lower = tl.minimum(real, LIMIT * 1.0).to(tl.int32)
            upper = tl.where(lower < LIMIT, lower + 1, LIMIT)
            frac = tl.minimum(real - lower.to(tl.float32), 1.0)
            m0 = idx == lower
            m1 = idx == upper
            active = valid & (output < OW) & (m0 | m1)
            val = tl.load(Src + srcbase + output, active, other=0.0).to(tl.float32)
            contrib = tl.where(m0, (1.0 - frac) * val, 0.0) + tl.where(
                m1, frac * val, 0.0
            )
            res += tl.where(active, contrib, 0.0)
        tl.store(Dst + off, res, valid)


@libentry()
@triton.jit
def _klx_lean_v_kernel(
    Src,
    Dst,
    PLANES: tl.constexpr,
    OH: tl.constexpr,
    WIDTH: tl.constexpr,
    IH: tl.constexpr,
    SCALE: tl.constexpr,
    INV_SCALE: tl.constexpr,
    ALIGN: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    TOTAL: tl.constexpr = PLANES * IH * WIDTH
    LIMIT: tl.constexpr = IH - 1
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // WIDTH
        x = offc - row * WIDTH
        plane = row // IH
        y = row - plane * IH
        srcbase = plane * OH * WIDTH + x
        idx = y
        idx_f = idx.to(tl.float32)
        if SCALE == 0.0 or IH == 1:
            start = tl.zeros((BLOCK,), tl.int32)
        elif ALIGN:
            b = (idx_f - 1.0) * INV_SCALE
            fl = tl.floor(b)
            start = tl.where(idx > 0, fl + (b > fl).to(tl.int32), 0).to(tl.int32)
        else:
            b = (idx_f - 0.5) * INV_SCALE - 0.5
            fl = tl.floor(b)
            start = tl.where(idx <= 1, 0, fl + (b > fl).to(tl.int32)).to(tl.int32)
        res = tl.zeros((BLOCK,), tl.float32)
        for delta in tl.static_range(K):
            output = start + delta
            out_f = output.to(tl.float32)
            if ALIGN:
                real = out_f * SCALE
            else:
                raw = (out_f + 0.5) * SCALE - 0.5
                real = tl.where(raw > 0.0, raw, 0.0)
            lower = tl.minimum(real, LIMIT * 1.0).to(tl.int32)
            upper = tl.where(lower < LIMIT, lower + 1, LIMIT)
            frac = tl.minimum(real - lower.to(tl.float32), 1.0)
            m0 = idx == lower
            m1 = idx == upper
            active = valid & (output < OH) & (m0 | m1)
            val = tl.load(Src + srcbase + output * WIDTH, active, other=0.0).to(
                tl.float32
            )
            contrib = tl.where(m0, (1.0 - frac) * val, 0.0) + tl.where(
                m1, frac * val, 0.0
            )
            res += tl.where(active, contrib, 0.0)
        tl.store(Dst + off, res, valid)


@libentry()
@triton.jit
def _klx_disjoint_gather_kernel(
    GradOutput,
    GradInput,
    TOTAL: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    INV_SH: tl.constexpr,
    INV_SW: tl.constexpr,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        row = offc // IW
        x = offc - row * IW
        y = row % IH
        plane = row // IH
        yf = y.to(tl.float32)
        xf = x.to(tl.float32)
        if ALIGN_CORNERS:
            lo_y = (yf - 1.0) * INV_SH
            lo_x = (xf - 1.0) * INV_SW
        else:
            lo_y = (yf - 0.5) * INV_SH - 0.5
            lo_x = (xf - 0.5) * INV_SW - 0.5
        fly = tl.floor(lo_y)
        flx = tl.floor(lo_x)
        oy = (fly + (lo_y > fly).to(tl.int32)).to(tl.int32)
        ox = (flx + (lo_x > flx).to(tl.int32)).to(tl.int32)
        oy = tl.maximum(oy, 0)
        oy_ok = oy < OH
        ox = tl.maximum(ox, 0)
        ox_ok = ox < OW
        oy_safe = tl.where(oy_ok, oy, 0)
        ox_safe = tl.where(ox_ok, ox, 0)
        oy_f = oy_safe.to(tl.float32)
        ox_f = ox_safe.to(tl.float32)
        if ALIGN_CORNERS:
            ry = oy_f * SH
            rx = ox_f * SW
        else:
            ry = tl.maximum((oy_f + 0.5) * SH - 0.5, 0.0)
            rx = tl.maximum((ox_f + 0.5) * SW - 0.5, 0.0)
        y0 = ry.to(tl.int32)
        x0 = rx.to(tl.int32)
        y1 = tl.where(y0 < IH - 1, y0 + 1, IH - 1)
        x1 = tl.where(x0 < IW - 1, x0 + 1, IW - 1)
        hy = ry - y0.to(tl.float32)
        wx = rx - x0.to(tl.float32)
        my0 = (y == y0) & oy_ok
        my1 = (y == y1) & oy_ok
        mx0 = (x == x0) & ox_ok
        mx1 = (x == x1) & ox_ok
        my = my0 | my1
        mx = mx0 | mx1
        val = tl.load(GradOutput + plane * (OH * OW) + oy_safe * OW + ox_safe).to(
            tl.float32
        )
        inner = tl.where(mx0, (1.0 - wx) * val, 0.0) + tl.where(mx1, wx * val, 0.0)
        contrib = tl.where(my0, (1.0 - hy) * inner, 0.0) + tl.where(
            my1, hy * inner, 0.0
        )
        active = valid & my & mx
        tl.store(GradInput + off, tl.where(active, contrib, 0.0), valid)


@libentry()
@triton.jit
def _klx_bilinear_disjoint_scatter_kernel(
    GradOutput,
    GradInput,
    TOTAL: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    progs = tl.num_programs(0)
    for tile in range(tl.cdiv(TOTAL, progs * BLOCK)):
        off = (tl.program_id(0) + tile * progs) * BLOCK + tl.arange(0, BLOCK)
        valid = off < TOTAL
        offc = tl.where(valid, off, 0)
        ox = offc % OW
        row = offc // OW
        oy = row % OH
        plane = row // OH
        scale_h = tl.full((), SH, tl.float32)
        scale_w = tl.full((), SW, tl.float32)
        if ALIGN_CORNERS:
            ry = oy.to(tl.float32) * scale_h
            rx = ox.to(tl.float32) * scale_w
        else:
            ry = tl.maximum((oy.to(tl.float32) + 0.5) * scale_h - 0.5, 0.0)
            rx = tl.maximum((ox.to(tl.float32) + 0.5) * scale_w - 0.5, 0.0)
        y0 = tl.minimum(ry.to(tl.int32), IH - 1)
        x0 = tl.minimum(rx.to(tl.int32), IW - 1)
        y1 = tl.minimum(y0 + 1, IH - 1)
        x1 = tl.minimum(x0 + 1, IW - 1)
        hy1 = ry - y0.to(tl.float32)
        wx1 = rx - x0.to(tl.float32)
        hy0 = tl.where(y1 == y0, 1.0, 1.0 - hy1)
        wx0 = tl.where(x1 == x0, 1.0, 1.0 - wx1)
        value = tl.load(GradOutput + offc).to(tl.float32)
        zero_duplicate = ((y0 == y1) & ((hy1 == 0.0) | (hy1 == 1.0))) | (
            (x0 == x1) & ((wx1 == 0.0) | (wx1 == 1.0))
        )
        value = tl.where(zero_duplicate & _klx_nonfinite(value), float("nan"), value)
        base = plane * (IH * IW)
        d0 = base + y0 * IW + x0
        d1 = base + y0 * IW + x1
        d2 = base + y1 * IW + x0
        d3 = base + y1 * IW + x1
        v0 = (hy0 * wx0) * value
        v1 = tl.where(x1 == x0, v0, (hy0 * wx1) * value)
        v2 = tl.where(y1 == y0, v0, (hy1 * wx0) * value)
        v3 = tl.where(
            y1 == y0,
            v1,
            tl.where(x1 == x0, v2, (hy1 * wx1) * value),
        )
        tl.store(GradInput + d0, v0, valid)
        tl.store(GradInput + d1, v1, valid)
        tl.store(GradInput + d2, v2, valid)
        tl.store(GradInput + d3, v3, valid)


def _klx_bilinear_fast(
    grad_output,
    grad_input,
    n,
    c,
    ih,
    iw,
    oh,
    ow,
    align_corners,
    sh,
    sw,
    copy,
    last_h,
    last_w,
):
    if copy:
        return False
    max_dim = max(ih, iw, oh, ow)
    if max(ih * iw * n * c, oh * ow * n * c, oh * iw * n * c) + 1024 >= 2**31:
        return False
    if max_dim > 2**20:
        return False
    device = grad_output.device
    planes = n * c
    g = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    out = (
        grad_input
        if grad_input.is_contiguous()
        else torch.empty(
            (n, c, ih, iw), dtype=grad_input.dtype, device=grad_input.device
        )
    )
    block = 1024

    def grid(total):
        return max(1, min(triton.cdiv(total, block), 128))

    exact_down = not align_corners and sh == sw == 2.0 and ih == 2 * oh and iw == 2 * ow
    exact_up = not align_corners and sh == sw == 0.5 and oh == 2 * ih and ow == 2 * iw
    if exact_up:
        temp = torch.empty((planes, ih, ow), dtype=torch.float32, device=device)
        total_v = planes * ih * ow
        p = grid(total_v)
        _klx_bilinear_2x_up_v_kernel[(p,)](
            g,
            temp,
            total_v,
            ih,
            ow,
            oh,
            1 if ih > 1 else 0,
            block,
            enable_fp_fusion=False,
        )
        total_out = planes * ih * iw
        p = grid(total_out)
        _klx_bilinear_2x_up_h_kernel[(p,)](
            temp,
            out,
            total_out,
            iw,
            ow,
            1 if iw > 1 else 0,
            block,
            enable_fp_fusion=False,
        )
    elif exact_down:
        total = planes * ih * iw
        p = grid(total)
        _klx_bilinear_down2_kernel[(p,)](
            g, out, total, ih, iw, oh, ow, block, enable_fp_fusion=False
        )
    else:
        eps = 2.0**-23
        disjoint = (
            ((oh == 1) or (sh >= 2.0))
            and ((ow == 1) or (sw >= 2.0))
            and last_h < ih
            and last_w < iw
        )
        disjoint = disjoint and all(
            size == 1 or scale == 2.0 or scale - 2.0 >= 8 * eps * max(1.0, last)
            for size, scale, last in ((oh, sh, last_h), (ow, sw, last_w))
        )
        if (
            disjoint
            and sh > 0.0
            and sw > 0.0
            and (planes * ih * iw <= 16 * planes * oh * ow)
        ):
            total = planes * ih * iw
            p = grid(total)
            _klx_disjoint_gather_kernel[(p,)](
                g,
                out,
                total,
                ih,
                iw,
                oh,
                ow,
                sh,
                sw,
                1.0 / sh,
                1.0 / sw,
                align_corners,
                block,
                enable_fp_fusion=False,
            )
        elif disjoint:
            out.zero_()
            total = planes * oh * ow
            p = grid(total)
            _klx_bilinear_disjoint_scatter_kernel[(p,)](
                g,
                out,
                total,
                ih,
                iw,
                oh,
                ow,
                sh,
                sw,
                align_corners,
                block,
                enable_fp_fusion=False,
            )
        else:
            use_lean = (sh == 0.0 or 0.0 < sh <= 1.0) and (sw == 0.0 or 0.0 < sw <= 1.0)
            if use_lean:
                kh = _klx_axis_tap_count(ih, oh, sh, align_corners)
                kw = _klx_axis_tap_count(iw, ow, sw, align_corners)
            else:
                kh = kw = 0
            if use_lean and max(kh, kw) <= 16:
                lanes_final = planes * ih * iw
                inv_sh = 1.0 / sh if sh != 0.0 else 0.0
                inv_sw = 1.0 / sw if sw != 0.0 else 0.0
                cost_h = planes * oh * iw * kw + lanes_final * kh
                cost_v = planes * ih * ow * kh + lanes_final * kw
                if cost_h <= cost_v:
                    temp = torch.empty(
                        (planes, oh, iw), dtype=torch.float32, device=device
                    )
                    p = grid(planes * oh * iw)
                    _klx_lean_h_kernel[(p,)](
                        g,
                        temp,
                        planes,
                        oh,
                        iw,
                        ow,
                        sw,
                        inv_sw,
                        align_corners,
                        kw,
                        block,
                        enable_fp_fusion=False,
                    )
                    p = grid(lanes_final)
                    _klx_lean_v_kernel[(p,)](
                        temp,
                        out,
                        planes,
                        oh,
                        iw,
                        ih,
                        sh,
                        inv_sh,
                        align_corners,
                        kh,
                        block,
                        enable_fp_fusion=False,
                    )
                else:
                    temp = torch.empty(
                        (planes, ih, ow), dtype=torch.float32, device=device
                    )
                    p = grid(planes * ih * ow)
                    _klx_lean_v_kernel[(p,)](
                        g,
                        temp,
                        planes,
                        oh,
                        ow,
                        ih,
                        sh,
                        inv_sh,
                        align_corners,
                        kh,
                        block,
                        enable_fp_fusion=False,
                    )
                    p = grid(lanes_final)
                    _klx_lean_h_kernel[(p,)](
                        temp,
                        out,
                        planes,
                        ih,
                        iw,
                        ow,
                        sw,
                        inv_sw,
                        align_corners,
                        kw,
                        block,
                        enable_fp_fusion=False,
                    )
                if out is not grad_input:
                    grad_input.copy_(out)
                return True
            pad_y = max(1, triton.next_power_of_2(ih))
            pad_x = max(1, triton.next_power_of_2(iw))
            ky = _klx_axis_tap_count(ih, oh, sh, align_corners)
            kx = _klx_axis_tap_count(iw, ow, sw, align_corners)
            if (
                ky * pad_y > _KLX_AXIS_TABLE_MAX_ELEMS
                or kx * pad_x > _KLX_AXIS_TABLE_MAX_ELEMS
            ):
                return False
            idx_y, w_y, z_y, ky, pady, zt_y, ny = _klx_axis_table(
                ih, oh, sh, align_corners, device
            )
            if idx_y is None:
                return False
            idx_x, w_x, z_x, kx, padx, zt_x, nx = _klx_axis_table(
                iw, ow, sw, align_corners, device
            )
            if idx_x is None:
                return False
            if ny > _KLX_AXIS_TABLE_MAX_ELEMS or nx > _KLX_AXIS_TABLE_MAX_ELEMS:
                return False
            lanes_final = planes * ih * iw
            cost_h = planes * oh * iw * kx + lanes_final * ky
            cost_v = planes * ih * ow * ky + lanes_final * kx
            if cost_h <= cost_v:
                temp = torch.empty((planes, oh, iw), dtype=torch.float32, device=device)
                total = planes * oh * iw
                p = grid(total)
                _klx_bilinear_axis_h_kernel[(p,)](
                    g,
                    temp,
                    idx_x,
                    w_x,
                    z_x,
                    total,
                    iw,
                    ow,
                    kx,
                    padx,
                    zt_x,
                    block,
                    enable_fp_fusion=False,
                )
                p = grid(lanes_final)
                _klx_bilinear_axis_v_kernel[(p,)](
                    temp,
                    out,
                    idx_y,
                    w_y,
                    z_y,
                    lanes_final,
                    ih,
                    iw,
                    oh,
                    ky,
                    pady,
                    zt_y,
                    block,
                    enable_fp_fusion=False,
                )
            else:
                temp = torch.empty((planes, ih, ow), dtype=torch.float32, device=device)
                total = planes * ih * ow
                p = grid(total)
                _klx_bilinear_axis_v_kernel[(p,)](
                    g,
                    temp,
                    idx_y,
                    w_y,
                    z_y,
                    total,
                    ih,
                    ow,
                    oh,
                    ky,
                    pady,
                    zt_y,
                    block,
                    enable_fp_fusion=False,
                )
                p = grid(lanes_final)
                _klx_bilinear_axis_h_kernel[(p,)](
                    temp,
                    out,
                    idx_x,
                    w_x,
                    z_x,
                    lanes_final,
                    iw,
                    ow,
                    kx,
                    padx,
                    zt_x,
                    block,
                    enable_fp_fusion=False,
                )
    if out is not grad_input:
        grad_input.copy_(out)
    return True


def upsample_bilinear2d_backward(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h=None,
    scales_w=None,
    *,
    grad_input=None,
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_BILINEAR2D_BACKWARD")
    original_grad_input = grad_input
    if len(output_size) != 2 or len(input_size) != 4:
        raise RuntimeError(
            "output_size must have 2 elements and input_size must have 4 elements"
        )
    n, c, ih, iw = input_size
    oh, ow = output_size
    if min(ih, iw, oh, ow) <= 0 or n < 0 or c < 0:
        raise RuntimeError("input and output spatial sizes must be greater than 0")
    if grad_output.ndim != 4:
        raise RuntimeError("Expected grad_output to be a tensor of dimension 4")
    if tuple(grad_output.shape) != (n, c, oh, ow):
        raise RuntimeError("Expected grad_output to have the same shape as output")
    if any(scale is not None and not scale > 0 for scale in (scales_h, scales_w)):
        raise RuntimeError("scales_h and scales_w must be greater than 0")
    if grad_output.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(
            "upsample_bilinear2d_backward requires a floating point dtype"
        )

    if grad_input is None:
        if grad_output.is_contiguous(memory_format=torch.channels_last):
            grad_input = torch.empty_strided(
                input_size,
                (c * ih * iw, 1, c * iw, c),
                dtype=grad_output.dtype,
                device=grad_output.device,
            )
        else:
            grad_input = torch.empty(
                input_size, dtype=grad_output.dtype, device=grad_output.device
            )
    else:
        if grad_input.dtype != grad_output.dtype:
            raise RuntimeError(
                "Expected grad_input to have the same dtype as grad_output"
            )
        if grad_input.device != grad_output.device:
            raise RuntimeError("Expected all tensors to be on the same device")
        if tuple(grad_input.shape) != tuple(input_size):
            if grad_input.numel() != 0:
                warnings.warn(
                    "An output with one or more elements was resized because its shape did not match input_size",
                    UserWarning,
                    stacklevel=2,
                )
            grad_input.resize_(input_size)
    if n == 0 or c == 0:
        return grad_input

    def _fallback():
        return _generic_upsample_bilinear2d_backward(
            grad_output,
            output_size,
            input_size,
            align_corners,
            scales_h,
            scales_w,
            grad_input=original_grad_input,
        )

    if grad_output.dtype == torch.float64:
        return _fallback()

    copy = ih == oh and iw == ow
    if align_corners:
        sh = (ih - 1) / (oh - 1) if oh > 1 else 0.0
        sw = (iw - 1) / (ow - 1) if ow > 1 else 0.0
    else:
        sh = 1.0 / scales_h if scales_h is not None else ih / oh
        sw = 1.0 / scales_w if scales_w is not None else iw / ow
    if not align_corners:
        if (oh - 0.5) * sh <= 0.25:
            sh = 0.0
        if (ow - 0.5) * sw <= 0.25:
            sw = 0.0
    last_h = (oh - 1) * sh if align_corners else (oh - 0.5) * sh - 0.5
    last_w = (ow - 1) * sw if align_corners else (ow - 0.5) * sw - 0.5

    with torch_device_fn.device(grad_output.device):
        gs = grad_output.stride()
        ks = grad_input.stride()
        klx_block = 1024
        klx_largest = max(
            (n - 1) * gs[0] + (c - 1) * gs[1] + (oh - 1) * gs[2] + (ow - 1) * gs[3],
            (n - 1) * ks[0] + (c - 1) * ks[1] + (ih - 1) * ks[2] + (iw - 1) * ks[3],
        )
        klx_index64 = (
            max(
                n * c * ih * iw,
                n * c * oh * ow,
                n * c * oh * iw,
                klx_largest,
            )
            + klx_block
            >= 2**31
        )
        if copy:
            dense = (
                n * c * ih * iw <= 2**31
                and klx_largest + 1 == n * c * ih * iw
                and gs == ks
                and (
                    grad_output.is_contiguous()
                    or grad_output.is_contiguous(memory_format=torch.channels_last)
                )
            )
            if dense:
                total = n * c * ih * iw
                programs = min(triton.cdiv(total, klx_block), 64)
                _klx_bilinear_backward_copy_kernel[(programs,)](
                    grad_output,
                    grad_input,
                    total,
                    klx_block,
                    programs,
                    enable_fp_fusion=False,
                )
            else:
                _bilinear_backward_fill_or_copy(grad_output, grad_input, False)
            return grad_input
        if not klx_index64 and _klx_bilinear_fast(
            grad_output,
            grad_input,
            n,
            c,
            ih,
            iw,
            oh,
            ow,
            align_corners,
            sh,
            sw,
            copy,
            last_h,
            last_w,
        ):
            return grad_input
        if sh > 0 and sw > 0 and not klx_index64:
            # Unclamped inverse window: each input index owns every output
            # whose source coordinate lands in [i - 1, i + 1); the last
            # index also absorbs the clamped tail.
            klx_kh = _klx_bilinear_window(ih, oh, sh, align_corners)
            klx_kw = _klx_bilinear_window(iw, ow, sw, align_corners)
            if max(klx_kh, klx_kw) <= 32:
                temporary = torch.empty(
                    (n, c, oh, iw),
                    dtype=torch.float32,
                    device=grad_output.device,
                )
                programs = min(triton.cdiv(n * c * oh * iw, klx_block), 64)
                _klx_bilinear_backward_axis_kernel[(programs,)](
                    grad_output,
                    temporary,
                    n,
                    c,
                    oh,
                    iw,
                    iw,
                    ow,
                    *gs,
                    *temporary.stride(),
                    True,
                    sw,
                    align_corners,
                    klx_kw,
                    klx_block,
                    programs,
                    enable_fp_fusion=False,
                )
                programs = min(triton.cdiv(n * c * ih * iw, klx_block), 64)
                _klx_bilinear_backward_axis_kernel[(programs,)](
                    temporary,
                    grad_input,
                    n,
                    c,
                    ih,
                    iw,
                    ih,
                    oh,
                    *temporary.stride(),
                    *ks,
                    False,
                    sh,
                    align_corners,
                    klx_kh,
                    klx_block,
                    programs,
                    enable_fp_fusion=False,
                )
                return grad_input
    return _fallback()


def upsample_bilinear2d_backward_grad_input(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h=None,
    scales_w=None,
    *,
    grad_input,
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_BILINEAR2D_BACKWARD_GRAD_INPUT")
    return upsample_bilinear2d_backward(
        grad_output,
        output_size,
        input_size,
        align_corners,
        scales_h,
        scales_w,
        grad_input=grad_input,
    )
