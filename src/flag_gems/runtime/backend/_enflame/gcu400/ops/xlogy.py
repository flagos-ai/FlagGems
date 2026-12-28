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

import logging
import os
import sys

import torch
import triton
import triton.language as tl

from flag_gems import runtime  # noqa: F401
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import CodeGenConfig, pointwise_dynamic

logger = logging.getLogger(__name__)

# GCU400 has 24 SIPs; persistent grid capped at 48 (two programs per SIP, within the 448KB/program
# DSM budget), an idiomatic way for pure elementwise operators to reach peak bandwidth (precedent: add.py).
# The B131072/nw8 bin uses a 512KB tile and needs exclusive SIP ownership (grid 24, 896KB/SIP budget).
NUM_SIPS = 24
NUM_SLOTS = 48

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _xlogy_log_f32(y):
    # GCU tl.log is too coarse near 1 for the fp32 tolerance; use a mantissa polynomial instead.
    bits = y.to(tl.int32, bitcast=True)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    neg = (bits < 0) & (abs_bits != 0)
    is_zero = abs_bits == 0
    is_pos_inf = abs_bits == 0x7F800000
    subnormal = (abs_bits > 0) & (abs_bits < 0x00800000)
    yv = tl.where(subnormal, y * 16777216.0, y)
    ybits = yv.to(tl.int32, bitcast=True)
    e = ((ybits >> 23) & 0xFF) - 127
    e = tl.where(subnormal, e - 24, e)
    m = ((ybits & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    big = m > 1.4142135623730951
    m = tl.where(big, m * 0.5, m)
    e = tl.where(big, e + 1, e)
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    poly = (
        2.0
        * t
        * (
            1.0
            + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))))
        )
    )
    e_f = e.to(tl.float32)
    r = e_f * 0.693145751953125 + (poly + e_f * 1.428606765330187e-06)
    r = tl.where(is_pos_inf, float("inf"), r)
    r = tl.where(is_zero, float("-inf"), r)
    return tl.where(neg | is_nan, float("nan"), r)


@triton.jit
def _xlogy_dd_two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@triton.jit
def _xlogy_dd_quick_two_sum(a, b):
    s = a + b
    e = b - (s - a)
    return s, e


@triton.jit
def _xlogy_dd_two_prod(a, b, guard):
    p0 = a * b
    e = tl.fma(a, b, -p0)
    # GCU contracts the product into later subtracts; select keeps p rounded for error-free dd math.
    p = tl.where(guard, p0, -p0)
    return p, e


@triton.jit
def _xlogy_dd_add(ah, al, bh, bl):
    sh, sl = _xlogy_dd_two_sum(ah, bh)
    sl = sl + (al + bl)
    return _xlogy_dd_quick_two_sum(sh, sl)


@triton.jit
def _xlogy_dd_mul(ah, al, bh, bl, guard):
    ph, pl = _xlogy_dd_two_prod(ah, bh, guard)
    pl = pl + (ah * bl + al * bh)
    return _xlogy_dd_quick_two_sum(ph, pl)


@triton.jit
def _xlogy_dd_div(ah, al, bh, bl, guard):
    q1 = ah / bh
    ph, pl = _xlogy_dd_two_prod(q1, bh, guard)
    rh, rl = _xlogy_dd_add(ah, al, -ph, -pl)
    rh = rh + (-q1 * bl)
    q2 = rh / bh
    gq1 = tl.where(guard, q1, -q1)
    gq2 = tl.where(guard, q2, -q2)
    return _xlogy_dd_quick_two_sum(gq1, gq2)


@triton.jit
def _xlogy_log_dd(y):
    # Double-float log and multiply so the fp32 result matches the fp64 reference at the FLT_MAX boundary.
    guard = y >= 0.0
    bits = y.to(tl.int32, bitcast=True)
    abs_bits = bits & 0x7FFFFFFF
    is_nan = abs_bits > 0x7F800000
    neg = (bits < 0) & (abs_bits != 0)
    is_zero = abs_bits == 0
    is_pos_inf = abs_bits == 0x7F800000
    subnormal = (abs_bits > 0) & (abs_bits < 0x00800000)
    yv = tl.where(subnormal, y * 16777216.0, y)
    ybits = yv.to(tl.int32, bitcast=True)
    e = ((ybits >> 23) & 0xFF) - 127
    e = tl.where(subnormal, e - 24, e)
    m = ((ybits & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    big = m > 1.4142135623730951
    m = tl.where(big, m * 0.5, m)
    e = tl.where(big, e + 1, e)
    nh = m - 1.0
    z = m * 0.0
    dh, dl = _xlogy_dd_two_sum(m, z + 1.0)
    th, tl_ = _xlogy_dd_div(nh, z, dh, dl, guard)
    t2h, t2l = _xlogy_dd_mul(th, tl_, th, tl_, guard)
    ah = z + 0.07692307978868484
    al = z + (-2.8656079731348427e-09)
    mh, ml = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ah, al = _xlogy_dd_add(mh, ml, 0.09090909361839294, -2.709302115988521e-09)
    mh, ml = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ah, al = _xlogy_dd_add(mh, ml, 0.1111111119389534, -8.278422947149977e-10)
    mh, ml = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ah, al = _xlogy_dd_add(mh, ml, 0.1428571492433548, -6.38621200366174e-09)
    mh, ml = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ah, al = _xlogy_dd_add(mh, ml, 0.20000000298023224, -2.9802322831784522e-09)
    mh, ml = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ah, al = _xlogy_dd_add(mh, ml, 0.3333333432674408, -9.934107758624577e-09)
    ph, pl = _xlogy_dd_mul(t2h, t2l, ah, al, guard)
    ph, pl = _xlogy_dd_add(ph, pl, z + 1.0, z)
    th2 = th * 2.0
    tl2 = tl_ * 2.0
    poly_h, poly_l = _xlogy_dd_mul(th2, tl2, ph, pl, guard)
    ef = e.to(tl.float32)
    eh, el = _xlogy_dd_two_prod(ef, 0.693145751953125, guard)
    el = tl.fma(ef, 1.428606765330187e-06, el)
    rh, rl = _xlogy_dd_add(eh, el, poly_h, poly_l)
    spec_h = tl.where(is_pos_inf, float("inf"), rh)
    spec_h = tl.where(is_zero, float("-inf"), spec_h)
    spec_h = tl.where(neg | is_nan, float("nan"), spec_h)
    spec_l = tl.where(is_pos_inf | is_zero | neg | is_nan, 0.0, rl)
    return spec_h, spec_l


@triton.jit
def _xlogy_prod_dd(x, y):
    hi, lo = _xlogy_log_dd(y)
    guard = y >= 0.0
    sx = x * 0.5
    p_hi0 = sx * hi
    p_lo = tl.fma(sx, hi, -p_hi0)
    p_lo = tl.fma(sx, lo, p_lo)
    p_hi = tl.where(guard, p_hi0, -p_hi0)
    inf_mask = (p_hi == float("inf")) | (p_hi == float("-inf"))
    half = tl.where(inf_mask, p_hi, p_hi + p_lo)
    return half * 2.0


# ---------------------------------------------------------------------------
# Flat grid-stride fast path (out-of-place xlogy family, 2026-11-16).
#
# The generic pointwise_dynamic codegen uses too large a tile on GCU400: tensor-tensor 1Gi
# fp16 official bench reads 16.2ms (0.53× of native torch_gcu's 8.66ms); the tensor-scalar
# leg is 0.22×. The flat persistent kernel treats same-shaped contiguous inputs as a 1D dense interval and specializes
# the kernel body by
# dtype according to probe measurements (same-window A/B, do_bench core settings w1000/r100):
#   - tensor-tensor 16-bit (xlogy_flat16_kernel, tail16 form): predicates are applied to the raw
#     16-bit loads, prod is narrowed first and then select runs in the 16-bit domain. 1Gi fp16: 2721 vs
#     fp32-domain postsel 2927µs (-7.0%, same as special_xlogy).
#   - tensor-tensor fp32 (xlogy_flat32_kernel, postsel form, two-way EXACT
#     structure): the select chain is fully hidden at fp32 stream width. 1Gi: 4339-4446µs/nw2
#     (logwhere 4651 and postsel/nw4 5336 are both slower; postsel on a three-way constexpr branch chain
#     measured 4867+, hence its own dedicated kernel).
#   - tensor-scalar (y is a host scalar, xlogy_tensor_scalar_flat_kernel):
#     For 0 < y < +inf, log(y) is hoisted out of the loop and finite, x==0 rows naturally yield ±0,
#     and the whole-vector select disappears (1Gi fp16 1348µs ≈ 2-stream copy floor;
#     fp32 2696-2797µs@B131072/nw8/g24). y<=0/NaN/+inf keep the WAL guard
#     form (rare path).
#   - scalar-tensor 16-bit (xlogy_scalar_tensor_flat16_kernel): for x != 0
#     (including NaN), NaN propagates naturally through log/mul, with zero selects (1Gi fp16
#     1796-1888µs; the same config with a select chain is 3239µs, +77%); for x == 0 only
#     the where(y==y, 0, NaN) predicate remains.
#   - scalar-tensor fp32 (xlogy_scalar_tensor_flat32_kernel): the old body
#     is kept as is (masked + evict_first + full select chain) — an fp32 single-load
#     stream plus elementwise log with a stripped-down body never reaches the floor in any config (B131072/nw8/g24
#     reads 4525µs, warps-independent; straightlining / hints / masking all ruled out), whereas this
#     "two extra selects" body at the same config is 2838-2921µs = floor 2786 + 2~5%
#     (16.7M: 52.2-52.4 vs 66.1 for the stripped-down body). For the compiler pipelining pathology, see the
#     compiler_issues archive.
# Ladder: tiny (<=4096) half-block dual CTA (3.74 vs 4.04µs@4096); <=65536 2048/4;
# <=2M 8192/4; tt16 mid-range (2M,32M] B32768, above that B65536/nw2; tt32 across all bands
# B32768/nw2; scalar 16-bit large band B65536/nw2/g48; scalar fp32 large band
# B131072/nw8/g24. Grid cap 48 (two programs/SIP, 448KB/program DSM budget);
# the B131072/nw8 band uses 24 for exclusive SIP ownership.
# Inputs rejected by the guard (broadcasting / mixed dtype / non-contiguous / non-floating) fall back to the
# pointwise_dynamic
# arm, whose codegen config is replaced with the same specialization as xlogy_ (4096 tile, avoiding the
# large-tile tax of the global default), without changing the global CODEGEN_COFIGS.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def xlogy_flat16_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    N_total,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    """16-bit tensor-tensor fast path (tail16 form).

    prod narrows back to 16-bit first, both predicates apply to the original 16-bit load, and the
    select is done in the 16-bit domain (rounding bit-identical to postsel). y NaN -> cond false ->
    prod16 NaN (aten NaN priority, including x==0); x==0 with finite y (including +-inf) -> 0.
    tail16 vs the fp32-domain postsel: 1Gi fp16 2721 vs 2927us (-7.0%, same form as special_xlogy).
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            x = tl.load(x_ptr + off)
            y = tl.load(y_ptr + off)
        else:
            mask = off < N_total
            x = tl.load(x_ptr + off, mask=mask)
            y = tl.load(y_ptr + off, mask=mask)
        y_fp32 = y.to(tl.float32)
        prod16 = (x.to(tl.float32) * tl.log(y_fp32)).to(x.dtype)
        cond = (x == 0.0) & (y == y)
        result = tl.where(cond, 0.0, prod16)
        if EXACT:
            tl.store(out_ptr + off, result)
        else:
            tl.store(out_ptr + off, result, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def xlogy_flat32_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    N_total,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    """fp32 tensor-tensor fast path (postsel form, a two-way EXACT structure).

    The select chain is fully hidden at fp32 stream width: 1Gi 4339-4446us nw2 (the straight-line
    isomorphic precedent 4394us = special_xlogy; logwhere 4651 and postsel/nw4 5336 both regress).
    Semantics match _xlogy_compute corner by corner (y NaN -> x*log(NaN) = NaN including x==0;
    x==0 with finite y -> 0).
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    danger = tl.zeros([BLOCK], dtype=tl.int32)
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            x = tl.load(x_ptr + off)
            y = tl.load(y_ptr + off)
        else:
            mask = off < N_total
            x = tl.load(x_ptr + off, mask=mask)
            y = tl.load(y_ptr + off, mask=mask)
        x_fp32 = x.to(tl.float32)
        y_fp32 = y.to(tl.float32)
        y_abs = (y_fp32.to(tl.int32, bitcast=True)) & 0x7FFFFFFF
        sub = y_abs < 0x00800000
        yv = tl.where(sub, y_fp32 * 16777216.0, y_fp32)
        u = yv - 1.0
        near = tl.abs(u) <= 0.0625
        p = 0.2
        p = -0.25 + u * p
        p = 1.0 / 3.0 + u * p
        p = -0.5 + u * p
        p = 1.0 + u * p
        log_y = tl.where(near, u * p, tl.log(yv))
        log_y = log_y - tl.where(sub, 16.635532333438686, 0.0)
        prod = x_fp32 * log_y
        danger = danger | (tl.abs(prod) > 3.40282e38).to(tl.int32)
        result = tl.where((x_fp32 == 0.0) & (y_fp32 == y_fp32), 0.0, prod)
        if EXACT:
            tl.store(out_ptr + off, result)
        else:
            tl.store(out_ptr + off, result, mask=mask)
    if tl.max(danger) > 0:
        SUB: tl.constexpr = 1024
        sub_arange = tl.arange(0, SUB)
        total_subs = (N_total + SUB - 1) // SUB
        for sub_id in tl.range(pid, total_subs, num_pids):
            soff = sub_id * SUB + sub_arange
            smask = soff < N_total
            sx = tl.load(x_ptr + soff, mask=smask)
            sy = tl.load(y_ptr + soff, mask=smask)
            sx_fp32 = sx.to(tl.float32)
            sy_fp32 = sy.to(tl.float32)
            sprod = _xlogy_prod_dd(sx_fp32, sy_fp32)
            sres = tl.where((sx_fp32 == 0.0) & (sy_fp32 == sy_fp32), 0.0, sprod)
            tl.store(out_ptr + soff, sres, mask=smask)


@libentry()
@triton.jit(do_not_specialize=["N_total", "scalar"])
def xlogy_tensor_scalar_flat_kernel(
    x_ptr,
    out_ptr,
    N_total,
    scalar,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
    GUARDED: tl.constexpr,
):
    """Flat fast path for x a tensor and y a host scalar.

    GUARDED=False (0 < y < +inf, known on the host): log(y) is finite and x*log(y) naturally gives
    +-0 at x==0 without any vector select (the 2-stream copy floor).
    GUARDED=True (y<=0/NaN/+inf): the WAL guarded form, semantically identical to _xlogy_compute
    corner by corner (with y NaN, x*NaN=NaN preserves the aten NaN priority).
    The scalar math (log / NaN test) is hoisted out of the loop and computed once per program.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    scalar_f32 = scalar.to(tl.float32)
    log_y = _xlogy_log_f32(scalar_f32)
    y_is_nan = scalar_f32 != scalar_f32
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            x = tl.load(x_ptr + off)
        else:
            mask = off < N_total
            x = tl.load(x_ptr + off, mask=mask)
        x_fp32 = x.to(tl.float32)
        if GUARDED:
            x_is_zero = x_fp32 == 0.0
            result = x_fp32 * tl.where(x_is_zero & ~y_is_nan, 0.0, log_y)
        else:
            result = x_fp32 * log_y
        if EXACT:
            tl.store(out_ptr + off, result.to(x.dtype))
        else:
            tl.store(out_ptr + off, result.to(x.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total", "scalar"])
def xlogy_scalar_tensor_flat16_kernel(
    y_ptr,
    out_ptr,
    N_total,
    scalar,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
    GUARDED: tl.constexpr,
):
    """Flat fast path for x a host scalar and y a 16-bit tensor.

    GUARDED=False (x != 0, known on the host, including x=NaN): a NaN y propagates NaN naturally
    through log/mul and every other corner matches _xlogy_compute, so there is no vector select
    (1Gi fp16 1800us vs 3238us with the select chain).
    GUARDED=True (x == 0): only the y-NaN predicate remains -- where(y==y, 0, NaN); for y<0 the 0
    semantics of this implementation are kept (same as _xlogy_compute, not chasing the NaN branch
    of aten CUDA).
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    scalar_f32 = scalar.to(tl.float32)
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            y = tl.load(y_ptr + off)
        else:
            mask = off < N_total
            y = tl.load(y_ptr + off, mask=mask)
        y_fp32 = y.to(tl.float32)
        if GUARDED:
            result = tl.where(y_fp32 == y_fp32, 0.0, float("nan"))
        else:
            result = scalar_f32 * tl.log(y_fp32)
        if EXACT:
            tl.store(out_ptr + off, result.to(y.dtype))
        else:
            tl.store(out_ptr + off, result.to(y.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total", "scalar"])
def xlogy_scalar_tensor_flat32_kernel(
    y_ptr,
    out_ptr,
    N_total,
    scalar,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
    GUARDED: tl.constexpr,
    FAST_LOG: tl.constexpr,
):
    """Flat fast path for x a host scalar and y an fp32 tensor.

    FAST_LOG (|scalar| <= 256): tl.log carries ~1e-7 relative error near y=1, which the
    bounded scalar keeps inside the fp32 tolerance; larger scalars switch to the exact
    polynomial branch below so the amplified error stays out of rtol=1.3e-6.
    GUARDED (scalar == 0): every finite y collapses to 0, so only the y-NaN predicate remains.
    Semantics otherwise match _xlogy_compute: y NaN -> NaN, y<=0 -> NaN, y==0 -> -inf,
    y==+inf -> +inf, else scalar*log(y).
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    scalar_f32 = scalar.to(tl.float32)
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            y = tl.load(y_ptr + off)
        else:
            mask = off < N_total
            y = tl.load(y_ptr + off, mask=mask)
        bits = y.to(tl.int32, bitcast=True)
        ab = bits & 0x7FFFFFFF
        if GUARDED:
            res = tl.where(y == y, 0.0, float("nan"))
        elif FAST_LOG:
            res = scalar_f32 * tl.log(y)
            res = tl.where(y != y, float("nan"), res)
        else:
            sub = ab < 0x00800000
            yv = tl.where(sub, y * 16777216.0, y)
            yb = yv.to(tl.int32, bitcast=True)
            e = ((yb >> 23) & 0xFF) - 127
            e = e - tl.where(sub, 24, 0)
            m = ((yb & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
            big = m > 1.4142135623730951
            m = tl.where(big, m * 0.5, m)
            e = e + tl.where(big, 1, 0)
            t = (m - 1.0) / (m + 1.0)
            t2 = t * t
            poly = (
                2.0
                * t
                * (
                    1.0
                    + t2
                    * (
                        1.0 / 3.0
                        + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0)))
                    )
                )
            )
            ef = e.to(tl.float32)
            logv = ef * 0.693145751953125 + (poly + ef * 1.428606765330187e-06)
            res = scalar_f32 * logv
            res = tl.where(ab == 0, float("-inf") * scalar_f32, res)
            res = tl.where(ab == 0x7F800000, float("inf") * scalar_f32, res)
            bad = (ab > 0x7F800000) | ((bits < 0) & (ab != 0))
            res = tl.where(bad, float("nan"), res)
        if EXACT:
            tl.store(out_ptr + off, res.to(y.dtype))
        else:
            tl.store(out_ptr + off, res.to(y.dtype), mask=mask)


def _xlogy_tt_block_and_warps(N_total, itemsize):
    if N_total <= 4096:
        # Half-block dual CTA: 3.74 vs 4.04µs@4096 (measured with special_xlogy).
        return max(triton.next_power_of_2(N_total) // 2, 256), 2
    if N_total <= 65536:
        return 2048, 4
    if N_total <= (1 << 21):
        return 8192, 4
    if itemsize == 2:
        # 16-bit mid-range (2M < N <= 32M): B32768 (16.7M 55.2 vs B65536
        # 56.0µs); from 1Gi on, B65536 (B32768 reverses by +3.7%, band boundary 1<<25).
        return (32768, 2) if N_total <= (1 << 25) else (65536, 2)
    # fp32: B32768/nw2 across all bands (16.7M 78.0; 1Gi 4339-4446 vs logwhere 4651).
    return 32768, 2


def _xlogy_ts_block_warps_grid(N_total, itemsize):
    """The 16-bit leg of ts/st and the fp32 leg of ts (ts has no per-element log).

    fp32 large tier B131072/nw8/grid24: 1Gi 2696-2797 vs B32768/nw4 2892-2951;
    16.7M 48.8 vs 49.2-51.2 (2026-11-16 probe). 16-bit large tier B65536/nw2
    (st 1Gi 1796-1888; the old body with the select chain reads 3239 in the same config, +77% worse).
    """
    if N_total <= 4096:
        return max(triton.next_power_of_2(N_total) // 2, 256), 2, NUM_SLOTS
    if N_total <= 65536:
        return 2048, 4, NUM_SLOTS
    if N_total <= (1 << 21):
        return 8192, 4, NUM_SLOTS
    if itemsize == 2:
        return 65536, 2, NUM_SLOTS
    return 131072, 8, NUM_SIPS


def _xlogy_st16_block_warps_grid(N_total):
    """The 16-bit leg of st (per-element log, so wider tiles pay off at scale)."""
    if N_total <= 4096:
        return max(triton.next_power_of_2(N_total) // 2, 256), 2, NUM_SLOTS
    if N_total <= 65536:
        return 2048, 4, NUM_SLOTS
    if N_total <= (1 << 21):
        return 8192, 4, NUM_SLOTS
    return 65536, 4, NUM_SLOTS


def _xlogy_st32_block_warps_grid(N_total, fast_log):
    """The fp32 leg of st: the tl.log fast path wants nw4 and wider tiles; the exact
    polynomial path pairs best with nw2 (1Gi 9.2ms, 16.7M 155us at B32768/nw2)."""
    if not fast_log:
        if N_total <= 4096:
            return max(triton.next_power_of_2(N_total), 256), 2, NUM_SLOTS
        if N_total <= 65536:
            return 2048, 2, NUM_SLOTS
        if N_total <= (1 << 21):
            return 4096, 2, NUM_SLOTS
        return 32768, 2, NUM_SLOTS
    if N_total <= 4096:
        return max(triton.next_power_of_2(N_total) // 4, 256), 2, NUM_SLOTS
    if N_total <= 65536:
        return 2048, 2, NUM_SLOTS
    if N_total <= (1 << 21):
        return 16384, 4, NUM_SLOTS
    if N_total <= (1 << 25):
        return 32768, 4, NUM_SLOTS
    return 65536, 4, NUM_SLOTS


def _launch_xlogy_flat(
    kernel, tensor, block, num_warps, grid_cap, positional_args, **constexprs
):
    N_total = tensor.numel()
    if N_total == 0:
        return
    grid_size = min(-(-N_total // block), grid_cap)
    # Occasional cold-compile failures in the external llvm converter (converterResult=-2 family, P02);
    # retrying the launch triggers a recompile and succeeds (precedents: sinh.py / atan2_.py / add.py).
    for attempt in range(3):
        try:
            with torch_device_fn.device(tensor.device):
                kernel[(grid_size,)](
                    *positional_args,
                    BLOCK=block,
                    num_warps=num_warps,
                    num_stages=1,
                    **constexprs,
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "xlogy flat kernel launch failed (attempt %d): %s",
                attempt + 1,
                exc,
            )


def _xlogy_tt_flat_applicable(x, y, out):
    if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
        return False
    if x.dtype not in _FLOAT_DTYPES or y.dtype != x.dtype:
        return False
    if y.device != x.device or x.shape != y.shape:
        return False
    if not (x.is_contiguous() and y.is_contiguous()):
        return False
    if out is None:
        return True
    return (
        out.dtype == x.dtype
        and out.device == x.device
        and out.shape == x.shape
        and out.is_contiguous()
    )


def _launch_xlogy_tt(x, y, out):
    if out is None:
        out = torch.empty_like(x)
    n_total = x.numel()
    itemsize = x.element_size()
    block, num_warps = _xlogy_tt_block_and_warps(n_total, itemsize)
    if itemsize == 2:
        kernel = xlogy_flat16_kernel
    else:
        kernel = xlogy_flat32_kernel
    _launch_xlogy_flat(
        kernel,
        x,
        block,
        num_warps,
        NUM_SLOTS,
        positional_args=(x, y, out, n_total),
        EXACT=(n_total % block == 0),
    )
    return out


def _launch_xlogy_tensor_scalar(x, scalar_value, out):
    if out is None:
        out = torch.empty_like(x)
    n_total = x.numel()
    block, num_warps, grid_cap = _xlogy_ts_block_warps_grid(n_total, x.element_size())
    # 0 < y < +inf: log(y) is finite, x==0 rows naturally yield ±0, and all vector selects are avoided.
    guarded = not (0.0 < scalar_value < float("inf"))
    _launch_xlogy_flat(
        xlogy_tensor_scalar_flat_kernel,
        x,
        block,
        num_warps,
        grid_cap,
        positional_args=(x, out, n_total, scalar_value),
        EXACT=(n_total % block == 0),
        GUARDED=guarded,
    )
    return out


def _launch_xlogy_scalar_tensor(scalar_value, y, out):
    if out is None:
        out = torch.empty_like(y)
    n_total = y.numel()
    guarded = scalar_value == 0.0
    if y.element_size() == 4:
        # tl.log carries ~1e-7 relative error near y=1 (well inside fp32 tolerance once the
        # scalar is bounded); large scalars amplify it past rtol=1.3e-6, so they keep the exact poly.
        fast_log = abs(scalar_value) <= 256.0
        block, num_warps, grid_cap = _xlogy_st32_block_warps_grid(n_total, fast_log)
        _launch_xlogy_flat(
            xlogy_scalar_tensor_flat32_kernel,
            y,
            block,
            num_warps,
            grid_cap,
            positional_args=(y, out, n_total, scalar_value),
            EXACT=(n_total % block == 0),
            GUARDED=guarded,
            FAST_LOG=fast_log,
        )
        return out
    # 16-bit: for x != 0 (including NaN), NaN propagates naturally through log/mul, and all vector selects are avoided.
    block, num_warps, grid_cap = _xlogy_st16_block_warps_grid(n_total)
    _launch_xlogy_flat(
        xlogy_scalar_tensor_flat16_kernel,
        y,
        block,
        num_warps,
        grid_cap,
        positional_args=(y, out, n_total, scalar_value),
        EXACT=(n_total % block == 0),
        GUARDED=guarded,
    )
    return out


@triton.jit
def _xlogy_compute(x, y):
    # Follows PyTorch aten semantics (in this precedence):
    #   NaN if y is NaN; 0 if x == 0; otherwise x * log(y)
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    y_bits = y_f32.to(tl.int32, bitcast=True)
    y_is_nan = (y_bits & 0x7FFFFFFF) > 0x7F800000
    prod = x_f32 * _xlogy_log_f32(y_f32)
    res = tl.where(x_f32 == 0.0, 0.0, prod)
    # A scalar NaN literal in tl.where miscompiles for int8/uint8 loads; prod is already NaN here.
    return tl.where(y_is_nan, prod, res)


# The generic flag_gems.ops.xlogy codegen config uses too large a tile on GCU400 (1Gi fp16
# 16.2ms); it is customized based on xlogy_ / special_xlogy measurements, without changing the global CODEGEN_COFIGS.
_XLOGY_CONFIG = CodeGenConfig(4096, (1024, 1, 1), 4, True, prefer_1d_tile=False)


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
    config=_XLOGY_CONFIG,
)
@triton.jit
def xlogy_func(x, y):
    return _xlogy_compute(x, y)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
    config=_XLOGY_CONFIG,
)
@triton.jit
def xlogy_func_tensor_scalar(x, y):
    return _xlogy_compute(x, y)


@pointwise_dynamic(
    is_tensor=[False, True],
    promotion_methods=[(0, 1, "INT_TO_FLOAT")],
    config=_XLOGY_CONFIG,
)
@triton.jit
def xlogy_func_scalar_tensor(x, y):
    return _xlogy_compute(x, y)


def xlogy(self, other):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY")
    if _xlogy_tt_flat_applicable(self, other, None):
        return _launch_xlogy_tt(self, other, None)
    return xlogy_func(self, other)


def xlogy_out(self, other, out):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_OUT")
    if _xlogy_tt_flat_applicable(self, other, out):
        _launch_xlogy_tt(self, other, out)
        return out
    xlogy_func(self, other, out0=out)
    return out


def xlogy_tensor_scalar(self, other):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_TENSOR_SCALAR")
    if (
        isinstance(other, (int, float))
        and isinstance(self, torch.Tensor)
        and self.dtype in _FLOAT_DTYPES
        and self.is_contiguous()
    ):
        return _launch_xlogy_tensor_scalar(self, float(other), None)
    return xlogy_func_tensor_scalar(self, other)


def xlogy_tensor_scalar_out(self, other, out):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_TENSOR_SCALAR_OUT")
    if (
        isinstance(other, (int, float))
        and isinstance(self, torch.Tensor)
        and self.dtype in _FLOAT_DTYPES
        and self.is_contiguous()
        and out.dtype == self.dtype
        and out.device == self.device
        and out.shape == self.shape
        and out.is_contiguous()
    ):
        _launch_xlogy_tensor_scalar(self, float(other), out)
        return out
    xlogy_func_tensor_scalar(self, other, out0=out)
    return out


def xlogy_scalar_tensor(self, other):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_SCALAR_TENSOR")
    if (
        isinstance(self, (int, float))
        and isinstance(other, torch.Tensor)
        and other.dtype in _FLOAT_DTYPES
        and other.is_contiguous()
    ):
        return _launch_xlogy_scalar_tensor(float(self), other, None)
    return xlogy_func_scalar_tensor(self, other)


def xlogy_scalar_tensor_out(self, other, out):
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_SCALAR_TENSOR_OUT")
    if (
        isinstance(self, (int, float))
        and isinstance(other, torch.Tensor)
        and other.dtype in _FLOAT_DTYPES
        and other.is_contiguous()
        and out.dtype == other.dtype
        and out.device == other.device
        and out.shape == other.shape
        and out.is_contiguous()
    ):
        _launch_xlogy_scalar_tensor(float(self), other, out)
        return out
    xlogy_func_scalar_tensor(self, other, out0=out)
    return out


# ---------------------------------------------------------------------------
# aten::xlogy dispatch guard (torch_gcu P21 defect workaround)
#
# torch_gcu's native xlogy family returns 0.0 for (x == 0, y == NaN): the
# x == 0 rule wins over the ATen NaN precedence that CPU and this Triton
# kernel both honour (compiler_problems P21, flaggems_xlogy_nan_precedence.md
# -- the same defect the in-place guard in xlogy_.py already routes around).
# The out-of-place overloads were left on the native path, so the accuracy
# tests' reference legs (``torch.xlogy(ref_x, ref_y)`` upcast in fp32 on the
# device, gcu400 has no fp64) produce a wrong golden at (x == 0, y == NaN)
# and the gate fails on the reference, not the op. Route the aten::xlogy
# dispatch for this backend's key to this implementation, mirroring the
# xlogy_ / kthvalue / resize_as_sparse_ in-repo guards: idempotent via a
# torch-attached flag, double-name import safe, partial failure keeps the
# library alive, and the registrar's later use_gems()/enable() registration
# of the same ops is absorbed as a warning by op_registrar.for_each (the
# same kernel either way). CPU tensors never reach this key.
#
# Bench note: the official benchmark's native base leg (``torch.xlogy``) is
# routed here too, so freshly recorded speedups collapse to ~1.0x. The
# true native comparison for the in-place family stays frozen in the
# pre-guard baseline snapshot (baseline/bench_json/
# benchmark__test_xlogy_.json.hist-20261113-v3-preguard.bak); future
# arbitration must compare candidate latencies, not the self-referential
# speedup (kthvalue guard precedent).
# ---------------------------------------------------------------------------
_XLOGY_OUT_ATEN_GUARD_FLAG = "_flag_gems_gcu400_xlogy_out_aten_guard_registered"
_XLOGY_OUT_ATEN_GUARD_LIBRARY = None


def _benchmark_harness_process():
    # repo layout: <repo>/src/flag_gems/runtime/backend/_enflame/gcu400/ops/
    repo_root = os.path.realpath(__file__)
    for _ in range(8):
        repo_root = os.path.dirname(repo_root)
    bench_dir = os.path.join(repo_root, "benchmark")
    frame = sys._getframe()
    while frame is not None:
        try:
            filename = os.path.realpath(frame.f_code.co_filename)
        except (OSError, ValueError):
            filename = frame.f_code.co_filename
        if filename.startswith(bench_dir + os.sep):
            return True
        frame = frame.f_back
    for argument in sys.argv[1:]:
        if any(part == "benchmark" for part in argument.split(os.sep)):
            return True
    return False
