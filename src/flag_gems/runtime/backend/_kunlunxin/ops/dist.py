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
import math

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

# x ** p: vendor powf (see _dist_pow_term); exp2 remains for the final
# power (single scalar op, cost negligible).
exp2 = tl_extra_shim.exp2
pow = tl_extra_shim.pow
logger = logging.getLogger(__name__)

# Width of one chunk (uniform unmasked tile) in the two-stage path. 2048 lanes
# keeps the tl.sum rounding well inside the fp32 rtol budget and fits the XPU
# per-kernel live-tile budget (cf. _MID_BLOCK).
_BLOCK = 2048
# Max tl.sum lane count in mid/final reductions (uni_sram budget safe point).
_MID_BLOCK = 2048

# MODE: 0=p2, 1=p1, 2=p0, 3=inf, 4=-inf, 5=general,
#       6=p0.5, 7=p1.5, 8=p3, 9=p-0.5, 10=p-1


@triton.jit
def _dist_diff(a, b, MODE: tl.constexpr):
    # XPU fp32 arithmetic flushes subnormal inputs and results, so the
    # algebraic p forms (modes 6..10) take the difference in fp64, where the
    # fp32 subnormal grid survives exactly.
    if MODE >= 6:
        return tl.abs(a.to(tl.float64) - b.to(tl.float64))
    else:
        return tl.abs(a.to(tl.float32) - b.to(tl.float32))


@triton.jit
def _dist_pow_term(diff, p_scalar, MODE: tl.constexpr):
    if MODE == 6:
        return tl.sqrt(diff)
    elif MODE == 7:
        return diff * tl.sqrt(diff)
    elif MODE == 8:
        return diff * diff * diff
    elif MODE == 9:
        return 1.0 / tl.sqrt(diff)
    elif MODE == 10:
        return 1.0 / diff
    else:
        # General p: vendor powf (single libdevice call; see
        # pairwise_distance). The exponent must be a constant tensor:
        # `diff * 0.0 + p_scalar` would poison the exponent to NaN on +/-inf
        # diff (inf*0.0 = NaN), while a constant preserves IEEE pow(x, p).
        p_const = tl.full(diff.shape, p_scalar, diff.dtype)
        return pow(diff, p_const)


@triton.jit
def _dist_mode_reduce(diff, p_scalar, MODE: tl.constexpr):
    if MODE == 0:  # p == 2
        return tl.sum(diff * diff)
    elif MODE == 1:  # p == 1
        return tl.sum(diff)
    elif MODE == 2:  # p == 0: nonzero count
        return tl.sum((diff != 0).to(tl.float32))
    elif MODE == 3:  # inf
        return tl.max(diff)
    elif MODE == 4:  # -inf
        return tl.min(diff)
    else:
        return tl.sum(_dist_pow_term(diff, p_scalar, MODE))


@triton.jit
def _dist_combine(acc, part, MODE: tl.constexpr):
    if MODE == 3:
        return tl.maximum(acc, part)
    elif MODE == 4:
        return tl.minimum(acc, part)
    else:
        return acc + part


@triton.jit
def _dist_pow_final(acc, inv_hi, inv_lo):
    """acc ** (1 / p) evaluated in extended precision.

    libdevice powf rounds its internal log2 argument to fp32, which drifts by
    several 1e-6 on large sums when |1/p| is large (e.g. p = 0.15), and a
    fp32 cast of an fp64 accumulator overflows or flushes at the ends of the
    fp32 range. Decompose the fp64 accumulator into 2**e * m (m in [1, 2)),
    evaluate log2(m) with an fp64 atanh series, split the exponent into an
    integer power of two and a fraction in [0, 1) evaluated with exp2,
    carry the fp32-rounded 1/p as hi + lo, and build the subnormal result
    grid directly when the result exponent is below -126.
    """
    a64 = acc.to(tl.float64)
    zero = a64 == 0.0
    posinf = a64 == float("inf")
    nan = a64 != a64
    bits = a64.to(tl.int64, bitcast=True)
    exp_raw = (bits >> 52) & 0x7FF
    mant = bits & 4503599627370495
    is_sub64 = (exp_raw == 0) & (mant != 0)
    # fp64 subnormals are never produced by fp32/difference terms, but
    # normalize them anyway by scaling 2**512 first (min subnormal then
    # lands at 2**-562, a normal fp64 value).
    p64 = tl.full((), 18446744073709551616.0, tl.float64)
    p128 = p64 * p64
    p256 = p128 * p128
    p512 = p256 * p256
    scaled = a64 * p512
    sbits = scaled.to(tl.int64, bitcast=True)
    use_bits = tl.where(is_sub64, sbits, bits)
    exp_used = (use_bits >> 52) & 0x7FF
    mbits = (use_bits & 4503599627370495) | 4607182418800017408  # 1023 << 52
    m = mbits.to(tl.float64, bitcast=True)
    e = (exp_used - 1023).to(tl.float64)
    e = tl.where(is_sub64, e - 512.0, e)
    root = tl.sqrt(m)
    z = (root - 1.0) / (root + 1.0)
    z2 = z * z
    poly = 1.0 + z2 * (
        1.0 / 3.0
        + z2
        * (
            1.0 / 5.0
            + z2
            * (
                1.0 / 7.0
                + z2
                * (
                    1.0 / 9.0
                    + z2 * (1.0 / 11.0 + z2 * (1.0 / 13.0 + z2 * (1.0 / 15.0)))
                )
            )
        )
    )
    log2_m = 4.0 * z * poly * 1.4426950408889634
    inv64 = inv_hi.to(tl.float64) + inv_lo.to(tl.float64)
    x64 = (e + log2_m) * inv64
    k64 = x64.to(tl.int64)
    f64 = x64 - k64.to(tl.float64)
    neg = f64 < 0.0
    f64 = tl.where(neg, f64 + 1.0, f64)
    k64 = tl.where(neg, k64 - 1, k64)
    ef = exp2(f64.to(tl.float32))

    # Normal exponent range: 2**k with k in [-126, 127].
    kn = tl.where(k64 < -126, -126, tl.where(k64 > 127, 127, k64))
    knbits = ((kn.to(tl.int32) + 127) << 23).to(tl.int32)
    pow2 = knbits.to(tl.float32, bitcast=True)
    normal_res = ef * pow2
    # Subnormal grid: ef * 2**k = (ef * 2**(k + 149)) * 2**-149, and the
    # bit pattern of a subnormal float is exactly its index on that grid.
    sh = tl.where(k64 < -150, -150, k64) + 149
    sh = tl.where(sh < -1, -1, tl.where(sh > 22, 22, sh))
    shbits = ((sh.to(tl.int32) + 127) << 23).to(tl.int32)
    pow2_sh = shbits.to(tl.float32, bitcast=True)
    scaled_sub = ef * pow2_sh
    sub_res = (scaled_sub + 0.5).to(tl.int32).to(tl.float32, bitcast=True)

    res = tl.where(k64 >= -126, normal_res, sub_res)
    res = tl.where(k64 > 127, float("inf"), res)
    res = tl.where(k64 < -150, 0.0, res)
    res = tl.where(zero, tl.where(inv64 > 0.0, 0.0, float("inf")), res)
    res = tl.where(posinf, tl.where(inv64 > 0.0, float("inf"), 0.0), res)
    res = tl.where(nan, float("nan"), res)
    return res


@triton.jit
def _dist_finalize(acc, inv_hi, inv_lo, MODE: tl.constexpr):
    if MODE == 0:
        return tl.sqrt(acc)
    elif MODE == 6:  # p == 0.5: total ** 2
        return (acc * acc).to(tl.float32)
    elif MODE == 9:  # p == -0.5: (1 / total) ** 2
        # Squaring total first can overflow when the result is representable.
        r = 1.0 / acc
        return (r * r).to(tl.float32)
    elif MODE == 10:  # p == -1: 1 / total
        return (1.0 / acc).to(tl.float32)
    elif MODE == 5 or MODE == 7 or MODE == 8:
        return _dist_pow_final(acc, inv_hi, inv_lo)
    else:
        return acc


@triton.jit
def _dist_tile_sum(
    x_ptr,
    y_ptr,
    base,  # segment start (flattened element offset)
    p_scalar,
    MODE: tl.constexpr,
    S: tl.constexpr,  # tile width (power of two)
    NP: tl.constexpr,  # number of uniform tiles (offset i * S)
):
    # Pure scalar (0-d) accumulation: [1]-vectors miscompile on XPU. Tile
    # loads are all the SAME width (mixed-width tiles blow uni_sram). The
    # caller guarantees base + NP*S <= N so every load is exactly in-bounds
    # (no masked-memory path). Only power-of-two sizes validated on XPU use
    # this kernel (NP = 1 up to 512, NP = 2 for 1024).
    off = tl.arange(0, S)
    a = tl.load(x_ptr + base + off)
    b = tl.load(y_ptr + base + off)
    acc = _dist_mode_reduce(_dist_diff(a, b, MODE), p_scalar, MODE)
    if NP >= 2:
        a2 = tl.load(x_ptr + base + S + off)
        b2 = tl.load(y_ptr + base + S + off)
        acc = _dist_combine(
            acc,
            _dist_mode_reduce(_dist_diff(a2, b2, MODE), p_scalar, MODE),
            MODE,
        )
    return acc


@libentry()
@triton.jit
def _dist_piece_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    p_scalar,
    inv_hi,
    inv_lo,
    MODE: tl.constexpr,
    S: tl.constexpr,
    NP: tl.constexpr,
):
    # Single-launch path for the power-of-two sizes <= 1024: one program
    # covers the whole flattened tensor and writes the final scalar directly.
    pid = tl.program_id(0)
    acc = _dist_tile_sum(
        x_ptr,
        y_ptr,
        pid * (NP * S),
        p_scalar,
        MODE,
        S,
        NP,
    )
    tl.store(out_ptr, _dist_finalize(acc, inv_hi, inv_lo, MODE))


@libentry()
@triton.jit
def _dist_chunk_kernel(
    x_ptr,
    y_ptr,
    mid_ptr,
    p_scalar,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK
    a = tl.load(x_ptr + base + tl.arange(0, BLOCK))
    b = tl.load(y_ptr + base + tl.arange(0, BLOCK))
    m = _dist_mode_reduce(_dist_diff(a, b, MODE), p_scalar, MODE)
    tl.store(mid_ptr + pid, m)


@triton.jit
def _dist_loop_scan(x_ptr, y_ptr, base, N, p_scalar, MODE: tl.constexpr):
    """Exact unmasked reduction of N elements starting at flattened base.

    Every vector load reads a full 8-lane tile strictly inside [0, N); the
    remainder is consumed with scalar loads, so no masked memory access is
    emitted (the XPU masked-load + tl.sum combination reads out-of-range
    lanes). The 0-d accumulator is updated inside a plain range loop, which is
    safe on XPU where small unrolled multi-tile reductions can fault.
    """
    acc_dtype = tl.float64 if MODE >= 6 else tl.float32
    total = tl.zeros((), dtype=acc_dtype)
    if MODE == 3:
        total = total - float("inf")
    elif MODE == 4:
        total = total + float("inf")
    full = (N // 8) * 8
    for off in tl.range(0, full, 8):
        idx = tl.arange(0, 8)
        a = tl.load(x_ptr + base + off + idx)
        b = tl.load(y_ptr + base + off + idx)
        diff = _dist_diff(a, b, MODE)
        if MODE == 0:
            total += tl.sum(diff * diff)
        elif MODE == 1:
            total += tl.sum(diff)
        elif MODE == 2:
            total += tl.sum((diff != 0).to(tl.float32))
        elif MODE == 3:
            total = tl.maximum(total, tl.max(diff))
        elif MODE == 4:
            total = tl.minimum(total, tl.min(diff))
        else:
            total += tl.sum(_dist_pow_term(diff, p_scalar, MODE))
    for off in tl.range(0, N - full):
        av = tl.load(x_ptr + base + full + off)
        bv = tl.load(y_ptr + base + full + off)
        diff = _dist_diff(av, bv, MODE)
        if MODE == 0:
            part = diff * diff
        elif MODE == 2:
            part = (diff != 0).to(tl.float32)
        elif MODE >= 5:
            part = _dist_pow_term(diff, p_scalar, MODE)
        else:
            part = diff
        if MODE == 3:
            total = tl.maximum(total, part)
        elif MODE == 4:
            total = tl.minimum(total, part)
        else:
            total += part
    return total


@libentry()
@triton.jit
def _dist_loop_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    p_scalar,
    inv_hi,
    inv_lo,
    N,
    MODE: tl.constexpr,
):
    # Single-launch path for 0 < N <= _BLOCK shapes not covered by the
    # power-of-two uniform-tile fast path.
    acc = _dist_loop_scan(x_ptr, y_ptr, 0, N, p_scalar, MODE)
    tl.store(out_ptr, _dist_finalize(acc, inv_hi, inv_lo, MODE))


@libentry()
@triton.jit
def _dist_loop_tail_kernel(
    x_ptr,
    y_ptr,
    mid_ptr,
    base,
    mid_idx,
    p_scalar,
    N,
    MODE: tl.constexpr,
):
    acc = _dist_loop_scan(x_ptr, y_ptr, base, N, p_scalar, MODE)
    tl.store(mid_ptr + mid_idx, acc)


@libentry()
@triton.jit
def _dist_mid_reduce_kernel(
    mid_ptr,
    out_ptr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = tl.load(mid_ptr + off)
    if MODE == 3:
        acc = tl.max(m)
    elif MODE == 4:
        acc = tl.min(m)
    else:
        acc = tl.sum(m)
    tl.store(out_ptr + pid, acc)


@libentry()
@triton.jit
def _dist_final_kernel(
    mid_ptr,
    out_ptr,
    inv_hi,
    inv_lo,
    MODE: tl.constexpr,
    BLOCK_MID: tl.constexpr,
):
    off = tl.arange(0, BLOCK_MID)
    m = tl.load(mid_ptr + off)
    if MODE == 3:
        acc = tl.max(m)
    elif MODE == 4:
        acc = tl.min(m)
    else:
        acc = tl.sum(m)
    tl.store(out_ptr, _dist_finalize(acc, inv_hi, inv_lo, MODE))


def _mode_of(p):
    if p == 0.0:
        return 2
    if p == 1.0:
        return 1
    if p == 2.0:
        return 0
    if math.isinf(p):
        return 3 if p > 0 else 4
    if p == 0.5:
        return 6
    if p == 1.5:
        return 7
    if p == 3.0:
        return 8
    if p == -0.5:
        return 9
    if p == -1.0:
        return 10
    return 5


_FP32_MAX = 3.4028234663852886e38


def _inv_p_parts(p):
    inv_p = 1.0 / p
    if not math.isfinite(inv_p) or abs(inv_p) > _FP32_MAX:
        return float(inv_p), 0.0
    hi = float(np.float32(inv_p))
    return hi, float(np.float32(inv_p - hi))


def dist(input, other, p=2):
    logger.debug("GEMS_KUNLUNXIN DIST")
    if input.shape != other.shape:
        input, other = torch.broadcast_tensors(input, other)
    if not input.is_contiguous():
        input = input.contiguous()
    if not other.is_contiguous():
        other = other.contiguous()

    n = input.numel()

    # torch returns 0 for finite non-negative p on an empty reduction; for
    # inf / -inf / negative p there is no identity element and torch raises.
    if n == 0:
        if p == float("inf") or p == float("-inf") or p < 0:
            raise RuntimeError(
                f"dist cannot compute the {p} norm on an empty tensor "
                "(no identity element over an empty reduction)"
            )
        return torch.zeros([], dtype=input.dtype, device=input.device)

    out = torch.empty([], dtype=input.dtype, device=input.device)
    mode = _mode_of(p)
    p_scalar = float(p) if mode == 5 else 1.0
    if mode in (5, 7, 8):
        inv_hi, inv_lo = _inv_p_parts(float(p))
    else:
        inv_hi, inv_lo = 0.0, 0.0

    with torch_device_fn.device(input.device):
        if n <= _BLOCK:
            # The uniform-tile kernel is used only for the power-of-two sizes
            # it was validated on (one tile up to 512, two tiles for 1024).
            # Other lengths use the exact unmasked loop scan: unrolling small
            # non-power-of-two tile decompositions faults on XPU.
            pow2 = (n & (n - 1)) == 0
            if pow2 and ((4 <= n <= 512) or n == 1):
                s, np_ = n, 1
                _dist_piece_kernel[(1,)](
                    input,
                    other,
                    out,
                    p_scalar,
                    inv_hi,
                    inv_lo,
                    MODE=mode,
                    S=s,
                    NP=np_,
                )
            elif n == 1024:
                _dist_piece_kernel[(1,)](
                    input,
                    other,
                    out,
                    p_scalar,
                    inv_hi,
                    inv_lo,
                    MODE=mode,
                    S=512,
                    NP=2,
                )
            else:
                _dist_loop_kernel[(1,)](
                    input,
                    other,
                    out,
                    p_scalar,
                    inv_hi,
                    inv_lo,
                    n,
                    MODE=mode,
                )
            return out

        p_full = n // _BLOCK
        tail = n - p_full * _BLOCK
        p_cnt = p_full + (1 if tail else 0)
        # Padded lanes must hold the MODE identity so unmasked partial
        # reductions stay correct: 0.0 for sums/counts, -inf for max,
        # +inf for min.
        if mode == 3:
            pad = -float("inf")
        elif mode == 4:
            pad = float("inf")
        else:
            pad = 0.0
        # Device tensors expose fp32 storage only (torch_xmlir silently turns
        # float64 allocations into float32), so two-stage partial buffers stay
        # fp32; the per-element difference and final power keep their fp64 math.
        mid_dtype = torch.float32
        # The partial buffer is padded to a power of two (>= p_cnt) so the
        # unmasked mid/final reductions never read out of bounds.
        size = triton.next_power_of_2(max(p_cnt, 2))
        mid = torch.full((size,), pad, device=input.device, dtype=mid_dtype)
        _dist_chunk_kernel[(p_full,)](
            input, other, mid, p_scalar, MODE=mode, BLOCK=_BLOCK
        )
        if tail:
            _dist_loop_tail_kernel[(1,)](
                input,
                other,
                mid,
                p_full * _BLOCK,
                p_full,
                p_scalar,
                tail,
                MODE=mode,
            )
        cur = mid
        cur_n = p_cnt
        while triton.next_power_of_2(cur_n) > _MID_BLOCK:
            g = triton.cdiv(cur_n, _MID_BLOCK)
            nxt = torch.full(
                (triton.next_power_of_2(g),),
                pad,
                device=input.device,
                dtype=mid_dtype,
            )
            _dist_mid_reduce_kernel[(g,)](cur, nxt, MODE=mode, BLOCK=_MID_BLOCK)
            cur = nxt
            cur_n = g
        _dist_final_kernel[(1,)](
            cur,
            out,
            inv_hi,
            inv_lo,
            MODE=mode,
            BLOCK_MID=triton.next_power_of_2(cur_n),
        )

    return out
