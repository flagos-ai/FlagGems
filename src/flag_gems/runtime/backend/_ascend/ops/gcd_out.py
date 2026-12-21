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

"""Ascend TLE implementation of aten::gcd.out.

Computes element-wise greatest common divisor matching PyTorch CPU/CUDA ATen
bit-exact semantics (including signed INT_MIN two's-complement wrap behavior)
across all integer dtypes (uint8, int8, int16, int32, int64).

Architecture (3 dynamic kernels, 0 static shape constexpr):
1. ``_gcd_small_flat_tle_kernel``: 1D contiguous TLE kernel for uint8/int8/int16
   using branchless FP32 centered Euclidean algorithm (exact for |x| <= 2^15,
   mathematically bounded by 7 steps for 8-bit and 12 steps for 16-bit) with
   cold-path exact ATen INT_MIN parity-sign fixup.
2. ``_gcd_wide_flat_tle_kernel``: 1D contiguous TLE kernel for int32/int64 using
   division-free FP32-quotient-assisted centered Euclidean reduction (avoiding
   unsupported BiShengHIR ``vmodui``) with phase transition to exact FP32 once
   magnitudes fall below 2^23, plus cold-path exact ATen INT_MIN fixup.
3. ``_gcd_strided_kernel``: Universal dynamic 4D strided/broadcast/mixed-dtype
   kernel covering non-contiguous inputs, broadcasting, and strided outputs.
"""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_INT_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}

_MODE_BY_DTYPE = {
    torch.uint8: 0,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 3,
    torch.int64: 4,
}

_VEC_CORE_CACHE = {}


def _get_num_vector_cores(device):
    """Query runtime Ascend AI Vector Core count without hardcoding."""
    dev_idx = (
        device.index
        if getattr(device, "index", None) is not None
        else torch_device_fn.current_device()
    )
    cached = _VEC_CORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    cores = 0
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(dev_idx)
        cores = int(props.get("num_vectorcore", 0) or 0)
        if cores <= 0:
            cores = int(props.get("num_aicore", 0) or 0)
    except Exception:
        cores = 0
    if cores <= 0:
        try:
            props = torch_device_fn.get_device_properties(dev_idx)
            cores = int(
                getattr(props, "vector_core_num", 0)
                or getattr(props, "multi_processor_count", 0)
                or 0
            )
        except Exception:
            cores = 0
    cores = max(cores, 1)
    _VEC_CORE_CACHE[dev_idx] = cores
    return cores


@triton.jit
def _euclid_parity_sign_i32(y_abs, m_minus_1):
    """Compute exact ATen sign (+1/-1) for gcd(INT_MIN, k), y_abs = |k| >= 1."""
    r = (m_minus_1 - y_abs) + 1
    for _ in tl.static_range(4):
        need = r >= y_abs
        q = tl.maximum(
            ((r.to(tl.float32) * 0.9999990) / y_abs.to(tl.float32)).to(tl.int32), 1
        )
        r = tl.where(need, r - q * y_abs, r)
    r = tl.where(r >= y_abs, r - y_abs, r)

    sign = tl.full(y_abs.shape, 1, dtype=tl.int32)
    a = r
    b = y_abs
    active = a > 0
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        sign = tl.where(active, -sign, sign)
        a_safe = tl.where(active, a, 1)
        rem = b
        for _ in tl.static_range(3):
            need = active & (rem >= a_safe)
            q = tl.maximum(
                ((rem.to(tl.float32) * 0.9999990) / a_safe.to(tl.float32)).to(tl.int32),
                1,
            )
            rem = tl.where(need, rem - q * a_safe, rem)
        rem = tl.where(active & (rem >= a_safe), rem - a_safe, rem)
        b = tl.where(active, a, b)
        a = tl.where(active, rem, a)
        active = active & (a > 0)
    return sign


@triton.jit
def _euclid_parity_sign_i64(y_abs):
    """Compute exact ATen sign (+1/-1) for gcd(INT64_MIN, k), y_abs = |k| >= 1."""
    m_minus_1: tl.constexpr = 9223372036854775807
    r = (m_minus_1 - y_abs) + 1
    while tl.sum((r >= y_abs).to(tl.int32), axis=0) > 0:
        need = r >= y_abs
        q = tl.maximum(
            ((r.to(tl.float32) * 0.9999990) / y_abs.to(tl.float32)).to(tl.int64), 1
        )
        r = tl.where(need, r - q * y_abs, r)

    sign = tl.full(y_abs.shape, 1, dtype=tl.int64)
    a = r
    b = y_abs
    active = a > 0
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        sign = tl.where(active, -sign, sign)
        a_safe = tl.where(active, a, 1)
        rem = b
        while tl.sum((active & (rem >= a_safe)).to(tl.int32), axis=0) > 0:
            need = active & (rem >= a_safe)
            q = tl.maximum(
                ((rem.to(tl.float32) * 0.9999990) / a_safe.to(tl.float32)).to(tl.int64),
                1,
            )
            rem = tl.where(need, rem - q * a_safe, rem)
        b = tl.where(active, a, b)
        a = tl.where(active, rem, a)
        active = active & (a > 0)
    return sign


@triton.jit
def _gcd_small_compute(
    av, bv, valid_mask, FIXED_STEPS: tl.constexpr, MIN_VAL: tl.constexpr
):
    """Pure FP32 centered Euclidean GCD for uint8/int8/int16 in int32 registers."""
    ax = tl.abs(av).to(tl.float32)
    by = tl.abs(bv).to(tl.float32)
    u = tl.maximum(ax, by)
    v = tl.minimum(ax, by)

    for _ in tl.static_range(FIXED_STEPS):
        nz = v > 0.0
        v_safe = tl.maximum(v, 1.0)
        q = tl.floor(u / v_safe + 0.5)
        r = tl.abs(u - q * v)
        u = tl.where(nz, v, u)
        v = tl.where(nz, r, 0.0)

    res = u.to(tl.int32)
    if MIN_VAL < 0:
        min_a = valid_mask & (av == MIN_VAL)
        min_b = valid_mask & (bv == MIN_VAL)
        spec = min_a | min_b
        if tl.sum(spec.to(tl.int32), axis=0) > 0:
            both_or_zero = (min_a & (min_b | (bv == 0))) | (min_b & (av == 0))
            other_abs = tl.where(min_a, tl.abs(bv), tl.abs(av))
            other_safe = tl.where(spec & (~both_or_zero), other_abs, 1)
            mag = other_safe & (0 - other_safe)
            sgn = _euclid_parity_sign_i32(other_safe, (-MIN_VAL) - 1)
            spec_res = tl.where(both_or_zero, MIN_VAL, mag * sgn)
            res = tl.where(spec, spec_res, res)
    return res


@triton.jit
def _gcd_i32_compute(
    av, bv, valid_mask, UNROLL_I32: tl.constexpr, UNROLL_F32: tl.constexpr
):
    """Hybrid int32 -> exact FP32 centered Euclidean GCD for int32."""
    min_i32: tl.constexpr = -(1 << 31)
    min_a = valid_mask & (av == min_i32)
    min_b = valid_mask & (bv == min_i32)
    spec = min_a | min_b
    ax = tl.where(min_a, 0, tl.abs(av))
    by = tl.where(min_b, 0, tl.abs(bv))
    u = tl.maximum(ax, by)
    v = tl.minimum(ax, by)

    while tl.sum(((v > 0) & (u > 8388608)).to(tl.int32), axis=0) > 0:
        for _ in tl.static_range(UNROLL_I32):
            v_safe = tl.maximum(v, 1)
            q = tl.maximum(
                ((u.to(tl.float32) * 0.9999990) / v_safe.to(tl.float32)).to(tl.int32), 1
            )
            r = u - q * v
            r_c = tl.where(r < v, tl.minimum(r, v - r), r)
            u_next = tl.maximum(v, r_c)
            v = tl.minimum(v, r_c)
            u = u_next

    done32 = v == 0
    uf = tl.where(done32, 0, u).to(tl.float32)
    vf = v.to(tl.float32)
    while tl.sum((vf > 0.0).to(tl.int32), axis=0) > 0:
        for _ in tl.static_range(UNROLL_F32):
            nz = vf > 0.0
            v_safe = tl.maximum(vf, 1.0)
            q = tl.floor(uf / v_safe + 0.5)
            r = tl.abs(uf - q * vf)
            uf = tl.where(nz, vf, uf)
            vf = tl.where(nz, r, 0.0)

    res = tl.where(done32, u, uf.to(tl.int32))
    if tl.sum(spec.to(tl.int32), axis=0) > 0:
        both_or_zero = (min_a & (min_b | (bv == 0))) | (min_b & (av == 0))
        other_abs = tl.where(min_a, tl.abs(bv), tl.abs(av))
        other_safe = tl.where(spec & (~both_or_zero), other_abs, 1)
        mag = other_safe & (0 - other_safe)
        sgn = _euclid_parity_sign_i32(other_safe, 2147483647)
        spec_res = tl.where(both_or_zero, min_i32, mag * sgn)
        res = tl.where(spec, spec_res, res)
    return res


@triton.jit
def _gcd_i64_compute(av, bv, valid_mask):
    """3-stage hybrid int64 -> int32 -> exact FP32 centered Euclidean GCD."""
    min_i64: tl.constexpr = -(1 << 63)
    min_a = valid_mask & (av == min_i64)
    min_b = valid_mask & (bv == min_i64)
    spec = min_a | min_b
    ax = tl.where(min_a, 0, tl.abs(av))
    by = tl.where(min_b, 0, tl.abs(bv))
    u64 = tl.maximum(ax, by)
    v64 = tl.minimum(ax, by)

    while tl.sum(((v64 > 0) & (u64 > 2147483647)).to(tl.int32), axis=0) > 0:
        v_safe = tl.maximum(v64, 1)
        q = tl.maximum(
            ((u64.to(tl.float32) * 0.9999990) / v_safe.to(tl.float32)).to(tl.int64), 1
        )
        r = u64 - q * v64
        r_c = tl.where(r < v64, tl.minimum(r, v64 - r), r)
        u_next = tl.maximum(v64, r_c)
        v64 = tl.minimum(v64, r_c)
        u64 = u_next

    done64 = v64 == 0
    u32 = tl.where(done64, 0, u64).to(tl.int32)
    v32 = v64.to(tl.int32)
    while tl.sum(((v32 > 0) & (u32 > 8388608)).to(tl.int32), axis=0) > 0:
        v_safe = tl.maximum(v32, 1)
        q = tl.maximum(
            ((u32.to(tl.float32) * 0.9999990) / v_safe.to(tl.float32)).to(tl.int32),
            1,
        )
        r = u32 - q * v32
        r_c = tl.where(r < v32, tl.minimum(r, v32 - r), r)
        u_next = tl.maximum(v32, r_c)
        v32 = tl.minimum(v32, r_c)
        u32 = u_next

    done32 = v32 == 0
    uf = tl.where(done32, 0, u32).to(tl.float32)
    vf = v32.to(tl.float32)
    while tl.sum((vf > 0.0).to(tl.int32), axis=0) > 0:
        nz = vf > 0.0
        v_safe = tl.maximum(vf, 1.0)
        q = tl.floor(uf / v_safe + 0.5)
        r = tl.abs(uf - q * vf)
        uf = tl.where(nz, vf, uf)
        vf = tl.where(nz, r, 0.0)

    res32 = tl.where(done32, u32, uf.to(tl.int32))
    res = tl.where(done64, u64, res32.to(tl.int64))
    if tl.sum(spec.to(tl.int32), axis=0) > 0:
        both_or_zero = (min_a & (min_b | (bv == 0))) | (min_b & (av == 0))
        other_abs = tl.where(min_a, tl.abs(bv), tl.abs(av))
        other_safe = tl.where(spec & (~both_or_zero), other_abs, 1)
        mag = other_safe & (0 - other_safe)
        sgn = _euclid_parity_sign_i64(other_safe)
        spec_res = tl.where(both_or_zero, min_i64, mag * sgn)
        res = tl.where(spec, spec_res, res)
    return res


@libentry()
@triton.jit(do_not_specialize=["n", "nfull", "base_tiles", "extra_tiles"])
def _gcd_small_flat_tle_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n,
    nfull,
    base_tiles,
    extra_tiles,
    TILE: tl.constexpr,
    FIXED_STEPS: tl.constexpr,
    MIN_VAL: tl.constexpr,
):
    pid = tl.program_id(0)
    my_tiles = base_tiles + tl.where(pid < extra_tiles, 1, 0)
    start_tile = pid.to(tl.int64) * base_tiles + tl.minimum(pid, extra_tiles).to(
        tl.int64
    )
    lane = tl.arange(0, TILE)
    a_ub = tle.dsa.alloc(
        [TILE], dtype=a_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    b_ub = tle.dsa.alloc(
        [TILE], dtype=b_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    o_ty = o_ptr.dtype.element_ty
    all_true = lane >= 0

    for t in range(my_tiles):
        base = (start_tile + t) * TILE
        tle.dsa.copy(a_ptr + base + lane, a_ub, [TILE])
        tle.dsa.copy(b_ptr + base + lane, b_ub, [TILE])
        av = tle.dsa.to_tensor(a_ub, writable=False).to(tl.int32)
        bv = tle.dsa.to_tensor(b_ub, writable=False).to(tl.int32)
        res = _gcd_small_compute(av, bv, all_true, FIXED_STEPS, MIN_VAL)
        o_ub = tle.dsa.to_buffer(res.to(o_ty), bind_buffer=a_ub)
        tle.dsa.copy(o_ub, o_ptr + base + lane, [TILE])

    rem = n - nfull.to(tl.int64) * TILE
    if (pid == 0) and (rem > 0):
        base = nfull.to(tl.int64) * TILE
        off = base + lane
        m = off < n
        av = tl.load(a_ptr + off, mask=m, other=0).to(tl.int32)
        bv = tl.load(b_ptr + off, mask=m, other=0).to(tl.int32)
        res = _gcd_small_compute(av, bv, m, FIXED_STEPS, MIN_VAL)
        tl.store(o_ptr + off, res.to(o_ty), mask=m)


@libentry()
@triton.jit(do_not_specialize=["n", "nfull", "base_tiles", "extra_tiles"])
def _gcd_wide_flat_tle_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    n,
    nfull,
    base_tiles,
    extra_tiles,
    TILE: tl.constexpr,
    IS_I64: tl.constexpr,
):
    pid = tl.program_id(0)
    my_tiles = base_tiles + tl.where(pid < extra_tiles, 1, 0)
    start_tile = pid.to(tl.int64) * base_tiles + tl.minimum(pid, extra_tiles).to(
        tl.int64
    )
    lane = tl.arange(0, TILE)
    a_ub = tle.dsa.alloc(
        [TILE], dtype=a_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    b_ub = tle.dsa.alloc(
        [TILE], dtype=b_ptr.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    o_ty = o_ptr.dtype.element_ty
    all_true = lane >= 0

    for t in range(my_tiles):
        base = (start_tile + t) * TILE
        tle.dsa.copy(a_ptr + base + lane, a_ub, [TILE])
        tle.dsa.copy(b_ptr + base + lane, b_ub, [TILE])
        av = tle.dsa.to_tensor(a_ub, writable=False)
        bv = tle.dsa.to_tensor(b_ub, writable=False)
        if IS_I64:
            res = _gcd_i64_compute(av, bv, all_true)
        else:
            res = _gcd_i32_compute(av, bv, all_true, 4, 6)
        o_ub = tle.dsa.to_buffer(res.to(o_ty), bind_buffer=a_ub)
        tle.dsa.copy(o_ub, o_ptr + base + lane, [TILE])

    rem = n - nfull.to(tl.int64) * TILE
    if (pid == 0) and (rem > 0):
        base = nfull.to(tl.int64) * TILE
        off = base + lane
        m = off < n
        av = tl.load(a_ptr + off, mask=m, other=0)
        bv = tl.load(b_ptr + off, mask=m, other=0)
        if IS_I64:
            res = _gcd_i64_compute(av, bv, m)
        else:
            res = _gcd_i32_compute(av, bv, m, 2, 3)
        tl.store(o_ptr + off, res.to(o_ty), mask=m)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nrow",
        "d1",
        "d2",
        "d3",
        "sa0",
        "sa1",
        "sa2",
        "sa3",
        "sb0",
        "sb1",
        "sb2",
        "sb3",
        "so0",
        "so1",
        "so2",
        "so3",
        "ncb",
        "base_tiles",
        "extra_tiles",
    ]
)
def _gcd_strided_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    nrow,
    d1,
    d2,
    d3,
    sa0,
    sa1,
    sa2,
    sa3,
    sb0,
    sb1,
    sb2,
    sb3,
    so0,
    so1,
    so2,
    so3,
    ncb,
    base_tiles,
    extra_tiles,
    BN: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    my_tiles = base_tiles + tl.where(pid < extra_tiles, 1, 0)
    start_tile = pid.to(tl.int64) * base_tiles + tl.minimum(pid, extra_tiles).to(
        tl.int64
    )
    cols = tl.arange(0, BN)
    o_ty = o_ptr.dtype.element_ty

    for step in range(my_tiles):
        t = start_tile + step
        row = t // ncb
        cb = t - row * ncb
        i2 = row % d2
        q = row // d2
        i1 = q % d1
        i0 = q // d1
        base_a = i0 * sa0 + i1 * sa1 + i2 * sa2
        base_b = i0 * sb0 + i1 * sb1 + i2 * sb2
        base_o = i0 * so0 + i1 * so1 + i2 * so2

        c = cb * BN
        cur = c + cols
        m = cur < d3
        cc = tl.minimum(cur, d3 - 1).to(tl.int64)

        av_raw = tl.load(a_ptr + base_a + cc * sa3, mask=m, other=0)
        bv_raw = tl.load(b_ptr + base_b + cc * sb3, mask=m, other=0)

        if MODE == 0:
            res = _gcd_small_compute(av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 7, 0)
        elif MODE == 1:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 7, -128
            )
        elif MODE == 2:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 12, -32768
            )
        elif MODE == 3:
            res = _gcd_i32_compute(av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 2, 3)
        else:
            res = _gcd_i64_compute(av_raw.to(tl.int64), bv_raw.to(tl.int64), m)

        tl.store(o_ptr + base_o + cc * so3, res.to(o_ty), mask=m)


def _same_storage_unsafe_overlap(out, tensor):
    """Return True if writing into `out` could corrupt unread elements of `tensor`."""
    if out.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
        return False
    # Identical flat contiguous layout at same offset is element-wise alias-safe.
    if (
        out.is_contiguous()
        and tensor.is_contiguous()
        and out.shape == tensor.shape
        and out.dtype == tensor.dtype
        and out.storage_offset() == tensor.storage_offset()
    ):
        return False
    return True


def _out_has_internal_overlap(out):
    """Return True if distinct logical positions in `out` alias the same address."""
    if out.numel() <= 1 or out.is_contiguous():
        return False
    nonzero = [(s, st) for s, st in zip(out.shape, out.stride()) if s > 1]
    if any(st == 0 for _, st in nonzero):
        return True
    nonzero.sort(key=lambda item: abs(item[1]))
    max_span = 0
    for s, st in nonzero:
        if abs(st) <= max_span:
            return True
        max_span += (s - 1) * abs(st)
    return False


def _launch_flat(a, b, out, promoted_dtype, num_cores):
    n = out.numel()
    a1 = a.reshape(-1)
    b1 = b.reshape(-1)
    o1 = out.reshape(-1)

    if promoted_dtype in (torch.uint8, torch.int8, torch.int16):
        tile = 512 if n < 16384 else 2048
        fixed_steps = 12 if promoted_dtype == torch.int16 else 7
        min_val = {
            torch.uint8: 0,
            torch.int8: -128,
            torch.int16: -32768,
        }[promoted_dtype]
        nfull = n // tile
        grid = min(num_cores, nfull) if nfull > 0 else 1
        base_tiles = nfull // grid
        extra_tiles = nfull - base_tiles * grid
        with torch_device_fn.device(out.device):
            _gcd_small_flat_tle_kernel[(grid,)](
                a1,
                b1,
                o1,
                n,
                nfull,
                base_tiles,
                extra_tiles,
                TILE=tile,
                FIXED_STEPS=fixed_steps,
                MIN_VAL=min_val,
            )
    else:
        is_i64 = promoted_dtype == torch.int64
        tile = 256 if is_i64 else (512 if n < 16384 else 2048)
        nfull = n // tile
        grid = min(num_cores, nfull) if nfull > 0 else 1
        base_tiles = nfull // grid
        extra_tiles = nfull - base_tiles * grid
        with torch_device_fn.device(out.device):
            _gcd_wide_flat_tle_kernel[(grid,)](
                a1,
                b1,
                o1,
                n,
                nfull,
                base_tiles,
                extra_tiles,
                TILE=tile,
                IS_I64=is_i64,
            )


def _launch_strided(a, b, out, promoted_dtype, num_cores):
    osh = out.shape
    a_v = a.expand(osh)
    b_v = b.expand(osh)

    keep = [i for i in range(len(osh)) if osh[i] != 1]
    if not keep:
        # 0-D or all-1 shape: single element
        sizes, sa, sb, so = [1], [0], [0], [0]
    else:
        sizes = [int(osh[i]) for i in keep]
        sa = [int(a_v.stride(i)) for i in keep]
        sb = [int(b_v.stride(i)) for i in keep]
        so = [int(out.stride(i)) for i in keep]

    cs, csa, csb, cso = [], [], [], []
    for k in range(len(sizes)):
        if (
            cs
            and csa[-1] == sa[k] * sizes[k]
            and csb[-1] == sb[k] * sizes[k]
            and cso[-1] == so[k] * sizes[k]
        ):
            cs[-1] *= sizes[k]
        else:
            cs.append(sizes[k])
            csa.append(sa[k])
            csb.append(sb[k])
            cso.append(so[k])

    if len(cs) > 4:
        # Peel outermost non-trivial dimension recursively without materializing copies.
        for idx in range(osh[0]):
            _launch_strided(
                a_v.select(0, idx),
                b_v.select(0, idx),
                out.select(0, idx),
                promoted_dtype,
                num_cores,
            )
        return

    while len(cs) < 4:
        cs.insert(0, 1)
        csa.insert(0, 0)
        csb.insert(0, 0)
        cso.insert(0, 0)

    d0, d1, d2, d3 = cs
    nrow = d0 * d1 * d2
    bn = 256 if promoted_dtype == torch.int64 else 512
    ncb = (d3 + bn - 1) // bn
    total_tiles = nrow * ncb
    grid = min(num_cores, total_tiles) if total_tiles > 0 else 1
    base_tiles = total_tiles // grid
    extra_tiles = total_tiles - base_tiles * grid
    mode = _MODE_BY_DTYPE[promoted_dtype]

    with torch_device_fn.device(out.device):
        _gcd_strided_kernel[(grid,)](
            a_v,
            b_v,
            out,
            nrow,
            d1,
            d2,
            d3,
            csa[0],
            csa[1],
            csa[2],
            csa[3],
            csb[0],
            csb[1],
            csb[2],
            csb[3],
            cso[0],
            cso[1],
            cso[2],
            cso[3],
            ncb,
            base_tiles,
            extra_tiles,
            BN=bn,
            MODE=mode,
        )


def gcd_out(self, other, *, out=None):
    logger.debug("GEMS_ASCEND GCD_OUT")
    if self.dtype not in _INT_DTYPES or other.dtype not in _INT_DTYPES:
        raise RuntimeError(
            f"gcd only supports integer dtypes, got {self.dtype} and {other.dtype}"
        )

    out_shape = torch.broadcast_shapes(self.shape, other.shape)
    promoted_dtype = torch.promote_types(self.dtype, other.dtype)

    if out is None:
        out = torch.empty(out_shape, dtype=promoted_dtype, device=self.device)
    else:
        if out.dtype not in _INT_DTYPES or not torch.can_cast(
            promoted_dtype, out.dtype
        ):
            raise RuntimeError(
                f"result type {promoted_dtype} can't be cast to the desired output type {out.dtype}"
            )
        if out.shape != out_shape:
            out.resize_(out_shape)

    if out.numel() == 0:
        return out

    need_tmp = (
        _same_storage_unsafe_overlap(out, self)
        or _same_storage_unsafe_overlap(out, other)
        or _out_has_internal_overlap(out)
    )
    target = (
        torch.empty(out_shape, dtype=out.dtype, device=out.device) if need_tmp else out
    )

    num_cores = _get_num_vector_cores(target.device)
    can_flat = (
        self.shape == out_shape
        and other.shape == out_shape
        and self.is_contiguous()
        and other.is_contiguous()
        and target.is_contiguous()
        and self.dtype == promoted_dtype
        and other.dtype == promoted_dtype
        and target.dtype == promoted_dtype
    )
    if can_flat:
        _launch_flat(self, other, target, promoted_dtype, num_cores)
    else:
        _launch_strided(self, other, target, promoted_dtype, num_cores)

    if need_tmp:
        out.copy_(target)
    return out
