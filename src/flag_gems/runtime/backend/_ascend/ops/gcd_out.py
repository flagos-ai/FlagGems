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

Architecture (3 dynamic kernels, 0 static shape constexpr, CANN 9.1.x & 9.2.1):
1. ``_gcd_flat_tle_kernel``: 1D contiguous FlagTree TLE kernel for all integer
   dtypes. Uses 0-while exact FP32 centered Euclidean (7 steps for 8-bit,
   12 steps for 16-bit) with fixed-step exact FP32 INT_MIN parity fixup for
   uint8/int8/int16, and single-while division-free pure-integer centered
   Euclidean (avoiding unsupported BiShengHIR ``vmodui``) for int32/int64.
2. ``_gcd_strided_kernel``: Universal dynamic 4D strided/broadcast/mixed-dtype
   and flat-tail kernel covering non-contiguous inputs, broadcasting, mixed
   integer dtypes, and strided outputs.
3. ``_gcd_intmin_fixup_kernel``: Async device-only cold-path fixup kernel for
   int32/int64 INT_MIN parity sign (exits in 0 loop iterations when no INT_MIN
   element was observed, avoiding host sync and keeping a single ``while`` per
   kernel for CANN 9.1.x BiShengIR compatibility).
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
_FLAG_STRIDE = 35  # [count, first_t, end_t, t_0..t_31] per CTA
_ZERO_FLAG_CPU = torch.zeros((4096,), dtype=torch.int32)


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
def _parity_small_fp32(other_safe, M_VAL: tl.constexpr, PARITY_STEPS: tl.constexpr):
    """Exact ATen sign (+1/-1) for gcd(2^W, k), 1 <= k < 2^W <= 32768 (0 while)."""
    af = other_safe.to(tl.float32)
    q0 = tl.floor(M_VAL / af)
    r = M_VAL - q0 * af
    sign = tl.full(other_safe.shape, 1, dtype=tl.int32)
    a = r
    b = af
    for _ in tl.static_range(PARITY_STEPS):
        act = a > 0.0
        a_safe = tl.maximum(a, 1.0)
        q = tl.floor(b / a_safe)
        rem = b - q * a
        sign = tl.where(act, -sign, sign)
        b = tl.where(act, a, b)
        a = tl.where(act, rem, 0.0)
    return sign


@triton.jit
def _gcd_small_compute(
    av,
    bv,
    valid_mask,
    FIXED_STEPS: tl.constexpr,
    MIN_VAL: tl.constexpr,
    PARITY_STEPS: tl.constexpr,
):
    """Pure FP32 centered Euclidean GCD for uint8/int8/int16 (0 while loops)."""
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
            sgn = _parity_small_fp32(other_safe, float(-MIN_VAL), PARITY_STEPS)
            spec_res = tl.where(both_or_zero, MIN_VAL, mag * sgn)
            res = tl.where(spec, spec_res, res)
    return res


@triton.jit
def _gcd_wide_hot_compute(
    av, bv, valid_mask, IS_I64: tl.constexpr, UNROLL: tl.constexpr
):
    """Single-while division-free pure-integer centered Euclidean for int32/int64."""
    min_val: tl.constexpr = -(1 << 63) if IS_I64 else -(1 << 31)
    w_ty: tl.constexpr = tl.int64 if IS_I64 else tl.int32

    min_a = valid_mask & (av == min_val)
    min_b = valid_mask & (bv == min_val)
    spec = min_a | min_b
    both_or_zero = (min_a & (min_b | (bv == 0))) | (min_b & (av == 0))
    need_par = spec & (~both_or_zero)

    ax = tl.where(min_a, 0, tl.abs(av))
    by = tl.where(min_b, 0, tl.abs(bv))
    u = tl.maximum(ax, by)
    v = tl.minimum(ax, by)

    while tl.sum((v > 0).to(tl.int32), axis=0) > 0:
        for _ in tl.static_range(UNROLL):
            v_safe = tl.maximum(v, 1)
            q = tl.maximum(
                ((u.to(tl.float32) * 0.998) / v_safe.to(tl.float32)).to(w_ty), 1
            )
            r = u - q * v
            r_c = tl.where(r <= v, tl.minimum(r, v - r), r)
            u_next = tl.maximum(v, r_c)
            v = tl.minimum(v, r_c)
            u = u_next

    res = tl.where(both_or_zero, min_val, u)
    has_need_par = tl.sum(need_par.to(tl.int32), axis=0) > 0
    return res, has_need_par


@libentry()
@triton.jit(do_not_specialize=["nfull", "base_tiles", "extra_tiles"])
def _gcd_flat_tle_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    flag_ptr,
    nfull,
    base_tiles,
    extra_tiles,
    TILE: tl.constexpr,
    MODE: tl.constexpr,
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

    cnt = 0
    first_t = my_tiles
    last_t = -1
    flag_base = pid * 35
    for t in range(my_tiles):
        base = (start_tile + t) * TILE
        tle.dsa.copy(a_ptr + base + lane, a_ub, [TILE])
        tle.dsa.copy(b_ptr + base + lane, b_ub, [TILE])
        av_raw = tle.dsa.to_tensor(a_ub, writable=False)
        bv_raw = tle.dsa.to_tensor(b_ub, writable=False)
        if MODE == 0:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), all_true, 7, 0, 0
            )
        elif MODE == 1:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), all_true, 7, -128, 10
            )
        elif MODE == 2:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), all_true, 12, -32768, 22
            )
        elif MODE == 3:
            res, has_par = _gcd_wide_hot_compute(av_raw, bv_raw, all_true, False, 4)
            if has_par:
                slot = tl.minimum(cnt, 31)
                tl.store(flag_ptr + flag_base + 3 + slot, t)
                cnt = cnt + 1
                first_t = tl.where(t < first_t, t, first_t)
                last_t = t
        else:
            res, has_par = _gcd_wide_hot_compute(av_raw, bv_raw, all_true, True, 1)
            if has_par:
                slot = tl.minimum(cnt, 31)
                tl.store(flag_ptr + flag_base + 3 + slot, t)
                cnt = cnt + 1
                first_t = tl.where(t < first_t, t, first_t)
                last_t = t
        o_ub = tle.dsa.to_buffer(res.to(o_ty), bind_buffer=a_ub)
        tle.dsa.copy(o_ub, o_ptr + base + lane, [TILE])

    if MODE >= 3:
        if cnt > 0:
            tl.store(flag_ptr + flag_base, cnt)
            tl.store(flag_ptr + flag_base + 1, first_t)
            tl.store(flag_ptr + flag_base + 2, last_t + 1)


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
    flag_ptr,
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

    cnt = 0
    first_t = my_tiles
    last_t = -1
    flag_base = pid * 35
    for step in range(my_tiles):
        t = start_tile + step
        row = t // ncb
        cb = t - row * ncb
        i2 = row % d2
        q = row // d2
        i1 = q % d1
        i0 = q // d1
        c = cb * BN
        base_a = i0 * sa0 + i1 * sa1 + i2 * sa2 + c * sa3
        base_b = i0 * sb0 + i1 * sb1 + i2 * sb2 + c * sb3
        base_o = i0 * so0 + i1 * so1 + i2 * so2 + c * so3
        m = (c + cols) < d3
        csafe = tl.where(m, cols, 0)

        av_raw = tl.load(a_ptr + base_a + csafe * sa3, mask=m, other=0)
        bv_raw = tl.load(b_ptr + base_b + csafe * sb3, mask=m, other=0)

        if MODE == 0:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 7, 0, 0
            )
        elif MODE == 1:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 7, -128, 10
            )
        elif MODE == 2:
            res = _gcd_small_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, 12, -32768, 22
            )
        elif MODE == 3:
            res, has_par = _gcd_wide_hot_compute(
                av_raw.to(tl.int32), bv_raw.to(tl.int32), m, False, 1
            )
            if has_par:
                slot = tl.minimum(cnt, 31)
                tl.store(flag_ptr + flag_base + 3 + slot, step)
                cnt = cnt + 1
                first_t = tl.where(step < first_t, step, first_t)
                last_t = step
        else:
            res, has_par = _gcd_wide_hot_compute(
                av_raw.to(tl.int64), bv_raw.to(tl.int64), m, True, 1
            )
            if has_par:
                slot = tl.minimum(cnt, 31)
                tl.store(flag_ptr + flag_base + 3 + slot, step)
                cnt = cnt + 1
                first_t = tl.where(step < first_t, step, first_t)
                last_t = step

        tl.store(o_ptr + base_o + csafe * so3, res.to(o_ty), mask=m)

    if MODE >= 3:
        if cnt > 0:
            tl.store(flag_ptr + flag_base, cnt)
            tl.store(flag_ptr + flag_base + 1, first_t)
            tl.store(flag_ptr + flag_base + 2, last_t + 1)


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
        "sub_per_tile",
    ]
)
def _gcd_intmin_fixup_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    flag_ptr,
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
    sub_per_tile,
    BN: tl.constexpr,
    IS_I64: tl.constexpr,
    IS_FLAT: tl.constexpr,
):
    """Cold-path async parity-sign fixup for int32/int64 INT_MIN elements."""
    pid = tl.program_id(0)
    flag_base = pid * 35
    cnt = tl.load(flag_ptr + flag_base)
    f_t = tl.load(flag_ptr + flag_base + 1)
    e_t = tl.load(flag_ptr + flag_base + 2)
    use_list = (cnt > 0) & (cnt <= 32)
    n_outer = tl.where(cnt <= 0, 0, tl.where(use_list, cnt, tl.maximum(e_t - f_t, 0)))
    total_steps = n_outer * sub_per_tile
    cta_start = pid.to(tl.int64) * base_tiles + tl.minimum(pid, extra_tiles).to(
        tl.int64
    )
    cols = tl.arange(0, BN)
    o_ty = o_ptr.dtype.element_ty
    w_ty: tl.constexpr = tl.int64 if IS_I64 else tl.int32
    min_val: tl.constexpr = -(1 << 63) if IS_I64 else -(1 << 31)
    m_minus_1: tl.constexpr = 9223372036854775807 if IS_I64 else 2147483647

    for step in range(total_steps):
        outer_idx = step // sub_per_tile
        sub_idx = step - outer_idx * sub_per_tile
        list_t = tl.load(flag_ptr + flag_base + 3 + outer_idx, mask=use_list, other=0)
        tile_local = tl.where(use_list, list_t, f_t + outer_idx)
        t = (cta_start + tile_local.to(tl.int64)) * sub_per_tile + sub_idx
        if IS_FLAT:
            c = t * BN
            m = (c + cols) < d3
            av = tl.load(a_ptr + c + cols, mask=m, other=0).to(w_ty)
            bv = tl.load(b_ptr + c + cols, mask=m, other=0).to(w_ty)
        else:
            row = t // ncb
            cb = t - row * ncb
            i2 = row % d2
            q = row // d2
            i1 = q % d1
            i0 = q // d1
            c = cb * BN
            base_a = i0 * sa0 + i1 * sa1 + i2 * sa2 + c * sa3
            base_b = i0 * sb0 + i1 * sb1 + i2 * sb2 + c * sb3
            base_o = i0 * so0 + i1 * so1 + i2 * so2 + c * so3
            m = (c + cols) < d3
            av = tl.load(a_ptr + base_a + cols * sa3, mask=m, other=0).to(w_ty)
            bv = tl.load(b_ptr + base_b + cols * sb3, mask=m, other=0).to(w_ty)

        min_a = m & (av == min_val)
        min_b = m & (bv == min_val)
        both_or_zero = (min_a & (min_b | (bv == 0))) | (min_b & (av == 0))
        need_par = (min_a | min_b) & (~both_or_zero)

        other_abs = tl.where(min_a, tl.abs(bv), tl.abs(av))
        other_safe = tl.where(need_par, other_abs, 1)
        pa = tl.where(need_par, (m_minus_1 - other_safe) + 1, 0)
        pb = tl.where(need_par, other_safe, 0)

        while tl.sum((pa > 0).to(tl.int32), axis=0) > 0:
            abs_pb = tl.abs(pb)
            in_p0 = (pa > 0) & (pa >= abs_pb)
            in_p1 = (pa > 0) & (pa < abs_pb)
            num = tl.where(in_p0, pa, abs_pb)
            den = tl.where(in_p0, abs_pb, pa)
            den_safe = tl.maximum(den, 1)
            qv = tl.maximum(
                ((num.to(tl.float32) * 0.998) / den_safe.to(tl.float32)).to(w_ty), 1
            )
            rem = num - qv * den
            p1_done = in_p1 & (rem <= den_safe)
            rem_clean = tl.where(rem == den_safe, 0, rem)
            neg_pb = pb < 0
            pb_flipped = tl.where(neg_pb, pa, 0 - pa)
            pb_kept = tl.where(neg_pb, 0 - rem, rem)
            pa_next = tl.where(in_p0, rem, tl.where(p1_done, rem_clean, pa))
            pb_next = tl.where(in_p1, tl.where(p1_done, pb_flipped, pb_kept), pb)
            pa = pa_next
            pb = pb_next

        if IS_FLAT:
            tl.store(o_ptr + c + cols, pb.to(o_ty), mask=pb != 0)
        else:
            tl.store(o_ptr + base_o + cols * so3, pb.to(o_ty), mask=pb != 0)


def _same_storage_unsafe_overlap(out, tensor, wide_fixup):
    """Return True if writing into `out` could corrupt unread elements of `tensor`."""
    if out.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
        return False
    # Wide dtypes may run a cold-path INT_MIN fixup pass reading original inputs.
    if wide_fixup:
        return True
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


def _can_parallel_store(nrow, cso, elem_bytes):
    """Return True when distinct CTAs never write into the same 32-byte line."""
    if nrow <= 1 and cso[3] == 1:
        return True
    if cso[3] != 1:
        return False
    align = max(1, 32 // elem_bytes)
    return all((s % align) == 0 for s in cso[:3])


def _alloc_zero_flag(grid, device):
    need = _FLAG_STRIDE * grid
    if need <= _ZERO_FLAG_CPU.numel():
        return _ZERO_FLAG_CPU[:need].to(device, non_blocking=True)
    return torch.zeros((need,), dtype=torch.int32).to(device, non_blocking=True)


def _launch_intmin_fixup_4d(
    a_v,
    b_v,
    out,
    flag,
    d0,
    d1,
    d2,
    d3,
    csa,
    csb,
    cso,
    promoted_dtype,
    grid,
    base_tiles,
    extra_tiles,
    sub_per_tile,
    is_flat=False,
):
    is_i64 = promoted_dtype == torch.int64
    bn = 128
    nrow = d0 * d1 * d2
    ncb = (d3 + bn - 1) // bn
    with torch_device_fn.device(out.device):
        _gcd_intmin_fixup_kernel[(grid,)](
            a_v,
            b_v,
            out,
            flag,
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
            sub_per_tile,
            BN=bn,
            IS_I64=is_i64,
            IS_FLAT=is_flat,
            multibuffer=False,
        )


def _launch_flat(a, b, out, promoted_dtype, num_cores):
    n = out.numel()
    a1 = a.reshape(-1)
    b1 = b.reshape(-1)
    o1 = out.reshape(-1)
    mode = _MODE_BY_DTYPE[promoted_dtype]
    is_wide = promoted_dtype in (torch.int32, torch.int64)
    tile = 256 if promoted_dtype == torch.int64 else (512 if n < 16384 else 2048)
    nfull = n // tile

    if nfull > 0:
        grid = min(num_cores, nfull)
        base_tiles = nfull // grid
        extra_tiles = nfull - base_tiles * grid
        flag = _alloc_zero_flag(grid, out.device) if is_wide else o1
        with torch_device_fn.device(out.device):
            _gcd_flat_tle_kernel[(grid,)](
                a1,
                b1,
                o1,
                flag,
                nfull,
                base_tiles,
                extra_tiles,
                TILE=tile,
                MODE=mode,
            )
        if is_wide:
            _launch_intmin_fixup_4d(
                a1,
                b1,
                o1,
                flag,
                1,
                1,
                1,
                nfull * tile,
                [0, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 0, 1],
                promoted_dtype,
                grid,
                base_tiles,
                extra_tiles,
                tile // 128,
                is_flat=True,
            )

    tail_start = nfull * tile
    if tail_start < n:
        _launch_strided(
            a1[tail_start:],
            b1[tail_start:],
            o1[tail_start:],
            promoted_dtype,
            num_cores,
        )


def _launch_strided(a, b, out, promoted_dtype, num_cores):
    osh = out.shape
    a_v = a.expand(osh)
    b_v = b.expand(osh)
    # Ascend's strided kernel accepts zero strides for ordinary views, but a
    # fully broadcast scalar can be misread when the row is coalesced. Make
    # broadcasted operands contiguous before deriving runtime strides.
    if any(stride == 0 for stride in a_v.stride()) and a_v.numel() > 1:
        a_v = a_v.contiguous()
    if any(stride == 0 for stride in b_v.stride()) and b_v.numel() > 1:
        b_v = b_v.contiguous()

    keep = [i for i in range(len(osh)) if osh[i] != 1]
    if not keep:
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
            # The coalesced dimension now uses the innermost stride.  Keeping
            # the outer stride here makes a broadcasted scalar against a
            # contiguous tensor index past the end of the allocation.
            csa[-1], csb[-1], cso[-1] = sa[k], sb[k], so[k]
        else:
            cs.append(sizes[k])
            csa.append(sa[k])
            csb.append(sb[k])
            cso.append(so[k])

    if len(cs) > 4:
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
    bn = 128
    ncb = (d3 + bn - 1) // bn
    total_tiles = nrow * ncb
    max_grid = num_cores if _can_parallel_store(nrow, cso, out.element_size()) else 1
    grid = min(max_grid, total_tiles) if total_tiles > 0 else 1
    base_tiles = total_tiles // grid
    extra_tiles = total_tiles - base_tiles * grid
    mode = _MODE_BY_DTYPE[promoted_dtype]
    is_wide = promoted_dtype in (torch.int32, torch.int64)
    flag = _alloc_zero_flag(grid, out.device) if is_wide else out

    with torch_device_fn.device(out.device):
        _gcd_strided_kernel[(grid,)](
            a_v,
            b_v,
            out,
            flag,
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
            multibuffer=False,
        )

    if is_wide:
        _launch_intmin_fixup_4d(
            a_v,
            b_v,
            out,
            flag,
            d0,
            d1,
            d2,
            d3,
            csa,
            csb,
            cso,
            promoted_dtype,
            grid,
            base_tiles,
            extra_tiles,
            1,
        )


def gcd_out(self, other, *, out=None):
    logger.debug("GEMS_ASCEND GCD_OUT")
    if self.device != other.device:
        raise RuntimeError("gcd_out expects self and other on the same device")
    if out is not None and out.device != self.device:
        raise RuntimeError("gcd_out expects out on the same device as self")
    if self.dtype not in _INT_DTYPES or other.dtype not in _INT_DTYPES:
        raise RuntimeError(
            f"gcd only supports integer dtypes, got {self.dtype} and {other.dtype}"
        )

    out_shape = torch.broadcast_shapes(self.shape, other.shape)
    promoted_dtype = torch.promote_types(self.dtype, other.dtype)

    resize_out = False
    alias_before_resize = False
    if out is None:
        out = torch.empty(out_shape, dtype=promoted_dtype, device=self.device)
    else:
        if out.dtype not in _INT_DTYPES or not torch.can_cast(
            promoted_dtype, out.dtype
        ):
            raise RuntimeError(
                f"result type {promoted_dtype} can't be cast to the desired output type {out.dtype}"
            )
        resize_out = tuple(out.shape) != tuple(out_shape)
        if resize_out:
            # Check storage aliasing while input metadata is still intact.
            alias_before_resize = _same_storage_unsafe_overlap(
                out, self, promoted_dtype in (torch.int32, torch.int64)
            ) or _same_storage_unsafe_overlap(
                out, other, promoted_dtype in (torch.int32, torch.int64)
            )
            # A shape-changing ``out=self`` or ``out=other`` call must retain
            # the original input metadata until the broadcast result is
            # computed, even when the current flat layouts are identical.
            alias_before_resize = alias_before_resize or out is self or out is other

    if resize_out and not alias_before_resize:
        out.resize_(out_shape)
        resize_out = False

    if out.numel() == 0:
        if resize_out:
            out.resize_(out_shape)
        return out

    is_wide = promoted_dtype in (torch.int32, torch.int64)
    need_tmp = (
        alias_before_resize
        or _same_storage_unsafe_overlap(out, self, is_wide)
        or _same_storage_unsafe_overlap(out, other, is_wide)
        or _out_has_internal_overlap(out)
        or (is_wide and not out.is_contiguous())
    )
    target = (
        torch.empty(out_shape, dtype=out.dtype, device=out.device) if need_tmp else out
    )

    # A shape-changing alias must be computed before resize_ mutates the
    # input's shape/strides.  Use a separate target and resize only afterwards.
    if resize_out and alias_before_resize:
        target = torch.empty(out_shape, dtype=out.dtype, device=out.device)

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

    if resize_out:
        out.resize_(out_shape)
    if need_tmp or resize_out:
        out.copy_(target)
    return out
