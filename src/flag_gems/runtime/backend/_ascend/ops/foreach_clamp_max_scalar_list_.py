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

"""In-place Ascend clamp for aten::_foreach_clamp_max_.ScalarList.

Disjoint dense tensors may be traversed in storage order. Repeated storage
is processed in list order, and sparse views use a separate stride walker.
"""

import logging
import math
import numbers
import struct
from contextlib import nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.foreach import _device_meta, is_flat_addressable

logger = logging.getLogger(__name__)

_MAX_SLOTS = 16
_MAX_DIMS = 8
_STREAM_TILE = 4096
_SHORT_TILE = _STREAM_TILE // 4
_INT32_MAX = (1 << 31) - 1

_INT_LIMITS = {
    torch.uint8: (0, 255),
    torch.int8: (-128, 127),
    torch.int16: (-32768, 32767),
    torch.int32: (-2147483648, 2147483647),
    torch.int64: (-(1 << 63), (1 << 63) - 1),
}

_IS_CONTIGUOUS = torch.Tensor.is_contiguous
_NUMEL = torch.Tensor.numel

_HOMO_DNS = [f"{name}{i}" for name in ("p", "s") for i in range(_MAX_SLOTS)] + [
    "n",
    "tiles_per_tensor",
    "num_groups",
]
_STRIDED_DNS = (
    ["s", "batch", "total_rows", "inner_len", "inner_st", "n_col_tiles", "outer_nd"]
    + [f"d{i}" for i in range(7)]
    + [f"t{i}" for i in range(7)]
)


def _device_guard(device):
    if device.index == torch_device_fn.current_device():
        return nullcontext()
    return torch_device_fn.device(device)


@lru_cache(maxsize=None)
def _num_vector_cores(device):
    """Use the target device's vector engine count and the backend grid limit."""
    props = torch_device_fn.get_device_properties(device)
    return min(props.vector_core_num, get_codegen_config().max_grid_size[0])


# ---------------------------------------------------------------------------
# Device helpers & 3 unified dynamic kernels
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_op(
    x,
    sv,
    STRICT_ZERO: tl.constexpr,
    IS_FP64_BITS: tl.constexpr = False,
    scalar_tail=True,
):
    if IS_FP64_BITS:
        # Ascend 910B lacks native fp64 vector load-pad/vcmp/vmin; tensors arrive
        # zero-copy viewed as int64 with IEEE-754 binary64 bit patterns.
        mask_abs = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
        exp_inf = tl.full((), 0x7FF0000000000000, tl.int64)
        zero_i64 = tl.full((), 0, tl.int64)
        x_nan = (x & mask_abs) > exp_inf
        s_nan = (sv & mask_abs) > exp_inf
        kx = tl.where(x < zero_i64, x ^ mask_abs, x)
        ks = tl.where(sv < zero_i64, sv ^ mask_abs, sv)
        greater = kx > ks
        if STRICT_ZERO:
            tied = ((x | sv) & mask_abs) == 0
            greater = greater & ~(tied & scalar_tail)
        return tl.where(x_nan, x, tl.where(s_nan | greater, sv, x))
    elif tl.constexpr(x.dtype.is_floating()):
        if STRICT_ZERO:
            # AArch64 ATen vector minimum orders -0 before +0. Its scalar
            # tail preserves the input on ties. Neither changes NaN propagation.
            out = tl.minimum(x, sv, propagate_nan=tl.PropagateNan.ALL)
            tied = (x == 0.0) & (sv.to(tl.float32) == 0.0)
            return tl.where(tied & scalar_tail, x, out).to(x.dtype)
        else:
            return tl.minimum(x, sv, propagate_nan=tl.PropagateNan.ALL).to(x.dtype)
    elif x.dtype == tl.int8 or x.dtype == tl.uint8:
        return tl.minimum(x.to(tl.int16), sv.to(tl.int16)).to(x.dtype)
    else:
        return tl.minimum(x, sv).to(x.dtype)


# ---- Kernel 1: Homogeneous 8/16-slot persistent 8-way ping-pong ----


@triton.jit
def _pingpong8_body(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    n,
    t_lo,
    t_hi,
    BLOCK: tl.constexpr,
    ADJACENT: tl.constexpr,
    I64: tl.constexpr,
):
    dt = p0.dtype.element_ty
    v0, v1, v2, v3 = s0.to(dt), s1.to(dt), s2.to(dt), s3.to(dt)
    v4, v5, v6, v7 = s4.to(dt), s5.to(dt), s6.to(dt), s7.to(dt)
    base = tl.arange(0, BLOCK).to(tl.int64) if I64 else tl.arange(0, BLOCK)
    # A single stream interleaves adjacent blocks. Its remainder runs on
    # separate workers. Lists interleave one block per tensor instead.
    full_end = t_hi if ADJACENT else tl.minimum(t_hi, n // BLOCK)
    for t_idx in range(t_lo, full_end):
        ti = t_idx.to(tl.int64) if I64 else t_idx
        offs = ti * (8 * BLOCK if ADJACENT else BLOCK) + base
        x0 = tl.load(p0 + offs)
        x1 = tl.load(p1 + offs)
        tl.store(p0 + offs, _clamp_op(x0, v0, False))
        x2 = tl.load(p2 + offs)
        tl.store(p1 + offs, _clamp_op(x1, v1, False))
        x3 = tl.load(p3 + offs)
        tl.store(p2 + offs, _clamp_op(x2, v2, False))
        x4 = tl.load(p4 + offs)
        tl.store(p3 + offs, _clamp_op(x3, v3, False))
        x5 = tl.load(p5 + offs)
        tl.store(p4 + offs, _clamp_op(x4, v4, False))
        x6 = tl.load(p6 + offs)
        tl.store(p5 + offs, _clamp_op(x5, v5, False))
        x7 = tl.load(p7 + offs)
        tl.store(p6 + offs, _clamp_op(x6, v6, False))
        tl.store(p7 + offs, _clamp_op(x7, v7, False))
    if ADJACENT:
        return
    if full_end < t_hi:
        ti = full_end.to(tl.int64) if I64 else full_end
        offs = ti * BLOCK + base
        m = offs < n
        tl.store(p0 + offs, _clamp_op(tl.load(p0 + offs, mask=m), v0, False), mask=m)
        tl.store(p1 + offs, _clamp_op(tl.load(p1 + offs, mask=m), v1, False), mask=m)
        tl.store(p2 + offs, _clamp_op(tl.load(p2 + offs, mask=m), v2, False), mask=m)
        tl.store(p3 + offs, _clamp_op(tl.load(p3 + offs, mask=m), v3, False), mask=m)
        tl.store(p4 + offs, _clamp_op(tl.load(p4 + offs, mask=m), v4, False), mask=m)
        tl.store(p5 + offs, _clamp_op(tl.load(p5 + offs, mask=m), v5, False), mask=m)
        tl.store(p6 + offs, _clamp_op(tl.load(p6 + offs, mask=m), v6, False), mask=m)
        tl.store(p7 + offs, _clamp_op(tl.load(p7 + offs, mask=m), v7, False), mask=m)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=_HOMO_DNS)
def _clamp_homo_pingpong_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    s8,
    s9,
    s10,
    s11,
    s12,
    s13,
    s14,
    s15,
    n,
    tiles_per_tensor,
    num_groups,
    BLOCK: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_work = num_groups * tiles_per_tensor
    if I64:
        total_work = total_work.to(tl.int64)
    lo_g = (pid * total_work) // num_progs
    hi_g = ((pid + 1) * total_work) // num_progs
    # Grid size never exceeds total work. Worker ranges are nonempty.
    a = lo_g
    b = tl.minimum(hi_g, tiles_per_tensor)
    if a < b:
        _pingpong8_body(
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            n,
            a,
            b,
            BLOCK,
            False,
            I64,
        )
    if num_groups > 1:
        a = tl.maximum(lo_g, tiles_per_tensor)
        b = hi_g
        if a < b:
            _pingpong8_body(
                p8,
                p9,
                p10,
                p11,
                p12,
                p13,
                p14,
                p15,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                s15,
                n,
                a - tiles_per_tensor,
                b - tiles_per_tensor,
                BLOCK,
                False,
                I64,
            )


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["exemplar", "meta", "count", "p1", "p2", "p3"])
def _clamp_packed_kernel(
    exemplar,
    meta,
    count,
    BLOCK: tl.constexpr,
    STRICT_ZERO: tl.constexpr,
    IS_FP64_BITS: tl.constexpr,
    p1=None,
    p2=None,
    p3=None,
):
    """Process disjoint spans described by one scalar or by a device table."""
    # A single scalar describes a long, uniform span. A pointer describes
    # a list of potentially unequal spans and individual clamp bounds.
    if tl.constexpr(not meta.dtype.is_ptr()):
        # Four independent pointer arguments let Ascend pipeline loads and
        # stores. All four denote the same base. The spans are disjoint.
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        tiles = count // (8 * BLOCK)
        _pingpong8_body(
            exemplar,
            p1 + BLOCK,
            p2 + 2 * BLOCK,
            p3 + 3 * BLOCK,
            exemplar + 4 * BLOCK,
            p1 + 5 * BLOCK,
            p2 + 6 * BLOCK,
            p3 + 7 * BLOCK,
            meta,
            meta,
            meta,
            meta,
            meta,
            meta,
            meta,
            meta,
            count,
            pid * tiles // grid,
            (pid + 1) * tiles // grid,
            BLOCK,
            True,
            tl.constexpr(count.dtype == tl.int64),
        )
        # Distribute up to seven whole blocks and one partial block.
        lane = tl.arange(0, BLOCK)
        for j in range(tiles * 8 + pid, (count - 1) // BLOCK + 1, grid):
            extra = j * BLOCK + lane
            x = tl.load(exemplar + extra, mask=extra < count)
            sv = meta.to(exemplar.dtype.element_ty)
            tl.store(exemplar + extra, _clamp_op(x, sv, False), mask=extra < count)
    else:
        lanes = tl.arange(0, BLOCK)
        for i in range(tl.program_id(0), count, tl.num_programs(0)):
            addr = tl.load(meta + 3 * i)
            length = tl.load(meta + 3 * i + 1).to(tl.int32)
            bits = tl.load(meta + 3 * i + 2)
            ptr = addr.to(tl.pointer_type(exemplar.dtype.element_ty))
            if tl.constexpr(exemplar.dtype.element_ty.is_floating()):
                sv = (
                    bits.to(tl.int32)
                    .to(tl.float32, bitcast=True)
                    .to(exemplar.dtype.element_ty)
                )
            else:
                sv = bits.to(exemplar.dtype.element_ty)
            full = length // BLOCK
            for j in range(0, full // 2):
                a = (2 * j) * BLOCK + lanes
                b = a + BLOCK
                x = tl.load(ptr + a)
                y = tl.load(ptr + b)
                tl.store(ptr + a, _clamp_op(x, sv, False, IS_FP64_BITS))
                tl.store(ptr + b, _clamp_op(y, sv, False, IS_FP64_BITS))
            if full % 2 != 0:
                off = (full - 1) * BLOCK + lanes
                x = tl.load(ptr + off)
                tl.store(ptr + off, _clamp_op(x, sv, False, IS_FP64_BITS))
            if length % BLOCK != 0:
                off = full * BLOCK + lanes
                mask = off < length
                x = tl.load(ptr + off, mask=mask)
                if STRICT_ZERO:
                    # All interior splits are aligned. Only the last incomplete
                    # 32-byte vector of a dense tensor uses ATen scalar semantics.
                    width: tl.constexpr = (
                        256 // exemplar.dtype.element_ty.primitive_bitwidth
                    )
                    tail = off >= length - length % width
                    out = _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS, tail)
                else:
                    out = _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS)
                tl.store(ptr + off, out, mask=mask)


# ---- Kernel 3: Unified persistent strided kernel (1D / 2D / N-D) ----


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=_STRIDED_DNS)
def _clamp_strided_persist_kernel(
    exemplar,
    addresses,
    s,
    batch,
    total_rows,
    inner_len,
    inner_st,
    n_col_tiles,
    outer_nd,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    BLOCK: tl.constexpr,
    CONTIG_INNER: tl.constexpr,
    SPAN_DMA: tl.constexpr,
    STRICT_ZERO: tl.constexpr,
    IS_FP64_BITS: tl.constexpr = False,
):
    """Unified persistent kernel for arbitrary non-contiguous strided views."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    sv = s.to(exemplar.dtype.element_ty)
    per_tensor = total_rows.to(tl.int64) * n_col_tiles
    total_work = per_tensor * batch
    w_lo = (pid * total_work) // num_progs
    w_hi = ((pid + 1) * total_work) // num_progs
    if w_lo >= w_hi:
        return
    col_base_i32 = tl.arange(0, BLOCK)

    st_i64 = inner_st.to(tl.int64)
    span_pow2_sel = (col_base_i32 & (inner_st - 1)) == 0
    is_pow2_st = (inner_st & (inner_st - 1)) == 0
    first = w_lo // per_tensor
    last = (w_hi - 1) // per_tensor
    for index in range(first, last + 1):
        p = tl.load(addresses + index).to(tl.pointer_type(exemplar.dtype.element_ty))
        shift = index * per_tensor
        lo = tl.maximum(w_lo - shift, 0)
        hi = tl.minimum(w_hi - shift, per_tensor)
        for w in range(lo, hi):
            r = w // n_col_tiles
            ct = w % n_col_tiles
            rem = r.to(tl.int64)
            row_off = tl.zeros((), dtype=tl.int64)
            if outer_nd > 0:
                row_off += (rem % d0) * t0
                rem = rem // d0
            if outer_nd > 1:
                row_off += (rem % d1) * t1
                rem = rem // d1
            if outer_nd > 2:
                row_off += (rem % d2) * t2
                rem = rem // d2
            if outer_nd > 3:
                row_off += (rem % d3) * t3
                rem = rem // d3
            if outer_nd > 4:
                row_off += (rem % d4) * t4
                rem = rem // d4
            if outer_nd > 5:
                row_off += (rem % d5) * t5
                rem = rem // d5
            if outer_nd > 6:
                row_off += (rem % d6) * t6
            start = ct.to(tl.int64) * BLOCK
            m = col_base_i32 < tl.minimum(inner_len - start, BLOCK).to(tl.int32)
            if CONTIG_INNER:
                ptr = p + row_off + start + col_base_i32
                x = tl.load(ptr, mask=m)
                if STRICT_ZERO:
                    width: tl.constexpr = 256 // p.dtype.element_ty.primitive_bitwidth
                    tail = start + col_base_i32 >= inner_len - inner_len % width
                    out = _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS, tail)
                else:
                    out = _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS)
                tl.store(ptr, out, mask=m)
            elif SPAN_DMA:
                ptr = p + row_off + start + col_base_i32
                if is_pow2_st:
                    sel = span_pow2_sel
                else:
                    cols_i32 = ct.to(tl.int32) * BLOCK + col_base_i32
                    sel = (cols_i32 - (cols_i32 // inner_st) * inner_st) == 0
                x = tl.load(ptr, mask=m)
                clamped = _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS)
                tl.store(ptr, tl.where(sel, clamped, x), mask=m)
            else:
                ptr = p + row_off + (start + col_base_i32) * st_i64
                x = tl.load(ptr, mask=m)
                tl.store(ptr, _clamp_op(x, sv, STRICT_ZERO, IS_FP64_BITS), mask=m)


# ---------------------------------------------------------------------------
# Host helpers: exact ATen validation, scalar wrapping, layout normalization
# ---------------------------------------------------------------------------


def _to_fp16(v):
    if math.isnan(v) or math.isinf(v):
        return v
    if abs(v) > 65504.0:
        raise RuntimeError(
            "value cannot be converted to type c10::Half without overflow"
        )
    return float(struct.unpack("e", struct.pack("e", v))[0])


def _to_bf16(v):
    if math.isnan(v) or math.isinf(v):
        return v
    if abs(v) > torch.finfo(torch.bfloat16).max:
        raise RuntimeError("value cannot be converted to BFloat16 without overflow")
    try:
        bits = struct.unpack("I", struct.pack("f", v))[0]
    except OverflowError:
        raise RuntimeError(
            "value cannot be converted to type c10::BFloat16 without overflow"
        ) from None
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return float(struct.unpack("f", struct.pack("I", bits))[0])


def _to_fp32(v):
    if math.isnan(v) or math.isinf(v):
        return v
    try:
        return float(struct.unpack("f", struct.pack("f", v))[0])
    except OverflowError:
        raise RuntimeError(
            "value cannot be converted to type float without overflow"
        ) from None


def _validate_and_wrap_scalar(value, dtype):
    """Validate ATen in-place scalar semantics and pre-round to target dtype."""
    if dtype is torch.bool:
        raise RuntimeError("\"foreach\" not implemented for 'Bool'")
    if isinstance(value, torch.Tensor):
        value = bool(value.item()) if value.dtype is torch.bool else value.item()

    if dtype.is_complex:
        raise RuntimeError("clamp_max is not implemented for complex tensors")
    if dtype.is_floating_point:
        v = float(value)
        if math.isinf(v):
            res = (v, v > 0.0)
        elif dtype is torch.float16:
            res = (_to_fp16(v), False)
        elif dtype is torch.bfloat16:
            res = (_to_bf16(v), False)
        elif dtype is torch.float32:
            res = (_to_fp32(v), False)
        else:
            res = (v, False)
    else:
        if isinstance(value, float):
            raise RuntimeError(
                f"result type Float can't be cast to the desired output type {dtype}"
            )
        iv = int(value)
        lo, hi = _INT_LIMITS[dtype]
        if iv < lo or iv > hi:
            raise RuntimeError(
                f"value cannot be converted to type {dtype} without overflow"
            )
        res = (iv, iv == hi)

    return res


def _scalar_list(scalars, count):
    if isinstance(scalars, (list, tuple)):
        vals = scalars
    elif isinstance(scalars, torch.Tensor):
        if scalars.numel() == 1:
            return [scalars.item()] * count
        vals = list(scalars.reshape(-1).tolist())
    elif isinstance(scalars, (numbers.Number, bool)):
        return [scalars] * count
    else:
        vals = list(scalars)
    if len(vals) != count:
        raise RuntimeError(
            "Tensor list must have same number of elements as scalar list, "
            f"got {count} and {len(vals)}"
        )
    return vals


def _collapse_strided_dims(shape, strides):
    """Drop size-1 dims, order ascending by stride, and coalesce adjacent dense dims."""
    dims = [(int(sz), int(st)) for sz, st in zip(shape, strides) if int(sz) != 1]
    if not dims:
        return [(1, 1)]
    dims.sort(key=lambda p: p[1])
    merged = [dims[0]]
    for sz, st in dims[1:]:
        psz, pst = merged[-1]
        if st == pst * psz:
            merged[-1] = (psz * sz, pst)
        else:
            merged.append((sz, st))
    return merged


def _next_pow2(x, lo=256, hi=16384):
    p = lo
    while p < x and p < hi:
        p <<= 1
    return p


def _fp64_to_i64(v):
    return struct.unpack("q", struct.pack("d", float(v)))[0]


# ---------------------------------------------------------------------------
# Dynamic launchers
# ---------------------------------------------------------------------------


def _launch_homo_pingpong(ts, ss, num_cores):
    """Persistent 8-way ping-pong launch for 8 or 16 equal-sized flat tensors."""
    t0 = ts[0]
    n = _NUMEL(t0)
    i64 = n > _INT32_MAX
    num_groups = len(ts) // 8
    # The short pipeline is selected only for complete small tiles.
    # Long streams can end in a partial tile and keep their mask.
    blk = _SHORT_TILE if n <= _STREAM_TILE else _STREAM_TILE

    tpt = -(-n // blk)
    grid = (min(num_groups * tpt, num_cores),)
    p_args = list(ts) if num_groups == 2 else list(ts) + [t0] * 8
    s_args = list(ss) if num_groups == 2 else list(ss) + [ss[0]] * 8
    with _device_guard(t0.device):
        _clamp_homo_pingpong_kernel[grid](
            *p_args,
            *s_args,
            n,
            tpt,
            num_groups,
            BLOCK=blk,
            I64=i64,
            multibuffer=False,
        )


@lru_cache(maxsize=8)
def _packed_descriptors(dtype, block, num_cores, addrs, sizes, ss):
    """Memoize only immutable host fields, never a tensor or compiled kernel."""
    total = sum(sizes)
    itemsize = dtype.itemsize
    fp64 = dtype is torch.float64
    rows = []
    # If one uniform span per tensor leaves some workers idle, but two
    # require a second wave, cut the concatenated work at equal intervals.
    # Keep zero-sensitive and integer descriptors independently aligned.
    uniform = min(sizes) == max(sizes)
    stripe = (
        num_cores // 2 < len(sizes) < num_cores
        and block == 16384
        and block <= min(sizes) <= (1 << 30)
        and uniform
    )
    # A rounded-down worker share can give a large tensor an oversized
    # span. Cap unequal spans at one worker's mean load, in whole blocks.
    budget = -(-total // (num_cores * block)) * block
    max_span = (1 << 30) if uniform else min(1 << 30, budget)
    for i, (addr, n, s) in enumerate(zip(addrs, sizes, ss)):
        if fp64:
            bits = _fp64_to_i64(s)
        elif dtype.is_floating_point:
            bits = struct.unpack("i", struct.pack("f", s))[0]
        else:
            bits = s
        if stripe:
            # Round cuts relative to each tensor. Carrying the previous
            # tensor's odd tail into the next address misaligns its DMA.
            align = block // 4
            first = i * num_cores // len(sizes)
            last = (i + 1) * num_cores // len(sizes)
            cursor = 0
            for j in range(first + 1, last + 1):
                target = total * j // num_cores - i * n
                cut = (target + align // 2) // align * align
                if cursor < cut < n:
                    rows.append((addr + cursor * itemsize, cut - cursor, bits))
                    cursor = cut
            rows.append((addr + cursor * itemsize, n - cursor, bits))
            continue
        bias = 0 if uniform else total // 2
        parts = max(1, (n * num_cores + bias) // total)
        # Align split points to a DMA boundary, keep local offsets signed i32.
        align = block if n >= parts * block else 128
        step = min(-(-n // (parts * align)) * align, max_span)
        for offset in range(0, n, step):
            rows.append((addr + offset * itemsize, min(n - offset, step), bits))
    if len(rows) > num_cores:
        rows.sort(key=lambda r: -r[1])
        # Pair the shortest spans with the busiest workers in successive waves.
        if len(rows) < 2 * num_cores:
            rows[:num_cores] = reversed(rows[:num_cores])
        else:
            for start in range(num_cores, len(rows), 2 * num_cores):
                rows[start : start + num_cores] = reversed(
                    rows[start : start + num_cores]
                )
    return tuple(v for row in rows for v in row)


def _launch_packed(ts, ss, num_cores):
    """Split large tensors between workers and balance short tails across them."""
    t0 = ts[0]
    dtype = t0.dtype
    itemsize = dtype.itemsize
    fp64 = dtype is torch.float64
    strict = dtype.is_floating_point and 0.0 in ss
    block = 16384 if itemsize <= 4 else 1024
    if strict or not dtype.is_floating_point:
        block = min(block, 2048)
    # Read addresses and extents again on every call. Float equality in
    # Python conflates signed zeros, so those descriptors must be built fresh.
    build = _packed_descriptors.__wrapped__ if strict else _packed_descriptors
    fields = build(
        dtype,
        block,
        num_cores,
        tuple(t.data_ptr() for t in ts),
        tuple(map(_NUMEL, ts)),
        tuple(ss),
    )
    count = len(fields) // 3
    with _device_guard(t0.device):
        meta = _device_meta(fields, t0.device)
        _clamp_packed_kernel[(min(count, num_cores),)](
            t0.view(torch.int64) if fp64 else t0,
            meta,
            count,
            BLOCK=block,
            STRICT_ZERO=strict,
            IS_FP64_BITS=fp64,
            multibuffer=False,
        )


def _launch_strided(ts, s, num_cores):
    """Unified non-contiguous strided launcher supporting arbitrary rank and size."""
    t = ts[0]
    n = _NUMEL(t)
    if n == 0:
        return
    dtype = t.dtype
    itemsize = dtype.itemsize
    is_fp64 = dtype is torch.float64
    dims = _collapse_strided_dims(t.shape, t.stride())
    nd = len(dims)

    if nd > _MAX_DIMS:
        for idx in range(t.shape[0]):
            _launch_strided([x[idx] for x in ts], s, num_cores)
        return

    inner_sz, inner_st = dims[0]
    outer = dims[1:]
    outer_nd = len(outer)
    total_rows = 1
    for sz, _ in outer:
        total_rows *= sz

    contig_inner = inner_st == 1
    span_len_cand = (inner_sz - 1) * inner_st + 1
    span_dma = (
        not contig_inner
        and inner_st <= 4
        and inner_sz >= 16
        and itemsize <= 4
        and span_len_cand <= _INT32_MAX
    )
    if span_dma:
        # Include holes in each lower-dimensional span. Two outer strides
        # may both exceed a row yet differ by just one element.
        covered = span_len_cand
        for size, stride in outer:
            if stride < covered:
                span_dma = False
                break
            covered += (size - 1) * stride
    if contig_inner:
        inner_len = inner_sz
        max_blk = 4096 if itemsize <= 4 else 1024
        blk = _next_pow2(inner_len, lo=256, hi=max_blk)
    elif span_dma:
        inner_len = span_len_cand
        max_blk = 2048 if (dtype is torch.bfloat16 or itemsize == 4 or s == 0) else 4096
        blk = _next_pow2(inner_len, lo=256, hi=max_blk)
    else:
        inner_len = inner_sz
        blk = 1024 if itemsize <= 4 else 512

    n_col_tiles = -(-inner_len // blk)
    total_work = total_rows * n_col_tiles * len(ts)

    d = [sz for sz, _ in outer] + [1] * (7 - outer_nd)
    st = [stride for _, stride in outer] + [0] * (7 - outer_nd)
    t_arg = t.view(torch.int64) if is_fp64 else t
    s_arg = _fp64_to_i64(s) if is_fp64 else s
    grid = (min(total_work, num_cores),)
    with _device_guard(t.device):
        addresses = _device_meta([x.data_ptr() for x in ts], t.device)
        _clamp_strided_persist_kernel[grid](
            t_arg,
            addresses,
            s_arg,
            len(ts),
            total_rows,
            inner_len,
            inner_st,
            n_col_tiles,
            outer_nd,
            *d,
            *st,
            BLOCK=blk,
            CONTIG_INNER=contig_inner,
            SPAN_DMA=span_dma,
            STRICT_ZERO=dtype.is_floating_point and s == 0.0,
            IS_FP64_BITS=is_fp64,
            multibuffer=False,
        )


def _dispatch_flat_group(ts, ss, num_cores):
    # A ping-pong round moves eight 4096-element streams per worker.
    # Amortize the pipeline setup over six rounds for fp32 or eight for half.
    rounds = 6 if ts[0].dtype is torch.float32 else 8
    # Equal spans use floor(cores / streams) workers each. Compare the
    # busiest span against the crossover, even when a wave is incomplete.
    # One full group needs two extra rounds to amortize its masked tail.
    if len(ts) == 8:
        rounds += 2
    workers = max(1, num_cores // len(ts))
    n = _NUMEL(ts[0])
    if (
        len(ts) in (1, 8, _MAX_SLOTS)
        and (
            # Short streams only amortize eight loads when all tiles are
            # full. Route ragged tails to the descriptor kernel instead.
            (len(ts) >= 8 and n <= _STREAM_TILE and n % _SHORT_TILE == 0)
            or n > workers * rounds * 8 * _STREAM_TILE
        )
        and ts[0].dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0.0 not in ss
        and all(_NUMEL(t) == n for t in ts[1:])
    ):
        if len(ts) == 1:
            t = ts[0]
            with _device_guard(t.device):
                _clamp_packed_kernel[(num_cores,)](
                    t, ss[0], n, _STREAM_TILE, False, False, t, t, t, multibuffer=False
                )
        else:
            _launch_homo_pingpong(ts, ss, num_cores)
    else:
        _launch_packed(ts, ss, num_cores)


@lru_cache(maxsize=128, typed=True)
def _rounded_scalar(value, dtype):
    return _validate_and_wrap_scalar(value, dtype)


def _wrap_scalar(raw, dtype):
    # Never collapse signed zeros or keep references to scalar tensors.
    if type(raw) in (int, float) and raw != 0:
        return _rounded_scalar(raw, dtype)
    return _validate_and_wrap_scalar(raw, dtype)


def _launch_all(tensors, scalars):
    if len(tensors) == 1 and _IS_CONTIGUOUS(tensors[0]):
        t = tensors[0]
        wrapped, is_noop = _wrap_scalar(scalars[0], t.dtype)
        if not is_noop and _NUMEL(t):
            _dispatch_flat_group(tensors, [wrapped], _num_vector_cores(t.device))
        return

    active = []
    seen_storages = set()
    has_alias = False
    previous_layout = None
    previous_flat = False
    for index, (t, raw_s) in enumerate(zip(tensors, scalars)):
        try:
            wrapped, is_noop = _wrap_scalar(raw_s, t.dtype)
            n = _NUMEL(t)
            is_contig = _IS_CONTIGUOUS(t)
            flat = is_contig
            if not is_contig:
                # Density and internal overlap depend only on sizes and strides.
                # Check storage identity separately for every view.
                layout = (t.shape, t.stride())
                if layout != previous_layout:
                    if n > 1 and torch._debug_has_internal_overlap(t) == 1:
                        raise RuntimeError(
                            "unsupported operation: more than one element of the written-to "
                            "tensor refers to a single memory location. Please clone() the "
                            "tensor before performing the operation."
                        )
                    previous_flat = is_flat_addressable(t)
                    previous_layout = layout
                flat = previous_flat
        except (RuntimeError, TypeError, OverflowError):
            # ATen checks list-wide constraints first, then performs scalar
            # conversions and internal overlap checks in mutation order.
            if index:
                _launch_all(tensors[:index], scalars[:index])
                torch.autograd.graph.increment_version(tensors[:index])
            raise
        if n == 0 or is_noop:
            continue
        sptr = t.untyped_storage().data_ptr()
        if sptr in seen_storages:
            has_alias = True
        else:
            seen_storages.add(sptr)
        active.append((t, wrapped, flat))

    if not active:
        return

    if not has_alias and len(active) == len(tensors):
        first = tensors[0]
        dtype, device = first.dtype, first.device
        if all(
            flat and t.dtype == dtype and t.device == device for t, _, flat in active
        ):
            _dispatch_flat_group(
                tensors, [s for _, s, _ in active], _num_vector_cores(device)
            )
            return

    if has_alias:
        for t, s, is_flat in active:
            num_cores = _num_vector_cores(t.device)
            if is_flat:
                _launch_packed([t], [s], num_cores)
            else:
                _launch_strided([t], s, num_cores)
        return

    flat_groups = {}
    strided_groups = {}
    for t, s, is_flat in active:
        if is_flat:
            key = (t.device, t.dtype)
            grp = flat_groups.get(key)
            if grp is None:
                flat_groups[key] = ([t], [s])
            else:
                grp[0].append(t)
                grp[1].append(s)
        else:
            # Equal views may share the stride walker. Keep signed zeros
            # distinct, since Python scalar equality merges their keys.
            sign = math.copysign(1.0, s) if s == 0 else None
            key = (t.device, t.dtype, t.shape, t.stride(), s, sign)
            strided_groups.setdefault(key, []).append(t)

    for (dev, _dtype), (g_ts, g_ss) in flat_groups.items():
        _dispatch_flat_group(g_ts, g_ss, _num_vector_cores(dev))

    for (dev, _, _, _, s, _), views in strided_groups.items():
        _launch_strided(views, s, _num_vector_cores(dev))


class _ClampInplace(torch.autograd.Function):
    """Supply the missing autograd edge for a direct, unregistered call."""

    @staticmethod
    def forward(ctx, tensor, scalar, original):
        ctx.save_for_backward(original)
        ctx.scalar = scalar
        _launch_all([tensor], [scalar])
        ctx.mark_dirty(tensor)
        return tensor

    @staticmethod
    def backward(ctx, grad):
        from flag_gems import le_scalar, where_scalar_other

        (original,) = ctx.saved_tensors
        return (
            where_scalar_other(le_scalar(original, ctx.scalar), grad, 0.0),
            None,
            None,
        )


def _validate_inplace(tensors):
    grad_enabled = torch.is_grad_enabled()
    needs_grad = False
    for t in tensors:
        if t.is_neg():
            raise RuntimeError(
                "mutable TensorLists with negation inputs are unsupported"
            )
        if t.is_inference():
            # Thread-local mode query, with no tensor arguments or device work.
            enabled = torch.is_inference_mode_enabled()  # allow-torch-compute: TLS
            if not enabled:
                raise RuntimeError(
                    "Inplace update to inference tensor outside InferenceMode"
                )
        if not grad_enabled or not t.requires_grad:
            continue
        needs_grad = True
        base = t._base
        if base is not None:
            meta = torch._C._autograd._get_creation_meta(t)
            if meta != torch._C._autograd.CreationMeta.DEFAULT:
                raise RuntimeError(
                    f"view created in {meta.name} cannot be modified inplace"
                )
            if base.is_leaf and base.requires_grad:
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation."
                )
        if t.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
    return needs_grad


def foreach_clamp_max_scalar_list_(self, scalars):
    """In-place element-wise upper clamp for a list of tensors against a list of scalars."""
    logger.debug("GEMS_ASCEND FOREACH_CLAMP_MAX_SCALAR_LIST_")
    if type(self) is list and self:
        tensor_cls = torch.Tensor
        for t in self:
            if t.__class__ is not tensor_cls:
                if not isinstance(t, torch.Tensor):
                    raise TypeError("argument 'self' must be tuple of Tensors")
        tensors = self
    elif isinstance(self, (list, tuple)):
        if len(self) == 0:
            raise RuntimeError("Tensor list must have at least one tensor.")
        for t in self:
            if not isinstance(t, torch.Tensor):
                raise TypeError("argument 'self' must be tuple of Tensors")
        tensors = self
    elif isinstance(self, torch.Tensor):
        tensors = [self]
    else:
        raise TypeError("argument 'self' must be tuple of Tensors")

    raw_scalars = _scalar_list(scalars, len(tensors))
    # Registered calls already run below ATen's autograd wrapper. Direct
    # calls need a history edge per distinct differentiable tensor.
    if _validate_inplace(
        tensors
    ) and not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.AutogradOther
    ):
        # ATen saves each original before any writes. If the same tensor
        # occurs repeatedly, its final history edge uses the last bound.
        # Keep distinct views separate even when they share storage.
        last = {id(t): i for i, t in enumerate(tensors)}
        originals = {
            key: tensors[i].detach().clone()
            for key, i in last.items()
            if tensors[i].requires_grad
        }
        for i, (t, s) in enumerate(zip(tensors, raw_scalars)):
            if t.requires_grad and last[id(t)] == i:
                _ClampInplace.apply(t, s, originals[id(t)])
            else:
                _launch_all([t], [s])
                torch.autograd.graph.increment_version(t)
    else:
        _launch_all(tensors, raw_scalars)
        torch.autograd.graph.increment_version(tensors)
    return None


# ``_FULL_CONFIG`` binds the generic wrapper object, so the registrar resolves an
# override by that wrapper's own name (``GeneralOpRegistrar._resolve_live_override``).
_foreach_clamp_max__ScalarList = foreach_clamp_max_scalar_list_
