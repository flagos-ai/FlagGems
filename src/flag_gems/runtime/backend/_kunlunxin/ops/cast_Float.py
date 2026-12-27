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

"""Kunlunxin specialization of ``aten::_cast_Float``.

Contract facts, established from the authoritative master pytest
(``tests/test_cast_Float.py``) and confirmed on the target:

* float32 input -> the native op is a no-op returning the *same* tensor object
  (`assert actual is x`), so return `self` and launch nothing.
* every other dtype -> a fresh float32 tensor compared with rtol=0, atol=0 and
  with the *output strides asserted equal to the native op's*. For a
  non-contiguous input those strides are the compaction of the input layout that
  keeps its ascending-stride order (a transposed square keeps (1,N), a
  `[:, ::2]` slice of an (M,N) tensor becomes contiguous, an overlapping
  `expand` becomes plain contiguous).
* backward is the upstream gradient narrowed back to the source dtype, exact.
* int16 -> float32 must route through int32: this backend's VSIToFPOp accepts
  only i8/i32 sources ("Only support i8/i32 as source dtype in VSIToFPOp").
* non_blocking must reject non-bool values with TypeError and is otherwise a
  same-device no-op.

Optimized Triton paths are limited to accelerator-resident, strided,
non-complex tensors of the dtypes below with rank <= 8 and flat indices that
fit in int32 (larger contiguous casts use 64-bit offsets). Every other input --
CPU, non-strided layouts, complex, quantized, neg-view, unsupported dtypes and
rank > 8 -- is delegated to the generic FlagGems implementation. That keeps the
upstream semantics for those cases, avoids silently dropping the imaginary part
of a complex tensor, and never stages a CPU input through an accelerator.

Fast paths, in dispatch order: a flat unit-stride kernel when the logical flat
index is already the storage index in both operands (contiguous input, or a
dense permutation such as a transposed square), otherwise a row-tiled kernel
(program = (row, chunk of the fastest axis), zero per-element integer division,
sequential stores), and a fully general gather/scatter kernel as fallback.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Flat kernels: small tiles for tiny tensors, wide tiles for throughput.
_BLOCK_SMALL = 2048
_WARPS_SMALL = 4
_BLOCK_BIG = 8192
_WARPS_BIG = 8
# Row kernel: target ~8 elements per thread.
_RARROW = 512
_MAX_RANK = 8
_MAX_OUTER_RANK = 1
_INT32_MAX = 2**31 - 1
# Above this element count the flat kernel issues two tiles per program (only
# when the count is an exact multiple of the doubled tile); above the second
# threshold it issues four.
_HUGE_N = 1 << 19
_HUGE4_N = 1 << 22
# Below this fastest-axis extent the row tiling wastes lanes; use the fallback.
_MIN_INNER = 16
# Dtypes whose device conversion is handled by the Triton kernels below.
_OPT_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float64,
)


def _is_opt_dtype(dtype):
    """Identity check on the supported dtypes (torch.dtype singletons)."""
    return any(dtype is d for d in _OPT_DTYPES)


def _generic_cast_Float(self, non_blocking=False):
    """Delegate to the generic FlagGems implementation.

    Imported lazily: the vendor build rebinds the ``flag_gems.cast_Float``
    symbol to this module, while the ``flag_gems.ops.cast_Float`` module keeps
    the upstream implementation. That implementation also preserves the native
    error and dispatch contract for the cases it routes through ``_to_copy``.
    """
    import sys

    module = sys.modules.get("flag_gems.ops.cast_Float")
    if module is None:
        import flag_gems.ops.cast_Float  # noqa: F401

        module = sys.modules["flag_gems.ops.cast_Float"]
    return module.cast_Float(self, non_blocking)


@triton.jit
def _cast_flat(x_ptr, out_ptr, n, BLOCK: tl.constexpr, FULL: tl.constexpr):
    """Unit-stride elementwise cast; the destination dtype comes from out_ptr."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    off = tl.max_contiguous(tl.multiple_of(off, BLOCK), BLOCK)
    if FULL:
        v = tl.load(x_ptr + off)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + off, v.to(out_ptr.dtype.element_ty))
    else:
        mask = off < n
        v = tl.load(x_ptr + off, mask=mask)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + off, v.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cast_flat64(x_ptr, out_ptr, n, BLOCK: tl.constexpr, FULL: tl.constexpr):
    """Unit-stride cast with 64-bit offsets, for more than 2**31 elements."""
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if FULL:
        v = tl.load(x_ptr + off)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + off, v.to(out_ptr.dtype.element_ty))
    else:
        mask = off < n
        v = tl.load(x_ptr + off, mask=mask)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + off, v.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cast_flat2(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Two independent tiles per program: same per-tile footprint, twice the
    outstanding memory work, no loop."""
    pid = tl.program_id(0)
    base = pid * (2 * BLOCK)
    off0 = base + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off0 = tl.max_contiguous(tl.multiple_of(off0, BLOCK), BLOCK)
    off1 = tl.max_contiguous(tl.multiple_of(off1, BLOCK), BLOCK)
    m0 = off0 < n
    m1 = off1 < n
    v0 = tl.load(x_ptr + off0, mask=m0)
    v1 = tl.load(x_ptr + off1, mask=m1)
    if x_ptr.dtype.element_ty == tl.int16:
        v0 = v0.to(tl.int32)
        v1 = v1.to(tl.int32)
    dty = out_ptr.dtype.element_ty
    tl.store(out_ptr + off0, v0.to(dty), mask=m0)
    tl.store(out_ptr + off1, v1.to(dty), mask=m1)


@triton.jit
def _cast_flat4(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Four independent tiles per program (same idea as _cast_flat2, wider)."""
    pid = tl.program_id(0)
    off0 = pid * (4 * BLOCK) + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off2 = off1 + BLOCK
    off3 = off2 + BLOCK
    off0 = tl.max_contiguous(tl.multiple_of(off0, BLOCK), BLOCK)
    off1 = tl.max_contiguous(tl.multiple_of(off1, BLOCK), BLOCK)
    off2 = tl.max_contiguous(tl.multiple_of(off2, BLOCK), BLOCK)
    off3 = tl.max_contiguous(tl.multiple_of(off3, BLOCK), BLOCK)
    m0 = off0 < n
    m1 = off1 < n
    m2 = off2 < n
    m3 = off3 < n
    v0 = tl.load(x_ptr + off0, mask=m0)
    v1 = tl.load(x_ptr + off1, mask=m1)
    v2 = tl.load(x_ptr + off2, mask=m2)
    v3 = tl.load(x_ptr + off3, mask=m3)
    if x_ptr.dtype.element_ty == tl.int16:
        v0 = v0.to(tl.int32)
        v1 = v1.to(tl.int32)
        v2 = v2.to(tl.int32)
        v3 = v3.to(tl.int32)
    dty = out_ptr.dtype.element_ty
    tl.store(out_ptr + off0, v0.to(dty), mask=m0)
    tl.store(out_ptr + off1, v1.to(dty), mask=m1)
    tl.store(out_ptr + off2, v2.to(dty), mask=m2)
    tl.store(out_ptr + off3, v3.to(dty), mask=m3)


@triton.jit
def _cast_words(
    xw_ptr,
    out_ptr,
    n,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    """Cast an interleaved stride-2 view of a 2-byte dtype seen as contiguous
    32-bit words.

    The selected elements are the low half of each word, so the read is a plain
    contiguous 4-byte load - no per-lane gather - and the store stays
    sequential. KIND: 0 = int16, 1 = float16 bits, 2 = bfloat16 bits.
    """
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    i = tl.max_contiguous(tl.multiple_of(i, BLOCK), BLOCK)
    if FULL:
        w = tl.load(xw_ptr + i)
    else:
        mask = i < n
        w = tl.load(xw_ptr + i, mask=mask)
    bits = w & 0xFFFF
    if KIND == 2:
        # A bfloat16 pattern is exactly the high half of its float32 value, so
        # shifting it up and reinterpreting the 32-bit word is exact and needs
        # no 16-bit float bitcast.
        val = (bits << 16).to(tl.float32, bitcast=True)
    elif KIND == 0:
        # VSIToFPOp on this backend accepts only i8/i32 sources: widen the
        # 16-bit integer before the float conversion instead of converting i16
        # directly.
        val = bits.to(tl.int16).to(tl.int32).to(tl.float32)
    else:
        val = bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    if FULL:
        tl.store(out_ptr + i, val)
    else:
        tl.store(out_ptr + i, val, mask=mask)


@triton.jit
def _cast_gather(
    x_ptr,
    out_ptr,
    n,
    q0,
    t0,
    SHIFT: tl.constexpr,
    NROW1: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    """Cast where the destination is dense in the iteration order and the
    source is one "row" axis plus a fastest axis of extent 1 << SHIFT.

    Iterating the destination's storage order keeps the store sequential and
    turns the row split into a shift and a subtract, so no per-element integer
    division remains."""
    pid = tl.program_id(0)
    f = pid * BLOCK + tl.arange(0, BLOCK)
    f = tl.max_contiguous(tl.multiple_of(f, BLOCK), BLOCK)
    if NROW1:
        row = f >> SHIFT
        src = (f - (row << SHIFT)) * q0 + row * t0
    else:
        src = f * q0
    if FULL:
        v = tl.load(x_ptr + src)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + f, v.to(out_ptr.dtype.element_ty))
    else:
        mask = f < n
        v = tl.load(x_ptr + src, mask=mask)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + f, v.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cast_rows(
    x_ptr,
    out_ptr,
    inner,
    q0,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    NROW: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    """Cast between two layouts that are both dense in the same axis order.

    program_id(0) selects one "row" (a fixed combination of the non-fastest
    axes), program_id(1) one BLOCK-wide chunk of the fastest axis, so the store
    address is the sequential flat offset and no per-element division happens.
    """
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if NROW == 1:
        base = row * t0
    else:
        rem = row
        base = row * 0
        if NROW > 0:
            d = rem % s0
            rem = rem // s0
            base += d * t0
        if NROW > 1:
            d = rem % s1
            rem = rem // s1
            base += d * t1
        if NROW > 2:
            d = rem % s2
            rem = rem // s2
            base += d * t2
        if NROW > 3:
            d = rem % s3
            rem = rem // s3
            base += d * t3
        if NROW > 4:
            d = rem % s4
            rem = rem // s4
            base += d * t4
        if NROW > 5:
            d = rem % s5
            rem = rem // s5
            base += d * t5
        if NROW > 6:
            d = rem % s6
            rem = rem // s6
            base += d * t6
    src = base + col * q0
    dst = row * inner + col
    if FULL:
        # inner is a multiple of BLOCK, so each row chunk is BLOCK-aligned and
        # contiguous in the destination.
        dst = tl.max_contiguous(tl.multiple_of(dst, BLOCK), BLOCK)
        v = tl.load(x_ptr + src)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + dst, v.to(out_ptr.dtype.element_ty))
    else:
        mask = col < inner
        v = tl.load(x_ptr + src, mask=mask)
        if x_ptr.dtype.element_ty == tl.int16:
            v = v.to(tl.int32)
        tl.store(out_ptr + dst, v.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cast_nd(
    x_ptr,
    out_ptr,
    n,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General fallback: decompose a flat logical index into both offsets."""
    pid = tl.program_id(0).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = off < n
    rem = off
    src = tl.zeros((BLOCK,), dtype=tl.int64)
    dst = tl.zeros((BLOCK,), dtype=tl.int64)
    if RANK > 7:
        d = rem % s7
        rem = rem // s7
        src += d * a7
        dst += d * b7
    if RANK > 6:
        d = rem % s6
        rem = rem // s6
        src += d * a6
        dst += d * b6
    if RANK > 5:
        d = rem % s5
        rem = rem // s5
        src += d * a5
        dst += d * b5
    if RANK > 4:
        d = rem % s4
        rem = rem // s4
        src += d * a4
        dst += d * b4
    if RANK > 3:
        d = rem % s3
        rem = rem // s3
        src += d * a3
        dst += d * b3
    if RANK > 2:
        d = rem % s2
        rem = rem // s2
        src += d * a2
        dst += d * b2
    if RANK > 1:
        d = rem % s1
        rem = rem // s1
        src += d * a1
        dst += d * b1
    src += rem * a0
    dst += rem * b0
    v = tl.load(x_ptr + src, mask=mask)
    if x_ptr.dtype.element_ty == tl.int16:
        v = v.to(tl.int32)
    tl.store(out_ptr + dst, v.to(out_ptr.dtype.element_ty), mask=mask)


def _contig_strides(shape):
    """PyTorch's default (contiguous) strides, tolerant of zero extents."""
    res = [0] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        res[i] = acc
        if shape[i] != 0:
            acc *= shape[i]
    return res


def _out_strides(shape, strides):
    """Strides of the native cast result for a non-contiguous input.

    Compaction that preserves the input's ascending stride order; an
    overlapping layout (0 stride on an extent > 1 dim) falls back to
    contiguous, matching the native behaviour verified on this target.
    """
    for sz, st in zip(shape, strides):
        if sz > 1 and st == 0:
            return _contig_strides(shape)
    res = [0] * len(shape)
    acc = 1
    for i in sorted(range(len(shape)), key=lambda k: strides[k]):
        res[i] = acc
        if shape[i] != 1:
            acc *= shape[i]
    return res


def _byte_view(t):
    """Zero-copy uint8 view so bool storage can be handed to the kernel."""
    try:
        return t.view(torch.uint8)
    except Exception:
        u = torch.empty(0, dtype=torch.uint8, device=t.device)
        return u.set_(t.untyped_storage(), t.storage_offset(), t.shape, t.stride())


def _launch_flat(src, out, n):
    if n > _INT32_MAX:
        block, warps = _BLOCK_BIG, _WARPS_BIG
        _cast_flat64[((n + block - 1) // block,)](
            src, out, n, BLOCK=block, FULL=(n % block == 0), num_warps=warps
        )
        return
    if n <= _BLOCK_SMALL:
        block, warps = _BLOCK_SMALL, _WARPS_SMALL
    else:
        block, warps = _BLOCK_BIG, _WARPS_BIG
    if n > _HUGE4_N and n % (4 * block) == 0:
        _cast_flat4[((n + 4 * block - 1) // (4 * block),)](
            src, out, n, BLOCK=block, num_warps=warps
        )
        return
    if n > _HUGE_N and n % (2 * block) == 0:
        _cast_flat2[((n + 2 * block - 1) // (2 * block),)](
            src, out, n, BLOCK=block, num_warps=warps
        )
        return
    _cast_flat[((n + block - 1) // block,)](
        src, out, n, BLOCK=block, FULL=(n % block == 0), num_warps=warps
    )


def _launch_words(src, out, n):
    """Contiguous 32-bit word read for an interleaved 2-byte source.

    Returns False (leaving out untouched) when the region cannot be viewed as
    int32 words safely, so the caller can fall back to the gather kernel.
    """
    off_bytes = src.storage_offset() * 2
    if off_bytes % 4 or n <= 0:
        return False
    try:
        storage = src.untyped_storage()
    except Exception:
        return False
    if off_bytes + 4 * n > storage.size():
        return False
    kind = 0
    if src.dtype is torch.float16:
        kind = 1
    elif src.dtype is torch.bfloat16:
        kind = 2
    elif src.dtype is not torch.int16:
        return False
    try:
        words = torch.empty(0, dtype=torch.int32, device=src.device).set_(
            storage, off_bytes >> 2, (n,), (1,)
        )
    except Exception:
        return False
    if n <= _BLOCK_SMALL:
        block, warps = _BLOCK_SMALL, _WARPS_SMALL
    else:
        block, warps = _BLOCK_BIG, _WARPS_BIG
    _cast_words[((n + block - 1) // block,)](
        words,
        out,
        n,
        KIND=kind,
        BLOCK=block,
        FULL=(n % block == 0),
        num_warps=warps,
    )
    return True


def _launch_gather(src, out, n, q0, t0, inner, has_row):
    # Many small programs: the gather is latency bound, so favour the largest
    # number of resident programs rather than per-thread width.
    block, warps = _BLOCK_SMALL, _WARPS_SMALL
    _cast_gather[((n + block - 1) // block,)](
        src,
        out,
        n,
        q0,
        t0,
        SHIFT=inner.bit_length() - 1,
        NROW1=has_row,
        BLOCK=block,
        FULL=(n % block == 0),
        num_warps=warps,
    )


def _row_plan(shape, strides):
    """Fastest-axis tiling of a layout: (inner, q0, outer_sizes, outer_strides).

    The fastest axis is the smallest-stride axis for a non-overlapping layout;
    for an overlapping one (0 stride) the iteration follows logical row-major
    order instead, which is the layout the native compacted output uses.
    """
    rank = len(shape)
    overlap = False
    for sz, st in zip(shape, strides):
        if sz > 1 and st == 0:
            overlap = True
            break
    if overlap:
        order = list(range(rank - 1, -1, -1))
    else:
        order = sorted(range(rank), key=lambda j: strides[j])
    inner = shape[order[0]]
    if inner < _MIN_INNER:
        return None
    outer = order[1:]
    if len(outer) > _MAX_OUTER_RANK:
        # Keep the row kernel to the shallow layouts it is validated for; deeper
        # non-dense layouts use the general fallback.
        return None
    return (
        inner,
        strides[order[0]],
        [shape[j] for j in outer],
        [strides[j] for j in outer],
    )


def _dense_permuted(inner, q0, sizes, strides):
    """True when the logical flat index is already the storage index in both
    layouts, so the plain flat kernel maps every element correctly."""
    if q0 != 1:
        return False
    acc = inner
    for sz, st in zip(sizes, strides):
        if st != acc:
            return False
        acc *= sz
    return True


def _launch_rows(src, out, inner, q0, sizes, strides):
    block = 1
    while block < inner and block < _BLOCK_SMALL:
        block <<= 1
    warps = max(1, min(8, block // _RARROW))
    nrow = len(sizes)
    pad = _MAX_RANK - 1 - nrow
    sizes = sizes + [1] * pad
    strides = strides + [0] * pad
    grid = (out.numel() // inner, (inner + block - 1) // block)
    _cast_rows[grid](
        src,
        out,
        inner,
        q0,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        sizes[6],
        strides[0],
        strides[1],
        strides[2],
        strides[3],
        strides[4],
        strides[5],
        strides[6],
        NROW=nrow,
        BLOCK=block,
        FULL=(inner % block == 0),
        num_warps=warps,
    )


def _launch_nd(src, out, shape, in_strides, out_strides, n):
    rank = len(shape)
    if rank > _MAX_RANK:
        raise RuntimeError("_cast_Float: unsupported layout rank %d" % rank)
    pad = _MAX_RANK - rank
    shapes = shape + [1] * pad
    a = in_strides + [0] * pad
    b = out_strides + [0] * pad
    _cast_nd[((n + _BLOCK_SMALL - 1) // _BLOCK_SMALL,)](
        src,
        out,
        n,
        shapes[0],
        shapes[1],
        shapes[2],
        shapes[3],
        shapes[4],
        shapes[5],
        shapes[6],
        shapes[7],
        a[0],
        a[1],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7],
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        RANK=rank,
        BLOCK=_BLOCK_SMALL,
        num_warps=_WARPS_SMALL,
    )


def _cast_all(x, out_dtype):
    """Allocate the destination and run one cast kernel launch."""
    n = x.numel()
    src = _byte_view(x) if x.dtype is torch.bool else x
    if x.is_contiguous():
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        if n:
            _launch_flat(src, out, n)
        return out
    shape = list(src.shape)
    in_strides = list(src.stride())
    out_strides = _out_strides(shape, in_strides)
    out = torch.empty_strided(shape, out_strides, dtype=out_dtype, device=x.device)
    if not n:
        return out
    max_off = 1
    for sz, st in zip(shape, in_strides):
        max_off += (sz - 1) * st
    # The gather/row kernels build their addresses with 32-bit arithmetic; a
    # flat index that does not fit must take the 64-bit gather path instead.
    plan = (
        _row_plan(shape, in_strides)
        if (max_off <= _INT32_MAX and n <= _INT32_MAX)
        else None
    )
    if plan is not None:
        inner, q0, sizes, strides = plan
        if _dense_permuted(inner, q0, sizes, strides):
            _launch_flat(src, out, n)
        elif (
            src.element_size() == 2
            and q0 == 2
            and (not sizes or strides[0] == 2 * inner)
            and _launch_words(src, out, n)
        ):
            pass  # interleaved view handled by contiguous 32-bit word reads
        elif not sizes or (inner & (inner - 1)) == 0:
            _launch_gather(
                src, out, n, q0, strides[0] if sizes else 0, inner, bool(sizes)
            )
        else:
            _launch_rows(src, out, inner, q0, sizes, strides)
        return out
    _launch_nd(src, out, shape, in_strides, out_strides, n)
    return out


class _CastFn(torch.autograd.Function):
    """Cast with the exact backward (gradient narrowed to the source dtype)."""

    @staticmethod
    def forward(ctx, x, non_blocking):
        ctx.src_dtype = x.dtype
        return _cast_all(x, torch.float32)

    @staticmethod
    def backward(ctx, grad_out):
        return _cast_all(grad_out, ctx.src_dtype), None


def cast_Float(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_FLOAT")
    if non_blocking is not False and non_blocking is not True:
        raise TypeError(
            "_cast_Float(): argument 'non_blocking' must be bool, not %s"
            % type(non_blocking).__name__
        )
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Float(): argument 'self' must be Tensor, not %s"
            % type(self).__name__
        )
    if self.dtype == torch.float32:
        # Native no-op: the same tensor object is returned (identity asserted).
        return self
    if (
        not self.is_cuda
        or self.layout is not torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or self.dim() > _MAX_RANK
        or not _is_opt_dtype(self.dtype)
    ):
        # Keep the generic implementation for everything the kernels do not
        # explicitly cover; in particular a CPU input is never staged on an
        # accelerator and a complex input is not silently truncated.
        return _generic_cast_Float(self, non_blocking)
    if self.requires_grad:
        return _CastFn.apply(self, non_blocking)
    return _cast_all(self, torch.float32)
