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

import torch
import triton
import triton.language as tl

from flag_gems.ops.nllloss import linear_offset
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(debug=True, do_not_specialize=["n", "width"])
def _scatter_add_validate_kernel(
    index, n, width, SHAPE: tl.constexpr, IS: tl.constexpr
):
    # A separate checked scalar pass avoids debug instrumentation of vector
    # i32 arithmetic introducing GCU300-unsupported vector i64 operations.
    # The owner below also validates every index before forming an address.
    pid = tl.program_id(0).to(tl.int64)
    for linear in range(pid, n, tl.num_programs(0)):
        rem = tl.full((), 0, tl.int64) + linear
        addr = tl.full((), 0, tl.int64)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            addr += (rem % SHAPE[d]) * IS[d]
            rem = rem // SHAPE[d]
        idx = tl.load(index + addr).to(tl.int64)
        tl.device_assert((idx >= 0) & (idx < width), "scatter index out of bounds")


@libentry()
@triton.jit(debug=False, do_not_specialize=["rows", "span", "width"])
def _scatter_add_owner_kernel(
    src,
    index,
    out,
    rows,
    span,
    width,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each lane owns a complete independent slice along DIM. Process its
    # updates in source order. No two owners submit writes to the same
    # destination, including when an index is repeated within a slice.
    if BLOCK == 1:
        pid = tl.program_id(0).to(tl.int64)
        lane = tl.full((), 0, tl.int64)
        OFFSET_SHAPE: tl.constexpr = ()
        OFFSET_TYPE: tl.constexpr = tl.int64
    else:
        pid = tl.program_id(0)
        lane = tl.arange(0, BLOCK)
        OFFSET_SHAPE: tl.constexpr = (BLOCK,)
        OFFSET_TYPE: tl.constexpr = tl.int32
    for start in range(pid * BLOCK, rows, tl.num_programs(0) * BLOCK):
        row = start + lane
        live = row < rows
        rem = tl.where(live, row, 0)
        src_base = tl.full(OFFSET_SHAPE, 0, OFFSET_TYPE)
        idx_base = tl.full(OFFSET_SHAPE, 0, OFFSET_TYPE)
        dst_base = tl.full(OFFSET_SHAPE, 0, OFFSET_TYPE)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            if d != DIM:
                coord = rem % SHAPE[d]
                rem = rem // SHAPE[d]
                src_base += coord * SS[d]
                idx_base += coord * IS[d]
                dst_base += coord * OS[d]
        for column in range(0, span):
            column = tl.full((), 0, OFFSET_TYPE) + column
            idx_offset = tl.where(live, idx_base + column * IS[DIM], 0)
            if BLOCK == 1 or index.dtype.element_ty != tl.int64:
                idx = tl.load(index + idx_offset, live, 0).to(OFFSET_TYPE)
                valid = (idx >= 0) & (idx < width)
            else:
                # GCU300 vector i64 arithmetic is not supported. Check both
                # little-endian words before narrowing a legal index to i32.
                words = index.to(tl.pointer_type(tl.uint32))
                lo = tl.load(words + 2 * idx_offset, live, 0)
                hi = tl.load(words + 2 * idx_offset + 1, live, 0)
                valid = (hi == 0) & (lo < tl.full((), width, tl.uint32))
                idx = lo.to(tl.int32)
            active = live & valid
            idx = tl.where(active, idx, 0)
            src_offset = tl.where(active, src_base + column * SS[DIM], 0)
            dst_offset = tl.where(active, dst_base + idx * OS[DIM], 0)
            value = tl.load(src + src_offset, active, 0)
            base = tl.load(out + dst_offset, active, 0)
            if out.dtype.element_ty == tl.int1:
                acc = base | value
            else:
                acc = base + value
            tl.store(out + dst_offset, acc, active)


def _active_strides(tensor, shape):
    return tuple(
        stride if size > 1 else 0 for size, stride in zip(shape, tensor.stride())
    )


def _span(shape, strides):
    return sum((size - 1) * stride for size, stride in zip(shape, strides))


def _disjoint_slices(shape, strides):
    # A conservative injectivity proof also covers layouts with storage
    # holes. If their affine intervals overlap, serialize the slices instead
    # of assuming that different logical coordinates imply distinct storage.
    span = 0
    for stride, size in sorted(zip(strides, shape)):
        if size > 1:
            if stride <= span:
                return False
            span += (size - 1) * stride
    return True


def _owner_config(src, index, out, dim):
    shape = tuple(index.shape)
    span = shape[dim]
    width = out.size(dim)
    rows = index.numel() // span
    active_shape = list(shape)
    active_shape[dim] = width
    ss = _active_strides(src, shape)
    ids = _active_strides(index, shape)
    os = _active_strides(out, active_shape)
    disjoint = _disjoint_slices(active_shape, os)
    narrow = (
        rows < 2**30
        and span < 2**31
        and width < 2**31
        and out.element_size() < 8
        and all(
            _span(s, st) * t.element_size() < 2**31 - 8 and max(st) < 2**31
            for t, s, st in (
                (src, shape, ss),
                (index, shape, ids),
                (out, active_shape, os),
            )
        )
    )
    # Keep a scalar path for wide offsets and full-width i64 storage.
    # Vectorize independent slices only when there is enough row-level
    # parallelism; the row count, not a benchmark shape, determines the tile.
    block = 1
    if disjoint and narrow:
        block = min(32, triton.next_power_of_2(max(1, triton.cdiv(rows, 128))))
    grid = min(triton.cdiv(rows, block), 65535) if disjoint else 1
    return rows, span, width, shape, ss, ids, os, block, grid


def _scatter_add_no_atomic(src, index, out, dim):
    if not index.numel():
        return
    if out.size(dim) == 0:
        raise RuntimeError("scatter index out of bounds")
    rows, span, width, shape, ss, ids, os, block, grid = _owner_config(
        src, index, out, dim
    )
    _scatter_add_validate_kernel[(min(index.numel(), 65535),)](
        index, index.numel(), width, shape, ids, num_warps=1
    )
    _scatter_add_owner_kernel[(grid,)](
        src,
        index,
        out,
        rows,
        span,
        width,
        shape,
        ss,
        ids,
        os,
        dim,
        block,
        num_warps=1,
    )


@triton.jit(debug=False, do_not_specialize=["n"])
def _scatter_add_signed_copy(
    src,
    dst,
    n,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    DS: tl.constexpr,
    NEGATE: tl.constexpr,
):
    # Preserve the scalar address of each logical element, including odd
    # narrow-type offsets. Load/store the exact storage-width integer payload
    # separately from the arithmetic cast; sign inversion is a bit operation
    # in the destination dtype, including signed zero.
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    for i in range(pid, n, step):
        linear = tl.full((), 0, tl.int64) + i
        src_offset = linear_offset(linear, SHAPE, SS)
        dst_offset = linear_offset(linear, SHAPE, DS)
        if src.dtype.element_ty == tl.float32:
            src_bits = tl.load(src.to(tl.pointer_type(tl.uint32)) + src_offset)
        else:
            src_bits = tl.load(src.to(tl.pointer_type(tl.uint16)) + src_offset)
        if src.dtype.element_ty == tl.bfloat16:
            # BF16 is exactly the upper half of an FP32 payload, including
            # subnormals. Widen without a floating conversion.
            value = (src_bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        else:
            value = src_bits.to(src.dtype.element_ty, bitcast=True)
        if dst.dtype.element_ty == tl.float32:
            bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
            if NEGATE:
                bits = bits ^ tl.full((), 0x80000000, tl.uint32)
            tl.store(dst.to(tl.pointer_type(tl.uint32)) + dst_offset, bits)
        else:
            if dst.dtype.element_ty == tl.bfloat16:
                # Round the FP32 result to nearest, ties to even, before
                # reversing its sign. Keep NaNs as NaNs even if their
                # payload is entirely below the retained bits.
                wide = value.to(tl.float32).to(tl.uint32, bitcast=True)
                upper = wide >> 16
                lower = wide & 0xFFFF
                increment = (lower > 0x8000) | ((lower == 0x8000) & ((upper & 1) != 0))
                rounded = upper + increment.to(tl.uint32)
                nan = (wide & 0x7FFFFFFF) > 0x7F800000
                bits = tl.where(nan, upper | 0x40, rounded).to(tl.uint16)
            else:
                bits = value.to(tl.float16).to(tl.uint16, bitcast=True)
            if NEGATE:
                bits = (bits.to(tl.uint32) ^ 0x8000).to(tl.uint16)
            tl.store(dst.to(tl.pointer_type(tl.uint16)) + dst_offset, bits)


def _signed_copy(dst, src, negate):
    n = dst.numel()
    if not n:
        return
    shape = tuple(dst.shape)
    # A scalar owner is also safe for the unusual layout whose disjoint
    # logical coordinates cannot be established by the stride-span proof.
    grid = min(n, 65535) if _disjoint_slices(shape, dst.stride()) else 1
    _scatter_add_signed_copy[(grid,)](
        src, dst, n, shape, src.stride(), dst.stride(), negate, num_warps=1
    )


def _scatter_add_negative_destination(inp, dim, index, src):
    from flag_gems.ops.scatter import _scatter_launch

    # The shared floating workspace uses FP32 for half/bfloat16 and also
    # for FP32 itself. Keep it logical until the single physical writeback.
    # Scalar typed copies avoid chaining generic pointwise casts, lazy-neg
    # materializations and another strided copy on this GCU300-only path.
    with torch_device_fn.device(inp.device):
        work = torch.empty(inp.shape, dtype=torch.float32, device=inp.device)
        _signed_copy(work, inp._neg_view(), True)
        if src.dtype == torch.float32 and not src.is_neg():
            values = src
        else:
            values = torch.empty(src.shape, dtype=torch.float32, device=src.device)
            negative = src.is_neg()
            _signed_copy(values, src._neg_view() if negative else src, negative)
        _scatter_launch(work, dim, index, values, "add", work)
        _signed_copy(inp._neg_view(), work, True)
    return inp


def scatter_add(inp, dim, index, src):
    logger.debug("GEMS_ENFLAME_GCU300 SCATTER_ADD")
    from flag_gems.ops.scatter_add import scatter_add as common_scatter_add

    return common_scatter_add(inp, dim, index, src)


def scatter_add_(inp, dim, index, src):
    logger.debug("GEMS_ENFLAME_GCU300 SCATTER_ADD_")
    from flag_gems.ops.scatter_add import scatter_add_ as common_scatter_add_

    return common_scatter_add_(inp, dim, index, src)
