"""Stable source groups and output-owned indexed updates without atomics."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

from ..utils.indices import checked_indices
from ..utils.int64 import compare_words
from .index import _offsets_fit_i32

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _radix_counts_ranks(
    index,
    order,
    ranks,
    counts,
    size,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    positions = block * BLOCK + lanes
    valid = positions < size
    if FIRST:
        original = positions
    else:
        original = tl.load(order + positions, valid, other=0)
    keys = tl.load(index + original, valid, other=0).to(tl.uint32)
    digits = (keys >> SHIFT) & 15
    before = lanes[None, :] < lanes[:, None]
    same = (digits[:, None] == digits[None, :]) & valid[None, :]
    local = tl.sum((same & before).to(tl.int32), axis=1)
    tl.store(ranks + positions, local, valid)
    digit_ids = tl.arange(0, 16)
    matches = (digit_ids[:, None] == digits[None, :]) & valid[None, :]
    tl.store(counts + block * 16 + digit_ids, tl.sum(matches.to(tl.int32), axis=1))


@libentry()
@triton.jit
def _radix_prefix(
    counts, prefix, blocks, BLOCK_ROWS: tl.constexpr, BLOCK_SCAN: tl.constexpr
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    digit = tl.program_id(1)
    totals = tl.zeros((BLOCK_ROWS,), tl.int32)
    for start in range(0, blocks, BLOCK_SCAN):
        scan = start + tl.arange(0, BLOCK_SCAN)
        values = tl.load(counts + scan * 16 + digit, scan < blocks, other=0)
        include = (scan[None, :] <= rows[:, None]) & (scan[None, :] < blocks)
        totals += tl.sum(tl.where(include, values[None, :], 0), axis=1)
    tl.store(prefix + rows * 16 + digit, totals, rows < blocks)


@libentry()
@triton.jit
def _radix_scatter(
    index,
    order,
    ranks,
    counts,
    prefix,
    output,
    size,
    blocks,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    positions = block * BLOCK + tl.arange(0, BLOCK)
    valid = positions < size
    if FIRST:
        original = positions
    else:
        original = tl.load(order + positions, valid, other=0)
    keys = tl.load(index + original, valid, other=0).to(tl.uint32)
    digits = (keys >> SHIFT) & 15
    local = tl.load(ranks + positions, valid, other=0)
    this_count = tl.load(counts + block * 16 + digits)
    inclusive = tl.load(prefix + block * 16 + digits)
    digit_ids = tl.arange(0, 16)
    final_counts = tl.load(prefix + (blocks - 1) * 16 + digit_ids)
    base = tl.sum(
        tl.where(digit_ids[None, :] < digits[:, None], final_counts[None, :], 0), axis=1
    )
    destination = base + inclusive - this_count + local
    tl.store(output + tl.where(valid, destination, 0), original, valid)


def _sorted_source_positions(index, width):
    size = index.numel()
    if size <= 1 or width == 1:
        return torch.arange(size, dtype=torch.int32, device=index.device)
    blocks = triton.cdiv(size, 32)
    counts = torch.empty((blocks, 16), dtype=torch.int32, device=index.device)
    prefix = torch.empty_like(counts) if blocks > 1 else counts
    ranks = torch.empty_like(index)
    buffers = (torch.empty_like(index), torch.empty_like(index))
    order = None
    passes = triton.cdiv((width - 1).bit_length(), 4)
    for step in range(passes):
        first = step == 0
        _radix_counts_ranks[(blocks,)](
            index,
            order,
            ranks,
            counts,
            size,
            SHIFT=step * 4,
            FIRST=first,
            BLOCK=32,
            num_warps=1,
        )
        if blocks > 1:
            _radix_prefix[(triton.cdiv(blocks, 16), 16)](
                counts, prefix, blocks, BLOCK_ROWS=16, BLOCK_SCAN=64, num_warps=1
            )
        output = buffers[step % 2]
        _radix_scatter[(blocks,)](
            index,
            order,
            ranks,
            counts,
            prefix,
            output,
            size,
            blocks,
            SHIFT=step * 4,
            FIRST=first,
            BLOCK=32,
            num_warps=1,
        )
        order = output
    return order


@libentry()
@triton.jit(do_not_specialize=["alpha"])
def _index_add_groups(
    out,
    source,
    index,
    order,
    source_size,
    rows,
    alpha,
    shape: tl.constexpr,
    out_strides: tl.constexpr,
    source_strides: tl.constexpr,
    dim: tl.constexpr,
    OUTPUT_WIDE: tl.constexpr,
    SOURCE_WIDE: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    position = tl.program_id(1)
    original = tl.load(order + position)
    key = tl.load(index + original)
    previous = tl.load(order + tl.maximum(position - 1, 0))
    previous_key = tl.load(index + previous)
    is_first = (position == 0).to(tl.int32)
    is_different = ((key ^ previous_key) != 0).to(tl.int32)
    if is_first + is_different != 0:
        end = position + 1
        if end < source_size:
            following = tl.load(order + end)
            following_key = tl.load(index + following)
            if (key ^ following_key) == 0:
                lower = end
                upper = source_size
                for step in range(SEARCH_STEPS):
                    if lower < upper:
                        middle = lower + (upper - lower) // 2
                        item = tl.load(order + middle)
                        candidate_key = tl.load(index + item)
                        zero = tl.full((), 0, tl.uint32)
                        if compare_words(candidate_key, zero, key, zero, "le"):
                            lower = middle + 1
                        else:
                            upper = middle
                end = lower
        row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        valid = row < rows
        remaining = row
        # The host proves the complete strided span before narrowing addresses.
        # This avoids the SDK's invalid i64-select rewrite for bounded views.
        output_offset_dtype: tl.constexpr = tl.int64 if OUTPUT_WIDE else tl.int32
        source_offset_dtype: tl.constexpr = tl.int64 if SOURCE_WIDE else tl.int32
        output_base = tl.full((BLOCK_ROWS,), 0, output_offset_dtype)
        source_base = tl.full((BLOCK_ROWS,), 0, source_offset_dtype)
        for axis in tl.static_range(len(shape) - 1, -1, -1):
            if axis != dim:
                coordinate = remaining % shape[axis]
                remaining = remaining // shape[axis]
                output_base += coordinate.to(output_offset_dtype) * out_strides[axis]
                source_base += coordinate.to(source_offset_dtype) * source_strides[axis]
        output_offset = tl.where(
            valid, output_base + key.to(output_offset_dtype) * out_strides[dim], 0
        )
        value = tl.load(out + output_offset, valid, other=0).to(tl.float32)
        for item in range(position, end):
            source_position = tl.load(order + item)
            source_offset = tl.where(
                valid,
                source_base
                + source_position.to(source_offset_dtype) * source_strides[dim],
                0,
            )
            update = tl.load(source + source_offset, valid, other=0).to(tl.float32)
            if out.dtype.element_ty == tl.float32:
                # Match the shared atomic kernel's separately rounded product
                # and add; EVAS does not lower explicit math.fma operations.
                value = value + update * alpha
            else:
                scaled = (update * alpha).to(out.dtype.element_ty).to(tl.float32)
                value = (value + scaled).to(out.dtype.element_ty).to(tl.float32)
        tl.store(out + output_offset, value, valid)


_NATIVE_CLONE_KEY = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _index_add(inp, dim, index, source, alpha, inplace):
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError("index_add dimension out of range")
    dim %= rank
    if index.ndim > 1:
        raise IndexError("index_add index must be a scalar or vector")
    if inp.ndim != source.ndim:
        raise RuntimeError("index_add input and source must have the same rank")
    if (
        inp.dtype != source.dtype
        or inp.device != source.device
        or index.device != inp.device
    ):
        raise RuntimeError("index_add tensors must share a device and data dtype")
    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "EVAS index_add supports float16, bfloat16 and float32"
        )
    shape = tuple(inp.shape) or (1,)
    source_shape = tuple(source.shape) or (1,)
    if index.numel() != source_shape[dim] or any(
        shape[axis] != source_shape[axis] for axis in range(rank) if axis != dim
    ):
        raise RuntimeError("index_add source shape and index length disagree")
    if index.numel() >= 2**31:
        raise NotImplementedError("EVAS index_add source positions must fit int32")
    if inplace:
        if has_internal_overlapping(inp) == MemOverlap.Yes or torch._C._overlaps(
            inp, source
        ):
            raise RuntimeError(
                "index_add input and source have unsupported memory overlap"
            )
    index = checked_indices(index, shape[dim], "index_add").reshape(-1)
    out = (
        inp
        if inplace
        else torch.ops.aten.clone.default.redispatch(  # allow-torch-compute: native non-recursive clone
            _NATIVE_CLONE_KEY, inp
        )
    )
    if not index.numel() or not out.numel():
        return out
    alpha = float(alpha)
    if math.isfinite(alpha) and abs(alpha) > torch.finfo(inp.dtype).max:
        raise RuntimeError(
            "index_add alpha cannot be converted to the input dtype without overflow"
        )
    alpha = float(torch.tensor(alpha, dtype=inp.dtype, device="cpu").item())
    rows = math.prod(shape[:dim] + shape[dim + 1 :])
    source_view = source if source.ndim else source.reshape(1)
    output_view = out if out.ndim else out.reshape(1)
    with torch_device_fn.device(inp.device):
        order = _sorted_source_positions(index, shape[dim])
        _index_add_groups[(triton.cdiv(rows, 64), index.numel())](
            output_view,
            source_view,
            index,
            order,
            index.numel(),
            rows,
            alpha,
            shape=shape,
            out_strides=tuple(output_view.stride()),
            source_strides=tuple(source_view.stride()),
            dim=dim,
            OUTPUT_WIDE=not _offsets_fit_i32(output_view.shape, output_view.stride()),
            SOURCE_WIDE=not _offsets_fit_i32(source_view.shape, source_view.stride()),
            SEARCH_STEPS=index.numel().bit_length(),
            BLOCK_ROWS=64,
            enable_fp_fusion=False,
            num_warps=1,
        )
    return out


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_EVAS INDEX_ADD")
    return _index_add(inp, dim, index, src, alpha, False)


def index_add_(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_EVAS INDEX_ADD_")
    return _index_add(inp, dim, index, src, alpha, True)
