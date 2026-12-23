"""Stable EVAS radix sorting with exact value bits and Int64 indices."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.sort import index_autograd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .zeros import zero_

logger = logging.getLogger(__name__)


@triton.jit
def _prefix(value, BLOCK: tl.constexpr, STEPS: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    for exponent in tl.static_range(0, STEPS):
        distance = 1 << exponent
        previous = tl.gather(value, tl.maximum(lane - distance, 0), 0)
        value += tl.where(lane >= distance, previous, 0)
    return value


@triton.jit
def _row_offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(row.shape, 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (row % SHAPE[axis]) * STRIDES[axis]
        row = row // SHAPE[axis]
    return offset


@libentry()
@triton.jit
def _pack_keys(
    Low,
    High,
    KeyLow,
    KeyHigh,
    Order,
    N: tl.constexpr,
    B: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    SORT_STRIDE: tl.constexpr,
    WIDE: tl.constexpr,
    FLOAT_KIND: tl.constexpr,
    SIGNED: tl.constexpr,
    BOOL: tl.constexpr,
    DESCENDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N
    safe = tl.where(valid, position, 0)
    row, column = safe // B, safe % B
    offset = _row_offset(row, SHAPE, STRIDES) + column * SORT_STRIDE
    low = tl.load(Low + offset)
    if WIDE:
        key_low = low.to(tl.uint32)
        key_high = tl.load(High + offset).to(tl.uint32) ^ 2147483648
    elif FLOAT_KIND:
        if FLOAT_KIND == 3:
            sign: tl.constexpr = 2147483648
            mask: tl.constexpr = 4294967295
            exponent: tl.constexpr = 2139095040
            mantissa: tl.constexpr = 8388607
        else:
            sign: tl.constexpr = 32768
            mask: tl.constexpr = 65535
            exponent: tl.constexpr = 31744 if FLOAT_KIND == 1 else 32640
            mantissa: tl.constexpr = 1023 if FLOAT_KIND == 1 else 127
        bits = low.to(tl.uint32) & mask
        nan = ((bits & exponent) == exponent) & ((bits & mantissa) != 0)
        # Stable sort treats +/-zero as equal and all NaNs as one end group.
        bits = tl.where((bits & (sign - 1)) == 0, 0, bits).to(tl.uint32)
        key_low = tl.where((bits & sign) != 0, ~bits, bits ^ sign) & mask
        key_low = tl.where(nan, mask, key_low).to(tl.uint32)
    else:
        bits: tl.constexpr = Low.dtype.element_ty.primitive_bitwidth
        key_low = (
            (low != 0).to(tl.uint32)
            if BOOL
            else low.to(tl.int32).to(tl.uint32) & ((1 << bits) - 1)
        )
        if SIGNED:
            key_low ^= 1 << (bits - 1)
    if DESCENDING:
        key_low = ~key_low
        if WIDE:
            key_high = ~key_high
    tl.store(KeyLow + position, key_low, valid)
    if WIDE:
        tl.store(KeyHigh + position, key_high, valid)
    tl.store(Order + position, column, valid)


@libentry()
@triton.jit(do_not_specialize=["SHIFT"])
def _partition_ranks(
    Keys,
    Order,
    Ranks,
    Counts,
    B: tl.constexpr,
    PARTS: tl.constexpr,
    SHIFT,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    part, row = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    column = part * BLOCK + lane
    valid = column < B
    source = tl.load(Order + row * B + tl.where(valid, column, 0))
    key = tl.load(Keys + row * B + source).to(tl.uint32)
    flags = tl.where(valid, (key >> SHIFT) & 1, 0).to(tl.int32)
    prefix = _prefix(flags, BLOCK, STEPS)
    tl.store(Ranks + row * B + column, prefix, valid)
    total = tl.gather(prefix, tl.full((1,), BLOCK - 1, tl.int32), 0)
    tl.store(Counts + row * PARTS + part + tl.arange(0, 1), total)


@libentry()
@triton.jit
def _scan_counts(
    Input,
    Output,
    Partial,
    B: tl.constexpr,
    PARTS: tl.constexpr,
    EXPORT: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    part, row = tl.program_id(0), tl.program_id(1)
    column = part * BLOCK + tl.arange(0, BLOCK)
    valid = column < B
    value = tl.load(Input + row * B + tl.where(valid, column, 0))
    prefix = _prefix(tl.where(valid, value, 0), BLOCK, STEPS)
    tl.store(Output + row * B + column, prefix, valid)
    if EXPORT:
        total = tl.gather(prefix, tl.full((1,), BLOCK - 1, tl.int32), 0)
        tl.store(Partial + row * PARTS + part + tl.arange(0, 1), total)


@libentry()
@triton.jit
def _fan_counts(
    Values,
    Prefix,
    N: tl.constexpr,
    B: tl.constexpr,
    PARTS: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N
    safe = tl.where(valid, position, 0)
    row, column = safe // B, safe % B
    part = column // SCAN_BLOCK
    previous = tl.load(Prefix + row * PARTS + tl.maximum(part - 1, 0))
    value = tl.load(Values + safe)
    tl.store(Values + position, value + tl.where(part > 0, previous, 0), valid)


@libentry()
@triton.jit(do_not_specialize=["SHIFT"])
def _scatter_order(
    Keys,
    Order,
    Ranks,
    Prefix,
    Output,
    B: tl.constexpr,
    PARTS: tl.constexpr,
    SHIFT,
    BLOCK: tl.constexpr,
):
    part, row = tl.program_id(0), tl.program_id(1)
    column = part * BLOCK + tl.arange(0, BLOCK)
    valid = column < B
    position = row * B + tl.where(valid, column, 0)
    original = tl.load(Order + position)
    key = tl.load(Keys + row * B + original).to(tl.uint32)
    flag = (key >> SHIFT) & 1
    previous = tl.load(Prefix + row * PARTS + tl.maximum(part - 1, 0))
    ones = tl.load(Ranks + position) + tl.where(part > 0, previous, 0)
    total = tl.load(Prefix + row * PARTS + PARTS - 1)
    destination = tl.where(flag != 0, B - total + ones - 1, column - ones)
    offset = row * B + tl.where(valid, destination, 0)
    tl.store(Output + offset, original, valid)


@libentry()
@triton.jit
def _unpack(
    Low,
    High,
    Order,
    OutLow,
    OutHigh,
    IndexWords,
    N: tl.constexpr,
    B: tl.constexpr,
    SHAPE: tl.constexpr,
    INPUT_STRIDES: tl.constexpr,
    OUTPUT_STRIDES: tl.constexpr,
    INPUT_SORT_STRIDE: tl.constexpr,
    OUTPUT_SORT_STRIDE: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N
    safe = tl.where(valid, position, 0)
    row, column = safe // B, safe % B
    original = tl.load(Order + safe)
    source = _row_offset(row, SHAPE, INPUT_STRIDES) + original * INPUT_SORT_STRIDE
    target = _row_offset(row, SHAPE, OUTPUT_STRIDES) + column * OUTPUT_SORT_STRIDE
    value = tl.load(Low + source)
    tl.store(OutLow + target, value, valid)
    if WIDE:
        high = tl.load(High + source)
        tl.store(OutHigh + target, high, valid)
    # IndexWords has two int32 components per logical int64 result element.
    index_target = target // 2 if WIDE else target
    tl.store(IndexWords + 2 * index_target, original, valid)
    tl.store(IndexWords + 2 * index_target + 1, 0, valid)


def _scan(source):
    rows, size = source.shape
    block = min(512, triton.next_power_of_2(size))
    parts = triton.cdiv(size, block)
    output = torch.empty_like(source)
    partial = (
        torch.empty((rows, parts), dtype=torch.int32, device=source.device)
        if parts > 1
        else None
    )
    _scan_counts[(parts, rows)](
        source,
        output,
        partial,
        size,
        parts,
        parts > 1,
        block,
        block.bit_length() - 1,
        num_warps=1,
    )
    if parts > 1:
        prefix = _scan(partial)
        _fan_counts[(triton.cdiv(source.numel(), 512),)](
            output, prefix, source.numel(), size, parts, block, 512, num_warps=1
        )
    return output


def _buffers(tensor):
    dtype = {
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
        torch.float32: torch.int32,
        torch.int16: torch.int16,
        torch.int32: torch.int32,
        torch.int64: torch.int32,
        torch.int8: torch.int8,
        torch.uint8: torch.uint8,
        torch.bool: torch.uint8,
    }[tensor.dtype]
    factor = 2 if tensor.dtype == torch.int64 else 1
    low = StridedBuffer(
        tensor,
        shape=tensor.shape,
        strides=tuple(factor * stride for stride in tensor.stride()),
        dtype=dtype,
    )
    high = (
        StridedBuffer(
            tensor,
            shape=tensor.shape,
            strides=tuple(factor * stride for stride in tensor.stride()),
            dtype=dtype,
            offset=1,
        )
        if factor == 2
        else low
    )
    return low, high


def sort_stable(inp, *, stable, dim=-1, descending=False):
    logger.debug("GEMS_EVAS SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_stable_forward_impl,
        [inp],
        {"dim": dim, "descending": descending, "stable": stable},
    )


def _sort_stable_forward_impl(inp, *, stable, dim=-1, descending=False):
    if inp.device.type != "lpu":
        raise NotImplementedError("EVAS sort requires an LPU input")
    if inp.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    ):
        raise NotImplementedError("EVAS sort requires a supported real dtype")
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError("Dimension out of range")
    dim %= rank
    width = inp.shape[dim] if inp.ndim else 1
    indices = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
    if width == 1:
        return inp, zero_(indices)
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if not inp.numel():
        return out, indices
    # Owning non-contiguous dual-die tensors (e.g., CPU transposed tensor
    # transferred via .to("lpu")) can carry flattened unzip shard shapes that
    # fail StridedBuffer geometry checks; materialize a contiguous copy first.
    if (
        getattr(inp, "_base", None) is None
        and not inp.is_contiguous()
        and callable(getattr(inp, "split_dim", None))
        and inp.split_dim() >= 0
    ):
        inp = inp.contiguous()
    span = sum((size - 1) * stride for size, stride in zip(inp.shape, inp.stride()))
    if 2 * max(inp.numel(), span + 1) > 2147483647:
        raise OverflowError("EVAS sort component offsets exceed int32")
    other = tuple(axis for axis in range(inp.ndim) if axis != dim)
    shape = tuple(inp.shape[axis] for axis in other)
    rows = math.prod(shape)
    wide = inp.dtype == torch.int64
    factor = 2 if wide else 1
    input_strides = tuple(factor * inp.stride(axis) for axis in other)
    output_strides = tuple(factor * out.stride(axis) for axis in other)
    key_low = torch.empty((rows, width), dtype=torch.int32, device=inp.device)
    key_high = torch.empty_like(key_low) if wide else key_low
    order = torch.empty_like(key_low)
    scratch = torch.empty_like(key_low)
    ranks = torch.empty_like(key_low)
    block = min(512, triton.next_power_of_2(width))
    parts = triton.cdiv(width, block)
    counts = torch.empty((rows, parts), dtype=torch.int32, device=inp.device)
    kind = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}.get(inp.dtype, 0)
    signed = inp.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    with torch_device_fn.device(inp.device):
        _pack_keys[(triton.cdiv(inp.numel(), 512),)](
            *_buffers(inp),
            key_low,
            key_high,
            order,
            inp.numel(),
            width,
            shape,
            input_strides,
            factor * inp.stride(dim),
            wide,
            kind,
            signed,
            inp.dtype == torch.bool,
            descending,
            512,
            num_warps=1,
        )
        key_bits = (
            32 if wide else 1 if inp.dtype == torch.bool else 8 * inp.element_size()
        )
        for keys in (key_low, key_high) if wide else (key_low,):
            for shift in range(key_bits):
                _partition_ranks[(parts, rows)](
                    keys,
                    order,
                    ranks,
                    counts,
                    width,
                    parts,
                    shift,
                    block,
                    block.bit_length() - 1,
                    num_warps=1,
                )
                prefix = _scan(counts) if parts > 1 else counts
                _scatter_order[(parts, rows)](
                    keys,
                    order,
                    ranks,
                    prefix,
                    scratch,
                    width,
                    parts,
                    shift,
                    block,
                    num_warps=1,
                )
                order, scratch = scratch, order
        index_words = StridedBuffer(
            indices, shape=(2 * indices.numel(),), strides=(1,), dtype=torch.int32
        )
        _unpack[(triton.cdiv(inp.numel(), 512),)](
            *_buffers(inp),
            order,
            *_buffers(out),
            index_words,
            inp.numel(),
            width,
            shape,
            input_strides,
            output_strides,
            factor * inp.stride(dim),
            factor * out.stride(dim),
            wide,
            512,
            num_warps=1,
        )
    return out, indices


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_EVAS SORT")
    return index_autograd(
        "sort", _sort_forward_impl, [inp], {"dim": dim, "descending": descending}
    )


def _sort_forward_impl(inp, dim=-1, descending=False):
    return _sort_stable_forward_impl(
        inp, stable=False, dim=dim, descending=descending
    )
