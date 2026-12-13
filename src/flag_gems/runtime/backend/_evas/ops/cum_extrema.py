"""Prefix extrema with block scans and exact integer comparisons."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import _copy_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import compare_words
from .wide_arithmetic import _launch

logger = logging.getLogger(__name__)


@triton.jit
def _choose(
    left,
    lh,
    li,
    right,
    rh,
    ri,
    WIDE: tl.constexpr,
    FLOAT: tl.constexpr,
    MINIMUM: tl.constexpr,
    SMALL_IDS: tl.constexpr,
    SMALL_DATA: tl.constexpr,
):
    newer = (ri >= li) if SMALL_IDS else compare_words(ri, ri >> 31, li, li >> 31, "ge")
    if WIDE:
        equal = (lh == rh) & (left == right)
        if MINIMUM:
            better = compare_words(right, rh, left, lh, "lt")
        else:
            better = compare_words(right, rh, left, lh, "gt")
        take = better | (equal & newer)
    else:
        if FLOAT:
            ln, rn = left != left, right != right
        else:
            ln = tl.full(left.shape, False, tl.int1)
            rn = tl.full(right.shape, False, tl.int1)
        if FLOAT:
            better = right < left if MINIMUM else right > left
        elif SMALL_DATA:
            better = right < left if MINIMUM else right > left
        elif MINIMUM:
            better = compare_words(right, right >> 31, left, left >> 31, "lt")
        else:
            better = compare_words(right, right >> 31, left, left >> 31, "gt")
        tied = (left == right) | (ln & rn)
        take = (rn & ~ln) | (~ln & ~rn & better) | (tied & newer)
    return tl.where(take, right, left), tl.where(take, rh, lh), tl.where(take, ri, li)


@libentry()
@triton.jit
def _scan_small(
    Low,
    High,
    InputIDs,
    OutLow,
    OutHigh,
    IdLow,
    IdHigh,
    PartLow,
    PartHigh,
    PartIdLow,
    PartIdHigh,
    B: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
    WIDE: tl.constexpr,
    FLOAT: tl.constexpr,
    MINIMUM: tl.constexpr,
    SMALL_IDS: tl.constexpr,
    SMALL_DATA: tl.constexpr,
    HAS_IDS: tl.constexpr,
    EXPORT: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    part = tl.program_id(0)
    row = tl.program_id(1)
    position = tl.arange(0, BLOCK)
    global_position = part * BLOCK + position
    valid = global_position < B
    offset = (row // C * B + tl.where(valid, global_position, 0)) * C + row % C
    if WIDE:
        low = tl.load(Low + 2 * offset)
        high = tl.load(High + 2 * offset)
    else:
        low = tl.load(Low + offset)
        low = low.to(tl.float32) if FLOAT else low.to(tl.int32)
        high = tl.full((BLOCK,), 0, tl.int32)
    if WIDE:
        low = tl.where(valid, low, -1 if MINIMUM else 0)
        high = tl.where(valid, high, 2147483647 if MINIMUM else -2147483648)
    elif FLOAT:
        low = tl.where(valid, low, float("inf") if MINIMUM else -float("inf"))
    else:
        low = tl.where(valid, low, 2147483647 if MINIMUM else -2147483648)
    if HAS_IDS:
        indices = tl.load(InputIDs + 2 * offset)
    else:
        indices = global_position
    indices = tl.where(valid, indices, -1)
    for exponent in tl.static_range(0, STEPS):
        distance = 1 << exponent
        previous = tl.maximum(position - distance, 0)
        left = tl.gather(low, previous, 0)
        left_ids = tl.gather(indices, previous, 0)
        if WIDE:
            left_high = tl.gather(high, previous, 0)
        else:
            left_high = high
        value, value_high, ids = _choose(
            left,
            left_high,
            left_ids,
            low,
            high,
            indices,
            WIDE,
            FLOAT,
            MINIMUM,
            SMALL_IDS,
            SMALL_DATA,
        )
        low = tl.where(position >= distance, value, low)
        high = tl.where(position >= distance, value_high, high)
        indices = tl.where(position >= distance, ids, indices)
    tl.store(OutLow + (2 * offset if WIDE else offset), low, valid)
    if WIDE:
        tl.store(OutHigh + 2 * offset, high, valid)
    tl.store(IdLow + 2 * offset, indices, valid)
    tl.store(IdHigh + 2 * offset, 0, valid)
    if EXPORT:
        last = tl.full((1,), BLOCK - 1, tl.int32)
        part_offset = (row // C * PARTS + part) * C + row % C + tl.arange(0, 1)
        final_low = tl.gather(low, last, 0)
        final_id = tl.gather(indices, last, 0)
        tl.store(PartLow + (2 * part_offset if WIDE else part_offset), final_low)
        if WIDE:
            final_high = tl.gather(high, last, 0)
            tl.store(PartHigh + 2 * part_offset, final_high)
        tl.store(PartIdLow + 2 * part_offset, final_id)
        tl.store(PartIdHigh + 2 * part_offset, 0)


@libentry()
@triton.jit
def _fan(
    Low,
    High,
    IdLow,
    IdHigh,
    PrefixLow,
    PrefixHigh,
    PrefixIDs,
    N: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
    FLOAT: tl.constexpr,
    MINIMUM: tl.constexpr,
    SMALL_IDS: tl.constexpr,
    SMALL_DATA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    offset = tl.where(valid, index, 0)
    position = (offset // C) % B
    part = position // SCAN_BLOCK
    prefix_offset = (
        offset // (B * C) * PARTS + tl.maximum(part - 1, 0)
    ) * C + offset % C
    if WIDE:
        right = tl.load(Low + 2 * offset)
        rh = tl.load(High + 2 * offset)
        left = tl.load(PrefixLow + 2 * prefix_offset)
        lh = tl.load(PrefixHigh + 2 * prefix_offset)
    else:
        right = tl.load(Low + offset)
        left = tl.load(PrefixLow + prefix_offset)
        right = right.to(tl.float32) if FLOAT else right.to(tl.int32)
        left = left.to(tl.float32) if FLOAT else left.to(tl.int32)
        rh = tl.full((BLOCK,), 0, tl.int32)
        lh = rh
    ri = tl.load(IdLow + 2 * offset)
    li = tl.load(PrefixIDs + 2 * prefix_offset)
    value, value_high, ids = _choose(
        left, lh, li, right, rh, ri, WIDE, FLOAT, MINIMUM, SMALL_IDS, SMALL_DATA
    )
    value = tl.where(part > 0, value, right)
    ids = tl.where(part > 0, ids, ri)
    tl.store(Low + (2 * offset if WIDE else offset), value, valid)
    if WIDE:
        value_high = tl.where(part > 0, value_high, rh)
        tl.store(High + 2 * offset, value_high, valid)
    tl.store(IdLow + 2 * offset, ids, valid)
    tl.store(IdHigh + 2 * offset, 0, valid)


def _buffers(tensor, wide):
    if tensor is None:
        return [None, None]
    if wide:
        return [
            StridedBuffer(
                tensor,
                shape=tensor.shape,
                strides=tuple(2 * s for s in tensor.stride()),
                dtype=torch.int32,
                offset=word,
            )
            for word in (0, 1)
        ]
    return [tensor, tensor]


def _scan_owned(source, input_ids, A, B, C, minimum, index_bound=None):
    if index_bound is None:
        index_bound = B
    small_ids = index_bound <= 16777216
    small_data = source.dtype == torch.int16
    values = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    indices = torch.empty(source.shape, dtype=torch.int64, device=source.device)
    wide = source.dtype == torch.int64
    floating = source.dtype.is_floating_point
    block = min(512, triton.next_power_of_2(B))
    parts = triton.cdiv(B, block)
    partial = (
        torch.empty((A, parts, C), dtype=source.dtype, device=source.device)
        if parts > 1
        else None
    )
    partial_ids = (
        torch.empty((A, parts, C), dtype=torch.int64, device=source.device)
        if parts > 1
        else None
    )
    with torch_device_fn.device(source.device):
        _scan_small[(parts, A * C)](
            *_buffers(source, wide),
            _buffers(input_ids, True)[0],
            *_buffers(values, wide),
            *_buffers(indices, True),
            *_buffers(partial, wide),
            *_buffers(partial_ids, True),
            B,
            C,
            parts,
            wide,
            floating,
            minimum,
            small_ids,
            small_data,
            input_ids is not None,
            parts > 1,
            block,
            block.bit_length() - 1,
            num_warps=1,
        )
    if parts > 1:
        prefix, prefix_ids = _scan_owned(
            partial, partial_ids, A, parts, C, minimum, index_bound
        )
        with torch_device_fn.device(source.device):
            _fan[(triton.cdiv(source.numel(), 1024),)](
                *_buffers(values, wide),
                *_buffers(indices, True),
                *_buffers(prefix, wide),
                _buffers(prefix_ids, True)[0],
                source.numel(),
                B,
                C,
                parts,
                block,
                wide,
                floating,
                minimum,
                small_ids,
                small_data,
                1024,
                num_warps=1,
            )
    return values, indices


def _cum_extrema(inp, dim, minimum):
    if inp.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise NotImplementedError("EVAS prefix extrema requires a supported real dtype")
    ndim = inp.ndim
    if dim < -max(ndim, 1) or dim >= max(ndim, 1):
        raise IndexError("Dimension out of range")
    dim = dim % ndim if ndim else 0
    B = inp.shape[dim] if ndim else 1
    if 2 * inp.numel() > 2147483647:
        raise OverflowError("EVAS prefix extrema component offsets exceed int32")
    source = inp
    if not inp.is_contiguous():
        source = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
        _copy_result(inp, source)
    if not inp.numel():
        return torch.empty(inp.shape, dtype=inp.dtype, device=inp.device), torch.empty(
            inp.shape, dtype=torch.int64, device=inp.device
        )
    A = math.prod(inp.shape[:dim]) if ndim else 1
    C = math.prod(inp.shape[dim + 1 :]) if ndim else 1
    return _scan_owned(source, None, A, B, C, minimum)


def _copy_result(source, target):
    shape = source.shape
    if source.dtype == torch.int64:
        shape = (*shape, 2)
        source_view = StridedBuffer(
            source,
            shape=shape,
            strides=(*[2 * s for s in source.stride()], 1),
            dtype=torch.int32,
        )
        target_view = StridedBuffer(
            target,
            shape=shape,
            strides=(*[2 * s for s in target.stride()], 1),
            dtype=torch.int32,
        )
    else:
        word = torch.int16 if source.element_size() == 2 else torch.int32
        source_view = StridedBuffer(source, dtype=word)
        target_view = StridedBuffer(target, dtype=word)
    if source.numel():
        _launch(_copy_kernel, [source_view], (), [target_view], shape)


def _with_out(input, dim, minimum, out):
    if out is not None:
        if (
            not isinstance(out, (tuple, list))
            or len(out) != 2
            or not all(isinstance(t, torch.Tensor) for t in out)
        ):
            raise TypeError("out must contain two tensors")
        if torch.is_grad_enabled() and any(t.requires_grad for t in (input, *out)):
            raise RuntimeError("out operators do not support automatic differentiation")
        for target, dtype in zip(out, (input.dtype, torch.int64)):
            if target.dtype != dtype or target.device != input.device:
                raise RuntimeError("output dtype and device must match the operation")
            if target.shape != input.shape:
                target.resize_(input.shape)
            if has_internal_overlapping(target) == MemOverlap.Yes:
                raise RuntimeError("output has internal overlap")
            if torch._C._overlaps(input, target) and (
                input.shape != target.shape
                or input.stride() != target.stride()
                or input.storage_offset() != target.storage_offset()
            ):
                raise RuntimeError("output has unsupported partial input overlap")
        if torch._C._overlaps(*out):
            raise RuntimeError("values and indices outputs must not overlap")
    values, indices = _cum_extrema(input, dim, minimum)
    if out is None:
        return values, indices
    _copy_result(values, out[0])
    _copy_result(indices, out[1])
    return out[0], out[1]


def cummax(input, dim, *, out=None):
    logger.debug("GEMS_EVAS CUMMAX")
    return _with_out(input, dim, False, out)


def cummin(input, dim, *, out=None):
    logger.debug("GEMS_EVAS CUMMIN")
    return _with_out(input, dim, True, out)


def cummax_out(self, dim, *, values, indices):
    logger.debug("GEMS_EVAS CUMMAX_OUT")
    return cummax(self, dim, out=(values, indices))


def cummin_out(self, dim, *, values, indices):
    logger.debug("GEMS_EVAS CUMMIN_OUT")
    return cummin(self, dim, out=(values, indices))
