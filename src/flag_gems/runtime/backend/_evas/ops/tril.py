"""Triangular copies and zero-only updates over owned component views."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.tril import _has_internal_overlap_from_strides
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _triangular(
    Low,
    High,
    OutLow,
    OutHigh,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    SOURCE_STRIDES: tl.constexpr,
    TARGET_STRIDES: tl.constexpr,
    DIAGONAL: tl.constexpr,
    KEEP_ALL: tl.constexpr,
    CLEAR_ALL: tl.constexpr,
    INPLACE: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    position = tl.where(valid, index, 0)
    source = tl.full((BLOCK,), 0, tl.int32)
    target = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = position % SHAPE[axis]
        position = position // SHAPE[axis]
        target += coordinate * TARGET_STRIDES[axis]
        if not INPLACE:
            source += coordinate * SOURCE_STRIDES[axis]
        if axis == len(SHAPE) - 1:
            column = coordinate
        elif axis == len(SHAPE) - 2:
            row = coordinate
    if KEEP_ALL:
        clear = tl.full((BLOCK,), False, tl.int1)
    elif CLEAR_ALL:
        clear = tl.full((BLOCK,), True, tl.int1)
    else:
        clear = column > row + DIAGONAL
    if INPLACE:
        # All writes commute even for expanded or overlapping input views.
        # Writing kept values back would race with a different row's zero.
        tl.store(OutLow + target, 0, valid & clear)
        if WIDE:
            tl.store(OutHigh + target, 0, valid & clear)
    elif CLEAR_ALL:
        tl.store(OutLow + target, 0, valid)
        if WIDE:
            tl.store(OutHigh + target, 0, valid)
    else:
        low = tl.load(Low + source)
        tl.store(OutLow + target, tl.where(clear, 0, low), valid)
        if WIDE:
            high = tl.load(High + source)
            tl.store(OutHigh + target, tl.where(clear, 0, high), valid)


def _check(input):
    if input.ndim < 2:
        raise RuntimeError("tril: input tensor must have at least 2 dimensions")
    if input.device.type != "lpu":
        raise RuntimeError("EVAS tril requires LPU tensors")
    if input.dtype not in (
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
        raise NotImplementedError("EVAS tril requires a supported real dtype")


def _launch(input, out, diagonal, inplace=False):
    if not input.numel():
        return out
    rows, columns = input.shape[-2:]
    keep_all, clear_all = diagonal >= columns - 1, diagonal <= -rows
    if inplace and keep_all:
        return out
    # Huge public diagonals need not enter device integer arithmetic.
    diagonal = min(max(diagonal, -rows), columns - 1)
    wide = input.element_size() == 8
    factor = 2 if wide else 1
    for tensor in (input, out):
        span = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        if factor * max(tensor.numel(), span + 1) > 2147483647:
            raise OverflowError("tril component offsets exceed int32")
    word = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[
        input.element_size()
    ]

    def buffers(tensor):
        low = StridedBuffer(
            tensor,
            shape=tensor.shape,
            strides=tuple(factor * s for s in tensor.stride()),
            dtype=word,
        )
        high = (
            StridedBuffer(
                tensor,
                shape=tensor.shape,
                strides=tuple(factor * s for s in tensor.stride()),
                dtype=word,
                offset=1,
            )
            if wide
            else low
        )
        return low, high

    with torch_device_fn.device(input.device):
        _triangular[(triton.cdiv(input.numel(), 512),)](
            *buffers(input),
            *buffers(out),
            input.numel(),
            tuple(input.shape),
            tuple(factor * s for s in input.stride()),
            tuple(factor * s for s in out.stride()),
            diagonal,
            keep_all,
            clear_all,
            inplace,
            wide,
            512,
            num_warps=1,
        )
    return out


def tril(input, diagonal=0):
    logger.debug("GEMS_EVAS TRIL")
    _check(input)
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    return _launch(input, out, int(diagonal))


def tril_(input, diagonal=0):
    logger.debug("GEMS_EVAS TRIL_")
    _check(input)
    return _launch(input, input, int(diagonal), inplace=True)


def tril_out(input, diagonal=0, *, out=None):
    logger.debug("GEMS_EVAS TRIL_OUT")
    if out is None:
        return tril(input, diagonal)
    _check(input)
    if out.dtype != input.dtype or out.device != input.device:
        raise RuntimeError("out dtype and device must match input")
    overlap = torch._C._overlaps(input, out)
    same_view = (
        overlap
        and input.shape == out.shape
        and input.stride() == out.stride()
        and input.storage_offset() == out.storage_offset()
    )
    diagonal = int(diagonal)
    temporary = tril(input, diagonal) if overlap and not same_view else None
    if out.shape != input.shape:
        out.resize_(input.shape)
    if input.numel() and _has_internal_overlap_from_strides(out):
        clear_all = diagonal <= -input.shape[-2]
        keep_same_view = same_view and diagonal >= input.shape[-1] - 1
        if not (clear_all or keep_same_view):
            raise RuntimeError("output has internal overlap")
    if overlap and not same_view:
        # Preserve input values before updating a different aliased view.
        if diagonal <= -input.shape[-2]:
            return _launch(input, out, diagonal)
        return _launch(temporary, out, input.shape[-1] - 1)
    return _launch(input, out, diagonal, inplace=same_view)
