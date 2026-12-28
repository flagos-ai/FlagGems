"""Reflection padding by bounded coordinate mirrors and owned component views."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _reflect(
    Low,
    High,
    OutLow,
    OutHigh,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    OUT_SHAPE: tl.constexpr,
    IN_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    LEFT: tl.constexpr,
    TOP: tl.constexpr,
    SPATIAL: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    position = tl.where(valid, index, 0)
    source = tl.full((BLOCK,), 0, tl.int32)
    destination = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = position % OUT_SHAPE[axis]
        position = position // OUT_SHAPE[axis]
        destination += coordinate * OUT_STRIDES[axis]
        if axis == len(SHAPE) - 1:
            shifted = coordinate - LEFT
            mirrored = (SHAPE[axis] - 1) - (shifted - (SHAPE[axis] - 1))
            coordinate = tl.where(
                shifted < 0,
                -shifted,
                tl.where(shifted >= SHAPE[axis], mirrored, shifted),
            )
        elif SPATIAL == 2 and axis == len(SHAPE) - 2:
            shifted = coordinate - TOP
            mirrored = (SHAPE[axis] - 1) - (shifted - (SHAPE[axis] - 1))
            coordinate = tl.where(
                shifted < 0,
                -shifted,
                tl.where(shifted >= SHAPE[axis], mirrored, shifted),
            )
        source += coordinate * IN_STRIDES[axis]
    value = tl.load(Low + source)
    tl.store(OutLow + destination, value, valid)
    if WIDE:
        value_high = tl.load(High + source)
        tl.store(OutHigh + destination, value_high, valid)


def _reflection(input, padding, spatial, out=None):
    if not isinstance(padding, (tuple, list)) or len(padding) != 2 * spatial:
        raise ValueError("padding has the wrong length")
    padding = tuple(int(value) for value in padding)
    if any(value < 0 for value in padding):
        raise ValueError("padding values must be >= 0")
    if input.ndim not in (spatial + 1, spatial + 2):
        raise ValueError("input has the wrong rank for reflection padding")
    if input.shape[-spatial - 1] <= 0:
        raise ValueError("reflection input channels must be nonzero")
    if input.device.type != "lpu":
        raise ValueError("reflection padding requires LPU input")
    if input.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise NotImplementedError(
            "EVAS reflection padding requires a supported real dtype"
        )
    shape = list(input.shape)
    for axis in range(spatial):
        size = input.shape[-1 - axis]
        before, after = padding[2 * axis : 2 * axis + 2]
        if size <= 0 or before >= size or after >= size:
            raise ValueError("padding must be smaller than its spatial input dimension")
        shape[-1 - axis] += before + after
    shape = tuple(shape)
    if out is None:
        out = torch.empty(shape, dtype=input.dtype, device=input.device)
    else:
        if out.device != input.device or out.dtype != input.dtype:
            raise ValueError("out dtype and device must match input")
        overlap = torch._C._overlaps(input, out)
        if overlap and (
            any(padding)
            or out.shape != input.shape
            or out.stride() != input.stride()
            or out.storage_offset() != input.storage_offset()
        ):
            raise RuntimeError("reflection output has unsupported input overlap")
        if out.shape != shape:
            out.resize_(shape)
        if has_internal_overlapping(out) == MemOverlap.Yes:
            raise RuntimeError("reflection output has internal overlap")
    if not out.numel():
        return out
    wide = input.element_size() == 8
    factor = 2 if wide else 1
    for tensor in (input, out):
        span = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        if factor * max(tensor.numel(), span + 1) > 2147483647:
            raise OverflowError("reflection component offsets exceed int32")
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
        _reflect[(triton.cdiv(out.numel(), 512),)](
            *buffers(input),
            *buffers(out),
            out.numel(),
            tuple(input.shape),
            shape,
            tuple(factor * s for s in input.stride()),
            tuple(factor * s for s in out.stride()),
            padding[0],
            padding[2] if spatial == 2 else 0,
            spatial,
            wide,
            512,
            num_warps=1,
        )
    return out


def reflection_pad1d(input, padding):
    logger.debug("GEMS_EVAS REFLECTION_PAD1D")
    return _reflection(input, padding, 1)


def reflection_pad1d_out(input, padding, out):
    logger.debug("GEMS_EVAS REFLECTION_PAD1D_OUT")
    return _reflection(input, padding, 1, out)


def reflection_pad2d(input, padding):
    logger.debug("GEMS_EVAS REFLECTION_PAD2D")
    return _reflection(input, padding, 2)


def reflection_pad2d_out(input, padding, out):
    logger.debug("GEMS_EVAS REFLECTION_PAD2D_OUT")
    return _reflection(input, padding, 2, out)
