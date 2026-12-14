"""Owned-buffer roll with exact integer component copies."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.roll import (
    _as_tuple,
    _is_empty_sequence,
    _normalize_roll_dims,
    validate_inputs,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _roll_kernel(
    A0,
    A1,
    B0,
    B1,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    SHIFTS: tl.constexpr,
    FLAT: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    position = tl.where(valid, index, 0)
    if FLAT:
        position = tl.where(
            position >= SHIFTS[0], position - SHIFTS[0], position + (N - SHIFTS[0])
        )
    offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = position % SHAPE[axis]
        position = position // SHAPE[axis]
        if not FLAT:
            coordinate = tl.where(
                coordinate >= SHIFTS[axis],
                coordinate - SHIFTS[axis],
                coordinate + (SHAPE[axis] - SHIFTS[axis]),
            )
        offset += coordinate * STRIDES[axis]
    output = tl.where(valid, index, 0)
    if WIDE:
        output *= 2
    low = tl.load(A0 + offset)
    tl.store(B0 + output, low, valid)
    if WIDE:
        high = tl.load(A1 + offset)
        tl.store(B1 + output, high, valid)


def roll(inp, shifts, dims=None):
    logger.debug("GEMS_EVAS ROLL")
    tensor = inp
    validate_inputs(tensor, shifts, dims)
    flat = dims is None or _is_empty_sequence(dims)
    if flat:
        normalized = (_as_tuple(shifts)[0] % max(tensor.numel(), 1),)
    else:
        normalized = tuple(
            _normalize_roll_dims(tensor.shape, _as_tuple(shifts), _as_tuple(dims))
        )
    if tensor.is_complex() or tensor.dtype == torch.float64:
        raise NotImplementedError(
            "EVAS roll requires a supported real or integer dtype"
        )
    output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    if not output.numel():
        return output
    if output.numel() > 2147483647:
        raise OverflowError("EVAS roll indexing exceeds int32")
    word_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[
        tensor.element_size()
    ]
    wide = tensor.element_size() == 8
    factor = 2 if wide else 1
    span = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    if factor * max(output.numel(), span + 1) > 2147483647:
        raise OverflowError("EVAS roll component offsets exceed int32")

    def buffers(value):
        return (
            [
                StridedBuffer(
                    value,
                    shape=value.shape,
                    strides=tuple(factor * s for s in value.stride()),
                    dtype=word_dtype,
                    offset=word,
                )
                for word in (0, 1)
            ]
            if wide
            else [StridedBuffer(value, dtype=word_dtype)] * 2
        )

    with torch_device_fn.device(tensor.device):
        _roll_kernel[(triton.cdiv(output.numel(), 1024),)](
            *buffers(tensor),
            *buffers(output),
            output.numel(),
            tuple(tensor.shape),
            tuple(factor * s for s in tensor.stride()),
            normalized,
            flat,
            wide,
            1024,
            num_warps=1,
        )
    return output
