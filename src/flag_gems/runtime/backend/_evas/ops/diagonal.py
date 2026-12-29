"""Diagonal writes with explicit strides and an owning output allocation."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@triton.jit
def _copy_diagonal(
    source,
    out,
    length,
    batch_shape: tl.constexpr,
    input_strides: tl.constexpr,
    output_strides: tl.constexpr,
    output_offset: tl.constexpr,
    words: tl.constexpr,
    BLOCK: tl.constexpr,
):
    remaining = tl.program_id(1)
    input_base = tl.full((), 0, tl.int32)
    output_base = tl.full((), output_offset, tl.int32)
    for axis in tl.static_range(len(batch_shape) - 1, -1, -1):
        coordinate = remaining % batch_shape[axis]
        remaining //= batch_shape[axis]
        input_base += coordinate * input_strides[axis]
        output_base += coordinate * output_strides[axis]
    begin = tl.program_id(0) * BLOCK
    input_base += begin * input_strides[-1]
    output_base += begin * output_strides[-1]
    # Rebase the scalar pointers before forming the vector indices. The SDK's
    # scatter byte offsets are 32-bit even when the allocation exceeds 4 GiB.
    source_block = source + input_base * words
    output_block = out + output_base * words
    offsets = tl.arange(0, BLOCK)
    mask = begin + offsets < length
    for word in tl.static_range(words):
        value = tl.load(
            source_block + offsets * input_strides[-1] * words + word, mask, 0
        )
        tl.store(
            output_block + offsets * output_strides[-1] * words + word, value, mask
        )


def _copy_to_diagonal(source, result, offset, dim1, dim2):
    if not source.numel():
        return result
    strides = tuple(
        stride
        for axis, stride in enumerate(result.stride())
        if axis not in (dim1, dim2)
    ) + (result.stride(dim1) + result.stride(dim2),)
    storage_offset = max(-offset, 0) * result.stride(dim1) + max(
        offset, 0
    ) * result.stride(dim2)
    source = source.contiguous()
    # Copy wide values as words instead of letting the SDK narrow their type.
    word_dtype = {
        torch.int64: torch.int32,
        torch.complex64: torch.int32,
        torch.complex32: torch.int16,
    }.get(source.dtype)
    if word_dtype is not None:
        shape = tuple(source.shape) + (2,)
        source_buffer = StridedBuffer(
            source,
            shape=shape,
            strides=tuple(2 * stride for stride in source.stride()) + (1,),
            dtype=word_dtype,
        )
        output_buffer = StridedBuffer(
            result,
            shape=tuple(result.shape) + (2,),
            strides=tuple(2 * stride for stride in result.stride()) + (1,),
            dtype=word_dtype,
        )
    else:
        source_buffer, output_buffer = source, result
    batch = source.numel() // source.shape[-1]
    with torch_device_fn.device(source.device):
        _copy_diagonal[(triton.cdiv(source.shape[-1], 64), batch)](
            source_buffer,
            output_buffer,
            source.shape[-1],
            tuple(source.shape[:-1]),
            source.stride(),
            strides,
            storage_offset,
            2 if word_dtype is not None else 1,
            BLOCK=64,
        )
    return result


def _dimensions(rank, dim1, dim2):
    if not -rank <= dim1 < rank or not -rank <= dim2 < rank:
        raise IndexError("Dimension out of range")
    dim1, dim2 = dim1 % rank, dim2 % rank
    if dim1 == dim2:
        raise RuntimeError("diagonal dimensions cannot be identical")
    return dim1, dim2


def diag_embed(x, offset=0, dim1=-2, dim2=-1):
    logger.debug("GEMS_EVAS DIAG_EMBED")
    if x.ndim == 0:
        raise IndexError("Dimension out of range")
    dim1, dim2 = _dimensions(x.ndim + 1, dim1, dim2)
    if dim1 > dim2:
        dim1, dim2, offset = dim2, dim1, -offset
    shape = list(x.shape[:-1])
    diagonal_size = x.shape[-1] + abs(offset)
    shape.insert(dim1, diagonal_size)
    shape.insert(dim2, diagonal_size)
    result = torch.zeros(shape, dtype=x.dtype, device=x.device)
    return _copy_to_diagonal(x, result, offset, dim1, dim2)


def diagonal_backward(grad_output, input_sizes, offset, dim1, dim2):
    logger.debug("GEMS_EVAS DIAGONAL_BACKWARD")
    dim1, dim2 = _dimensions(len(input_sizes), dim1, dim2)
    result = torch.zeros(
        input_sizes, dtype=grad_output.dtype, device=grad_output.device
    )
    return _copy_to_diagonal(grad_output, result, offset, dim1, dim2)
