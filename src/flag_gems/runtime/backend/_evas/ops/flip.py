"""Flip using non-negative gather indices supported by the EVAS SDK."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@triton.jit
def _flip(
    source,
    out,
    n,
    shape: tl.constexpr,
    strides: tl.constexpr,
    flipped: tl.constexpr,
    words: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    remaining = offsets
    index = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        if flipped[axis]:
            coordinate = shape[axis] - 1 - coordinate
        index += coordinate * strides[axis]
    # The SDK's gather rejects negative indices, even when a shifted base
    # makes them valid addresses. Keep the original base and positive indices.
    index = tl.where(mask, index, 0)
    if words:
        low = tl.load(source + 2 * index, mask, 0)
        high = tl.load(source + 2 * index + 1, mask, 0)
        tl.store(out + 2 * offsets, low, mask)
        tl.store(out + 2 * offsets + 1, high, mask)
    else:
        value = tl.load(source + index, mask, 0)
        tl.store(out + offsets, value, mask)


def flip(tensor, dims):
    logger.debug("GEMS_EVAS FLIP")
    flipped = [False] * tensor.ndim
    for dim in dims:
        if dim < -tensor.ndim or dim >= tensor.ndim:
            raise IndexError("Dimension out of range")
        dim %= tensor.ndim
        if flipped[dim]:
            raise RuntimeError("dim appears multiple times in the list of dims")
        flipped[dim] = True
    if not any(flipped) or tensor.numel() <= 1:
        return tensor.clone()
    source = tensor.contiguous()
    output = torch.empty_like(tensor)
    result = (
        output
        if output.is_contiguous()
        else torch.empty(source.shape, dtype=source.dtype, device=source.device)
    )
    word_storage = source.dtype == torch.int64
    source_ptr, out_ptr = source, result
    if word_storage:
        source_ptr = StridedBuffer(
            source, shape=(2 * source.numel(),), strides=(1,), dtype=torch.int32
        )
        out_ptr = StridedBuffer(
            result, shape=(2 * result.numel(),), strides=(1,), dtype=torch.int32
        )
    with torch_device_fn.device(source.device):
        _flip[(triton.cdiv(source.numel(), 512),)](
            source_ptr,
            out_ptr,
            source.numel(),
            tuple(source.shape),
            source.stride(),
            tuple(flipped),
            word_storage,
            BLOCK=512,
        )
    # Preserve dense transposed output layouts as empty_like does in ATen.
    if output is not result:
        output.copy_(result)
    return output
