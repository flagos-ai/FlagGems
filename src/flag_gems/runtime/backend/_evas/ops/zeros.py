"""EVAS tiled zero stores and word-wise fills for wide dtypes."""

import logging

import torch
import triton

from flag_gems.ops.zeros import zero_ as _generic_zero_
from flag_gems.ops.zeros import zeros_kernel
from flag_gems.runtime import device as device_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .full import _fill_int64_words

logger = logging.getLogger(__name__)

_word_types = {
    torch.int64: torch.int32,
    torch.uint64: torch.int32,
    torch.float64: torch.int32,
    torch.complex32: torch.int16,
    torch.complex64: torch.int32,
}


_ZERO_BLOCK_BYTES = 16 * 1024


def _zero_wide(tensor):
    if not tensor.numel():
        return tensor
    # Fill dense physical storage directly, preserving a transpose's layout.
    # For a partial strided view use a complete device temporary and copy it
    # back through torch-lpu, so untouched elements of its owner stay intact.
    dense = torch.ops.aten.is_non_overlapping_and_dense(  # allow-torch-compute: layout metadata query
        tensor
    )
    target = (
        tensor
        if dense
        else torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    )
    word_dtype = _word_types[tensor.dtype]
    n = target.numel() * (target.element_size() // word_dtype.itemsize)
    words = StridedBuffer(target, shape=(n,), strides=(1,), dtype=word_dtype)
    with torch_device_fn.device(tensor.device):
        _fill_int64_words[(triton.cdiv(n, 1024),)](words, n, 0, 0, BLOCK=1024)
    if target is not tensor:
        tensor.copy_(target)
    return tensor


def zero_(x):
    logger.debug("GEMS_EVAS ZERO_")
    if x.dtype in _word_types:
        return _zero_wide(x)
    if not x.is_contiguous():
        return _generic_zero_(x)
    n = x.numel()
    if n:
        # Keep the original storage and split layout; only the indexing is flat.
        block_size = _ZERO_BLOCK_BYTES // x.element_size()
        grid = (triton.cdiv(n, block_size),)
        with torch_device_fn.device(x.device):
            zeros_kernel[grid](x, n, BLOCK_SIZE=block_size)
    return x


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_EVAS ZEROS")
    if device is None:
        device = torch.device(device_.name)
    result = torch.empty(
        size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    return zero_(result)


def zeros_like(
    x, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    logger.debug("GEMS_EVAS ZEROS_LIKE")
    # The requested memory format can change contiguity. Dispatch on the output.
    result = torch.empty_like(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        memory_format=memory_format,
    )
    return zero_(result)
