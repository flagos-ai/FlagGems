"""Zero all storage words of wide integer and complex tensors."""

import logging

import torch
import triton

from flag_gems.ops.zeros import zero_ as _generic_zero_
from flag_gems.ops.zeros import zeros as _generic_zeros
from flag_gems.ops.zeros_like import zeros_like as _generic_zeros_like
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
    return _zero_wide(x) if x.dtype in _word_types else _generic_zero_(x)


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_EVAS ZEROS")
    if dtype not in _word_types:
        return _generic_zeros(
            size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
        )
    if device is None:
        device = torch.device(device_.name)
    result = torch.empty(
        size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    return _zero_wide(result)


def zeros_like(
    x, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    logger.debug("GEMS_EVAS ZEROS_LIKE")
    dtype = x.dtype if dtype is None else dtype
    if dtype not in _word_types:
        return _generic_zeros_like(
            x,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
            memory_format=memory_format,
        )
    options = dict(dtype=dtype, device=x.device if device is None else device)
    for name, value in (
        ("layout", layout),
        ("pin_memory", pin_memory),
        ("memory_format", memory_format),
    ):
        if value is not None:
            options[name] = value
    return _zero_wide(torch.empty_like(x, **options))
