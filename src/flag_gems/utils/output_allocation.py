"""Allocate dense outputs that the caller will overwrite in full."""
import math

import torch
from torch.utils import deterministic

_SIZES = {
    torch.bool: 1,
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}


def empty_output(size, *, dtype=None, device=None, layout=None, pin_memory=None):
    options = dict(dtype=dtype, device=device)
    if layout is not None:
        options["layout"] = layout
    if pin_memory is not None:
        options["pin_memory"] = pin_memory
    dtype = torch.get_default_dtype() if dtype is None else dtype
    try:
        shape = (size,) if isinstance(size, int) else tuple(size)
    except TypeError:
        return torch.empty(size, **options)
    if (
        device is None
        or torch.device(device).type != "cuda"
        or layout not in (None, torch.strided)
        or pin_memory
        or dtype not in _SIZES
        or any(not isinstance(n, int) or n < 0 for n in shape)
        or not torch.are_deterministic_algorithms_enabled()
        or not deterministic.fill_uninitialized_memory
    ):
        return torch.empty(size, **options)
    nbytes = math.prod(shape) * _SIZES[dtype]
    if nbytes < 4096:
        return torch.empty(size, **options)
    # Storage ownership remains with the tensor; no storage or tensor is cached.
    # The caller must write every output element before returning this tensor.
    output = torch.empty((0,), dtype=dtype, device=device)
    storage = torch.UntypedStorage(nbytes, device=output.device)
    return output.set_(storage, 0, shape)
