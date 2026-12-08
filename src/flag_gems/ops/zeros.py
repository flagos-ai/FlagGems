import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.dense_fill import _fill_launch
from flag_gems.utils.kernel_launch import CUDA_FAST_PATHS
from flag_gems.utils.output_allocation import empty_output
from flag_gems.utils.shape_utils import volume

device_ = device
logger = logging.getLogger(__name__)


@triton.jit
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tle.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(output_ptr + offsets, 0.0, mask=mask)


def _zeros_fallback(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS ZEROS")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    N = volume(size)
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(device):
        zeros_kernel[grid_fn](out, N, BLOCK_SIZE=1024)
    return out


def zero_(x: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS ZERO_")
    N = x.numel()
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(x.device):
        zeros_kernel[grid_fn](x, N, BLOCK_SIZE=1024)
    return x


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    if not CUDA_FAST_PATHS:
        return _zeros_fallback(
            size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
        )
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = device_.name
    kwargs = dict(dtype=dtype, device=device)
    if layout is not None:
        kwargs["layout"] = layout
    if pin_memory is not None:
        kwargs["pin_memory"] = pin_memory
    output = empty_output(size, **kwargs)
    if output.layout != torch.strided or output.is_complex():
        return output.zero_()
    return _fill_launch(output, 0)
