import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def negative_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, -x, mask=mask)


def _launch_negative(x: torch.Tensor, out: torch.Tensor):
    assert x.dtype == out.dtype, "Input and output must have the same dtype"
    assert (
        x.numel() == out.numel()
    ), "Input and output must have the same number of elements"
    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert out.is_contiguous(), "Output tensor must be contiguous"

    n_elements = x.numel()
    if n_elements == 0:
        return out

    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(x.device):
        negative_kernel[grid](
            x,
            out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return out


def negative(x: torch.Tensor):
    logger.debug("GEMS_EVAS NEGATIVE")
    x = x.contiguous()
    out = torch.empty_like(x)
    _launch_negative(x, out)
    return out


def negative_out(x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS_EVAS NEGATIVE_OUT")
    _launch_negative(x, out)
    return out
