import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .cumsum import cumsum
from .wide_arithmetic import _buffer, _launch, _word_config

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True], promotion_methods=[(0, "ALWAYS_BOOL")], config=_word_config
)
@triton.jit
def _is_nonzero(value):
    return value != 0


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "ALWAYS_BOOL")], config=_word_config
)
@triton.jit
def _is_nonzero_int64(low, high):
    return (low != 0) | (high != 0)


@libentry()
@triton.jit
def nonzero_kernel(
    inp,
    prefix_sum,
    out,
    n_elements,
    shape: tl.constexpr,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int32)

    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    inp_vals = tl.load(inp + offset, mask=mask, other=0).to(tl.int1)
    out_offset = tl.load(prefix_sum + offset, mask=mask, other=0) - 1

    nonzero_mask = mask & inp_vals

    idx_flat = offset
    for dim in tl.static_range(ndim - 1, -1, -1):
        dim_size = shape[dim]
        remainder = idx_flat % dim_size
        idx_flat //= dim_size
        safe_offset = tl.where(nonzero_mask, out_offset * ndim + dim, 0)
        tl.store(out + safe_offset, remainder, mask=nonzero_mask)


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_EVAS NONZERO")

    # PyTorch treats a scalar as a one-element vector for as_tuple=True.
    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)
    inp_ndim = inp.ndim

    inp = inp.contiguous()
    n_elements = inp.numel()

    if n_elements == 0:
        out = torch.empty((0, inp_ndim), dtype=torch.int64, device=inp.device)
        return torch.unbind(out, dim=1) if as_tuple else out

    # Allocate the flat mask directly. A flatten below Autograd can lose the
    # base of singleton split allocations, whose unzip API is unsupported.
    shape = (n_elements,)
    inp_bool = torch.empty(shape, dtype=torch.bool, device=inp.device)
    if inp.dtype == torch.int64:
        words = [
            StridedBuffer(inp, shape=shape, strides=(2,), dtype=torch.int32, offset=i)
            for i in (0, 1)
        ]
        _launch(_is_nonzero_int64, words, (), [_buffer(inp_bool, shape)], shape)
    else:
        source = StridedBuffer(inp, shape=shape, strides=(1,))
        _launch(_is_nonzero, [source], (), [_buffer(inp_bool, shape)], shape)

    # This helper is also called directly by index_put, outside use_gems().
    prefix_sum = cumsum(inp_bool, dim=0, dtype=torch.int32)

    num_nonzeros = n_elements
    out = torch.empty(num_nonzeros, inp_ndim, dtype=torch.int32, device=inp.device)

    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    if inp_ndim:
        with torch_device_fn.device(inp.device):
            nonzero_kernel[grid](
                inp_bool,
                prefix_sum,
                out,
                n_elements,
                tuple(inp.shape),
                inp_ndim,
                BLOCK_SIZE=block_size,
                num_warps=1,
                num_stages=1,
            )

    num_nonzeros = prefix_sum[n_elements - 1].item()
    out = out[0:num_nonzeros].to(torch.int64)

    if as_tuple:
        return torch.unbind(out, dim=1)
    else:
        return out


def nonzero_numpy(inp):
    # Keep the backend's i32 index kernel and widen the completed result.
    # The generic wrapper imports the generic i64 kernel directly.
    logger.debug("GEMS_EVAS NONZERO_NUMPY")
    return list(nonzero(inp, as_tuple=True))
