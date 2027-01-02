"""GLU halves expressed as views of the original allocation owner."""

import logging

import torch

from flag_gems.ops.glu import glu_kernel
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .wide_arithmetic import _buffer, _launch

logger = logging.getLogger(__name__)


def glu(self, dim=-1):
    logger.debug("GEMS_EVAS GLU")
    tensor = self
    if tensor.ndim == 0:
        raise RuntimeError("glu does not support 0-dimensional tensors")
    if dim < -tensor.ndim or dim >= tensor.ndim:
        raise IndexError("Dimension out of range")
    dim %= tensor.ndim
    if tensor.shape[dim] % 2:
        raise RuntimeError("Halving dimension must be even")
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("EVAS GLU supports float16, bfloat16 and float32")
    shape = list(tensor.shape)
    shape[dim] //= 2
    shape = tuple(shape)
    output = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    if output.numel():
        first = StridedBuffer(tensor, shape=shape, strides=tensor.stride())
        second = StridedBuffer(
            tensor,
            shape=shape,
            strides=tensor.stride(),
            offset=shape[dim] * tensor.stride(dim),
        )
        _launch(glu_kernel, [first, second], (), [_buffer(output, shape)], shape)
    return output
