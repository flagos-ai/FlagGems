"""Real component views that preserve a complex tensor's allocation owner."""

import torch

from flag_gems.utils.shape_utils import broadcasted_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer


def component_buffers(tensor, shape=None):
    dtype = torch.float16 if tensor.dtype == torch.complex32 else torch.float32
    shape = tensor.shape if shape is None else shape
    strides = broadcasted_stride(
        tensor.shape, tuple(2 * stride for stride in tensor.stride()), shape
    )
    return tuple(
        StridedBuffer(
            tensor, shape=shape, strides=strides, dtype=dtype, offset=component
        )
        for component in (0, 1)
    )
