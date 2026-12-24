"""Complex phase with component pointers that retain the allocation owner."""

import logging

import torch

from ..utils.complex import component_buffers
from ._angle_base import angle as _generic_angle
from ._angle_base import angle_func
from .wide_arithmetic import _buffer, _launch, to_fp32

logger = logging.getLogger(__name__)


def angle(input_tensor):
    logger.debug("GEMS_EVAS ANGLE")
    if input_tensor.dtype == torch.int64:
        return _generic_angle(to_fp32(input_tensor))
    if input_tensor.dtype not in (torch.complex32, torch.complex64):
        return _generic_angle(input_tensor)
    dtype = torch.float16 if input_tensor.dtype == torch.complex32 else torch.float32
    result = torch.empty(input_tensor.shape, dtype=dtype, device=input_tensor.device)
    if result.numel():
        _launch(
            angle_func,
            list(component_buffers(input_tensor)),
            (),
            [_buffer(result, result.shape)],
            result.shape,
        )
    return result
