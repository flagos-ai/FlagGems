"""Construct complex output without losing its allocation through real views."""

import logging
from dataclasses import replace

import torch
import triton
import triton.language as tl
from triton.language.extra.evas import libdevice

from flag_gems.ops.polar import polar as _generic_polar
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

from ..utils.complex import component_buffers
from .wide_arithmetic import _buffer, _launch

logger = logging.getLogger(__name__)

# _polar evaluates both libdevice.cos and libdevice.sin per element; bound the
# 1D tile so fc-opt stays within EVAS on-chip SRAM across large strided shapes.
_polar_config = replace(get_codegen_config(), max_tile_size=1024, prefer_1d_tile=True)


@pointwise_dynamic(
    promotion_methods=[((0, 1), "DEFAULT"), ((0, 1), "DEFAULT")],
    num_outputs=2,
    config=_polar_config,
)
@triton.jit
def _polar(magnitude, phase):
    phase = phase.to(tl.float32)
    return magnitude * libdevice.cos(phase), magnitude * libdevice.sin(phase)


def polar(abs, angle):
    logger.debug("GEMS_EVAS POLAR")
    if abs.dtype != torch.float32 or angle.dtype != torch.float32:
        return _generic_polar(abs, angle)
    if abs.device != angle.device:
        raise RuntimeError("Expected all tensors to be on the same device")
    shape = torch.broadcast_shapes(abs.shape, angle.shape)
    result = torch.empty(shape, dtype=torch.complex64, device=abs.device)
    if result.numel():
        _launch(
            _polar,
            [_buffer(abs, shape), _buffer(angle, shape)],
            (),
            list(component_buffers(result)),
            shape,
        )
    return result
