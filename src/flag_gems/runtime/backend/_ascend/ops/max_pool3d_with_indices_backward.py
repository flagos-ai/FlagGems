# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math

import torch
from triton.runtime import driver

from flag_gems.ops.max_pool3d_with_indices_backward import pool3d_output_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

from ._pool3d_col2img import col2img_pool_grad, reduce_planes

logger = logging.getLogger(__name__)


def _pool_parameter(value, name, default=None):
    if value is None or isinstance(value, (tuple, list)) and len(value) == 0:
        if default is not None:
            return default
    if isinstance(value, int):
        return (value,) * 3
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return (value[0],) * 3
        if len(value) == 3:
            return tuple(value)
    raise ValueError(f"Invalid max_pool3d {name}: {value}")


def _new_grad_input(inp, dtype, channels_last):
    # torch_npu cannot allocate channels_last_3d via a memory_format argument.
    # Create the physical NDHWC allocation and return an NCDHW metadata view.
    if channels_last:
        n, c, d, h, w = inp.shape
        return torch.empty((n, d, h, w, c), dtype=dtype, device=inp.device).permute(
            0, 4, 1, 2, 3
        )
    return torch.empty(inp.shape, dtype=dtype, device=inp.device)


def max_pool3d_with_indices_backward(
    grad_output, self, kernel_size, stride, padding, dilation, ceil_mode, indices
):
    """Accumulate output gradients at the supplied indices within each input plane."""
    logger.debug("GEMS_ASCEND MAX_POOL3D_WITH_INDICES_BACKWARD")
    kernel = _pool_parameter(kernel_size, "kernel_size")
    stride = _pool_parameter(stride, "stride", kernel)
    padding = _pool_parameter(padding, "padding", (0, 0, 0))
    dilation = _pool_parameter(dilation, "dilation", (1, 1, 1))
    if min(*kernel, *stride, *dilation) <= 0:
        raise ValueError(
            "max_pool3d kernel_size, stride, and dilation must be positive"
        )
    if any(pad < 0 or pad > size // 2 for pad, size in zip(padding, kernel)):
        raise ValueError(
            "max_pool3d padding must be between zero and half the kernel size"
        )
    if self.ndim not in (4, 5) or min(self.shape[-4:]) <= 0:
        raise ValueError("max_pool3d expects a non-empty 4D or batched 5D input")

    in_spatial = self.shape[-3:]
    out_spatial = tuple(
        pool3d_output_size(*dim, ceil_mode)
        for dim in zip(in_spatial, kernel, stride, padding, dilation)
    )
    expected_shape = (*self.shape[:-3], *out_spatial)
    if (
        min(out_spatial) <= 0
        or grad_output.shape != expected_shape
        or indices.shape != expected_shape
    ):
        raise ValueError(
            "max_pool3d grad_output and indices must match the pooling output shape"
        )
    if grad_output.device != self.device or indices.device != self.device:
        raise ValueError("max_pool3d inputs must be on the same device")
    if grad_output.dtype != self.dtype or indices.dtype not in (
        torch.int64,
        torch.int32,
    ):
        raise ValueError(
            "max_pool3d expects matching input and gradient dtypes and integer indices"
        )

    channels_last = (
        self.ndim == 5
        and not self.is_contiguous()
        and self.is_contiguous(memory_format=torch.channels_last_3d)
    )
    if self.numel() == 0:
        return _new_grad_input(self, self.dtype, channels_last)

    in_volume = math.prod(in_spatial)
    grad_input = _new_grad_input(self, self.dtype, channels_last)
    contiguous = (
        not channels_last and grad_output.is_contiguous() and indices.is_contiguous()
    )
    with torch_device_fn.device(self.device):
        # Respect both the backend launch policy and the current device.
        device = torch_device_fn.current_device()
        props = driver.active.utils.get_device_properties(device)
        cores = min(get_codegen_config().max_grid_size[0], int(props["num_vectorcore"]))
        geometry = (kernel, stride, padding)
        depth_stride_one = geometry == ((2, 3, 3), (1, 2, 2), (0, 1, 1))
        regular = geometry == ((3, 3, 3), (2, 2, 2), (1, 1, 1)) or depth_stride_one
        local_reduction = (
            contiguous and in_volume <= 128 and math.prod(out_spatial) <= 16
        )
        if (
            contiguous
            and regular
            and dilation == (1, 1, 1)
            and not ceil_mode
            and not local_reduction
        ):
            return col2img_pool_grad(
                grad_output, indices, grad_input, cores, depth_stride_one
            )
        reduce_planes(
            grad_output,
            indices,
            grad_input,
            cores,
            flags=None,
            channels_last=channels_last,
            small=local_reduction,
            disjoint=geometry == ((2, 2, 2), (2, 2, 2), (0, 0, 0))
            and dilation == (1, 1, 1)
            and not ceil_mode,
        )
    return grad_input
