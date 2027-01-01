# Copyright 2026 FlagOS Contributors
#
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

import torch
import triton

from flag_gems.runtime import torch_device_fn

from ..utils import TOTAL_CORE_NUM
from .full import check_dtype, full_scalar_kernel, full_tensor_kernel

logger = logging.getLogger(__name__)


def full_like(
    x,
    fill_value,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=None,
):
    logger.debug("GEMS_CAMBRICON FULL_LIKE")
    if device is None:
        device = x.device
    if dtype is None:
        dtype = x.dtype
    if dtype == torch.bool:
        fill_value = bool(fill_value)
    else:
        fill_value = check_dtype(fill_value, dtype, device)
    out = torch.empty_like(
        x,
        device=device,
        dtype=dtype,
        layout=layout,
        pin_memory=pin_memory,
        memory_format=memory_format or torch.preserve_format,
    )
    if out.numel() == 0:
        return out
    N = out.numel()
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(device):
        if isinstance(fill_value, torch.Tensor):
            full_tensor_kernel[grid_fn](
                out,
                N,
                fill_value,
            )
        else:
            full_scalar_kernel[grid_fn](
                out,
                N,
                fill_value,
            )
    return out
