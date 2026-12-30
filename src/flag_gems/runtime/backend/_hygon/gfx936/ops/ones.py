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

from flag_gems.ops.ones import ones_kernel
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def ones(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_HYGON_GFX936 ONES")
    out = torch.empty(
        size,
        dtype=dtype,
        layout=layout,
        device=runtime_device.name if device is None else device,
        pin_memory=pin_memory,
    )
    n = out.numel()
    if n:
        # Aim for 16 bytes per wave64 lane across four waves, while keeping
        # enough independent workgroups for short fills.
        block = 2048 if out.element_size() <= 2 and n >= 524288 else 1024
        with torch_device_fn.device(out.device):
            ones_kernel[(triton.cdiv(n, block),)](out, n, block)
    return out
