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

from flag_gems.ops.zeros import _BLOCK_SIZE, _zeros_grid, zeros_kernel
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def zeros_like(
    x, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None
):
    logger.debug("GEMS ZEROS_LIKE")
    options = {
        "device": x.device if device is None else device,
        "dtype": x.dtype if dtype is None else dtype,
    }
    if memory_format is not None:
        options["memory_format"] = memory_format
    out = torch.empty_like(x, **options)
    N = x.numel()
    with torch_device_fn.device(x.device):
        zeros_kernel[_zeros_grid(N)](out, N, BLOCK_SIZE=_BLOCK_SIZE)
    return out
