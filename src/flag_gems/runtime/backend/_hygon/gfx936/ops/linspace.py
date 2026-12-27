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

from flag_gems.ops.linspace import linspace as _generic_linspace
from flag_gems.ops.linspace import linspace_kernel
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def linspace(
    start, end, steps, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS_HYGON_GFX936 LINSPACE")
    if (
        type(steps) is not int
        or steps <= 1
        or type(start) not in (int, float)
        or type(end) not in (int, float)
        or device is None
        or torch.device(device).type != "cuda"
    ):
        return _generic_linspace(
            start,
            end,
            steps,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )
    out = torch.empty(
        steps, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    # Let each lane in a four-wave workgroup produce multiple adjacent values
    # on large grids, retaining the shared kernel's two-ended interpolation.
    block = 1024 if steps >= 262144 else 256
    step = (float(end) - float(start)) / (steps - 1)
    with torch_device_fn.device(out.device):
        linspace_kernel[(triton.cdiv(steps, block),)](
            out, 1, start, steps // 2, end, step, steps, BLOCK_SIZE=block
        )
    return out
