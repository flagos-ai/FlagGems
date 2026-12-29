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
import triton.language as tl

from flag_gems.ops.arange import _prepare_arange_args
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _iota(out, n, WIDE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offsets, offsets, offsets < n)


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_HYGON_GFX936 ARANGE")
    _, _, _, size, dtype = _prepare_arange_args(0, end, 1, dtype)
    out = torch.empty(
        (size,),
        device=runtime_device.name if device is None else device,
        dtype=dtype,
        layout=layout,
        pin_memory=pin_memory,
    )
    if size:
        # In the end-only overload the value is the index itself. Use full
        # wave64 workgroups and avoid 64-bit arithmetic on ordinary ranges.
        block = 1024 if size >= 262144 else 256
        with torch_device_fn.device(out.device):
            _iota[(triton.cdiv(size, block),)](
                out, size, size >= 2**31, block, num_warps=4
            )
    return out
