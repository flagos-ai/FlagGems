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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _count(x, bins, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    idx = tl.load(x + offsets, mask=mask, other=0).to(tl.int64)
    tl.atomic_add(bins + idx, 1, mask=mask, sem="relaxed")


def bincount(inp, weights=None, minlength=0):
    from flag_gems.ops.bincount import bincount as common_bincount

    from .add import add_
    from .max import max as max_value
    from .min import min as min_value

    logger.debug("GEMS_CAMBRICON BINCOUNT")
    if weights is not None or not inp.numel():
        return common_bincount(inp, weights, minlength)
    if minlength < 0:
        raise RuntimeError("minlength must be non-negative")
    if inp.ndim != 1 or inp.dtype not in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("bincount expects a 1-d integer tensor")
    x = inp.contiguous()
    if min_value(x).item() < 0:
        raise RuntimeError("bincount only supports non-negative inputs")
    size = max(minlength, int(max_value(x).item()) + 1)
    # MLU590 has no int64 atomic add. Bound the count per bin by the
    # number of elements in a chunk, then merge chunks in int64.
    result = None
    with torch_device_fn.device(x.device):
        for part in x.split(1 << 30):
            bins = torch.zeros(size, dtype=torch.int32, device=x.device)
            n = part.numel()
            _count[(triton.cdiv(n, 1024),)](part, bins, n, 1024)
            if result is None:
                result = bins.to(torch.int64)
            else:
                add_(result, bins)
    return result
