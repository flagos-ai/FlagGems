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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.count_nonzero import count_nonzero as _generic_count_nonzero
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


@libentry()
@triton.jit
def _count_rows_kernel(x, out, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(x + row * width + col, mask=col < width, other=0)
    count = tl.sum((values != 0).to(tl.int32), axis=0)
    tl.store(out + row, count.to(tl.int64))


def _count_rows(x):
    width = x.shape[-1]
    rows = x.numel() // width
    out = torch.empty(x.shape[:-1], dtype=torch.int64, device=x.device)
    with torch_device_fn.device(x.device):
        _count_rows_kernel[(rows,)](
            x, out, width, triton.next_power_of_2(width), num_warps=4
        )
    return out


def count_nonzero(x, dim=None):
    logger.debug("GEMS_METAX_XCORE1089 COUNT_NONZERO")
    if (
        x.ndim >= 2
        and dim in (-1, x.ndim - 1)
        and 2049 <= x.shape[-1] <= 16384
        and 0 < x.numel() <= 2**24
        and x.dtype in (torch.bool, torch.int32, torch.bfloat16, torch.float32)
        and x.is_cuda
        and x.layout == torch.strided
        and x.is_contiguous()
        and _is_c588(x.device.index)
    ):
        return _count_rows(x)
    return _generic_count_nonzero(x, dim)
