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

from flag_gems.ops.slice_scatter import (
    IndexBackwardFunction,
    _slice_scatter_forward_impl,
    _slice_spec,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry(cache_binding=True)
@triton.jit
def _scatter_pairs(x, src, out, pairs, ODD: tl.constexpr, BLOCK: tl.constexpr):
    # Every pair stays in one row because the last dimension is even.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = tl.load(x + 2 * i + (1 - ODD), i < pairs, other=0)
    replace = tl.load(src + i, i < pairs, other=0)
    if ODD:
        data = tl.join(keep, replace)
    else:
        data = tl.join(replace, keep)
    j = tl.program_id(0) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    tl.store(out + j, tl.reshape(data, (2 * BLOCK,)), j < 2 * pairs)


def slice_scatter(inp, src, dim=0, start=None, end=None, step=1):
    logger.debug("GEMS_HYGON_GFX936 SLICE_SCATTER")
    spec = _slice_spec(inp, src, dim, start, end, step)
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexBackwardFunction.apply(spec, inp, src)
    dim, start, stop, step = spec
    n = inp.numel()
    # Other layouts must clone the entire storage including any padding.
    if (
        step == 2
        and dim == inp.ndim - 1
        and start in (0, 1)
        and stop == inp.shape[dim]
        and stop % 2 == 0
        and 0 < n < 2**31
        and inp.dtype == src.dtype
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.is_contiguous()
        and src.is_contiguous()
        and inp.storage_offset() == 0
        and inp.untyped_storage().nbytes() == n * inp.element_size()
    ):
        out = torch.empty_like(inp)
        pairs = n // 2
        block = 1024 if inp.element_size() == 2 else 512
        with torch_device_fn.device(inp.device):
            _scatter_pairs[(triton.cdiv(pairs, block),)](
                inp, src, out, pairs, start, block
            )
        return out
    return _slice_scatter_forward_impl(inp, src, spec)
