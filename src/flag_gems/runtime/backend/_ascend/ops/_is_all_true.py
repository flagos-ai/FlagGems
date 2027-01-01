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

"""Ascend override for ``aten::_is_all_true`` (``is_all_true``).

The generic implementation splits the tensor into ``sqrt(numel)``-sized tiles
and launches one program per tile, so a 4096x4096 tensor becomes 4096
programs (0.10x of ATen) and the 1G case 32768 programs (0.51x).  Summing the
bool bytes (0/1) in int32 is the cheapest reduction on the vector unit: a
persistent grid of one program per vector core, 8192-element tiles, and a
tiny second-stage reduction over the per-program partial sums.  Small inputs
fits a single tile and skip the second launch entirely.
"""

import logging

import torch
import triton
import triton.language as tl

from ..utils import get_vector_core_count

logger = logging.getLogger(__name__)

_BLOCK = 8192
_MIN_BLOCK = 1024


@triton.jit
def _is_all_true_sum_kernel(inp, mid, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.int32)
    for blk in range(pid, tl.cdiv(n, BLOCK), nprog):
        off = blk.to(tl.int64) * BLOCK + lane
        m = off < n
        acc += tl.load(inp + off, mask=m, other=0).to(tl.int32)
    r = tl.sum(acc, axis=0)
    tl.store(mid + pid, r)


@triton.jit
def _is_all_true_final_kernel(mid, out, nprog, n, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < nprog
    v = tl.load(mid + off, mask=m, other=0)
    r = tl.sum(v, axis=0)
    tl.store(out, r == n)


@triton.jit
def _is_all_true_oneshot_kernel(inp, out, n, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < n
    v = tl.load(inp + off, mask=m, other=0).to(tl.int32)
    r = tl.sum(v, axis=0)
    tl.store(out, r == n)


def _is_all_true(inp):
    logger.debug("GEMS_ASCEND _IS_ALL_TRUE")
    assert inp.dtype == torch.bool, "Input tensor must be of type bool"
    n = inp.numel()
    out = torch.empty([], dtype=torch.bool, device=inp.device)
    if n == 0:
        out.fill_(True)
        return out
    x8 = (
        inp.reshape(-1).view(torch.int8)
        if inp.is_contiguous()
        else inp.contiguous().reshape(-1).view(torch.int8)
    )

    if n <= _BLOCK:
        blk = _MIN_BLOCK
        while blk < n:
            blk <<= 1
        _is_all_true_oneshot_kernel[(1,)](x8, out, n, BLOCK=blk)
        return out

    cores = get_vector_core_count(inp.device, default=0) or 48
    grid = min(triton.cdiv(n, _BLOCK), cores)
    mid = torch.empty((grid,), dtype=torch.int32, device=inp.device)
    _is_all_true_sum_kernel[(grid,)](x8, mid, n, BLOCK=_BLOCK)
    _is_all_true_final_kernel[(1,)](mid, out, grid, n, BLOCK=128)
    return out
