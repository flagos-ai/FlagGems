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

_NUM_SIPS = 24
_MAX_GRID = _NUM_SIPS
_SMALL_WORDS = 8192
_MID_WORDS = 4 << 20
_LARGE_WORDS = 12 << 20
_MID_BLOCK = 16384
_LARGE_BLOCK = 65536
_HUGE_BLOCK = 32768


@libentry()
@triton.jit(do_not_specialize=["N"])
def _zero_flat_kernel(
    Out,
    N,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            tl.store(Out + off, 0)
        else:
            tl.store(Out + off, 0, mask=off < N)


def _choose_launch(n_words):
    if n_words <= _SMALL_WORDS:
        return max(64, triton.next_power_of_2(n_words)), 4, 1
    if n_words <= _MID_WORDS:
        block, num_warps = _MID_BLOCK, 2
    elif n_words <= _LARGE_WORDS:
        block, num_warps = _LARGE_BLOCK, 1
    else:
        block, num_warps = _HUGE_BLOCK, 2
    grid = min(triton.cdiv(n_words, block), _MAX_GRID)
    return block, num_warps, grid


def trunc_backward(
    grad_output: torch.Tensor, self: torch.Tensor = None
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 TRUNC_BACKWARD")
    # Allocate a dense buffer: grad_output may be an expanded view with stride
    # 0, and the flat store walks offsets 0..numel-1.
    out = torch.empty_like(grad_output, memory_format=torch.contiguous_format)
    n_bytes = out.numel() * out.element_size()
    if n_bytes == 0:
        return out
    flat = out.reshape(-1)
    view = flat.view(torch.int32) if n_bytes % 4 == 0 else flat.view(torch.uint8)
    n_words = view.numel()
    block, num_warps, grid = _choose_launch(n_words)
    with torch_device_fn.device(out.device):
        _zero_flat_kernel[(grid,)](
            view,
            n_words,
            BLOCK=block,
            EVEN=(n_words % block == 0),
            num_warps=num_warps,
        )
    return out
