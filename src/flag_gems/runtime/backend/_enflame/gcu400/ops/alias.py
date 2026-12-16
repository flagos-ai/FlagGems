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

from flag_gems.ops.alias import alias as _common_alias
from flag_gems.ops.alias import alias_backward as _common_alias_backward
from flag_gems.runtime import torch_device_fn

from .alias_copy import MAX_CTAS, _alias_copy_kernel, _launch_copy

logger = logging.getLogger(__name__)

# Element-count band where the wide-lane medium tile beats the streaming tile.
MEDIUM_BAND_END = 1 << 26
TINY_MAX_ELEMENTS = 4096


def _launch_tiny(src, dst, n_elements):
    """One exactly sized tile per program keeps the launch-bound tier minimal."""
    src_view, dst_view = src.view(-1), dst.view(-1)
    block = max(triton.next_power_of_2(n_elements), 64)
    n_lanes = src_view.numel()
    n_tiles = triton.cdiv(n_lanes, block)
    grid = min(max(n_tiles, 1), MAX_CTAS)
    with torch_device_fn.device(src.device):
        _alias_copy_kernel[(grid,)](
            src_view,
            dst_view,
            n_lanes,
            BLOCK=block,
            MASKED=bool(n_lanes % block),
            num_warps=4,
        )


def _launch_medium(src, dst, n_elements):
    """Launch the medium-band copy; falls back to the shared launcher otherwise."""
    src_view, dst_view = src.view(-1), dst.view(-1)
    if src.element_size() == 2:
        block, num_warps = 16384, 4
    elif src.element_size() == 4:
        block, num_warps = 32768, 4
    else:
        _launch_copy(src, dst, n_elements)
        return
    n_lanes = src_view.numel()
    n_tiles = triton.cdiv(n_lanes, block)
    grid = min(max(n_tiles, 1), MAX_CTAS)
    with torch_device_fn.device(src.device):
        _alias_copy_kernel[(grid,)](
            src_view,
            dst_view,
            n_lanes,
            BLOCK=block,
            MASKED=bool(n_lanes % block),
            num_warps=num_warps,
        )


def alias(self):
    logger.debug("GEMS_ENFLAME_GCU400 ALIAS")
    return _common_alias(self)


def alias_backward(grad_output: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 ALIAS_BACKWARD")
    if not grad_output.is_contiguous():
        return _common_alias_backward(grad_output)
    out = torch.empty_like(grad_output)
    n_elements = out.numel()
    if n_elements == 0:
        return out
    if n_elements <= TINY_MAX_ELEMENTS:
        _launch_tiny(grad_output, out, n_elements)
    elif n_elements < MEDIUM_BAND_END:
        _launch_medium(grad_output, out, n_elements)
    else:
        _launch_large(grad_output, out, n_elements)
    return out


def _launch_large(src, dst, n_elements):
    """256 KiB per tile keeps the streaming DMA pipeline fed in the large band."""
    src_view, dst_view = src.view(-1), dst.view(-1)
    block = max((256 * 1024) // src.element_size(), 64)
    n_lanes = src_view.numel()
    n_tiles = triton.cdiv(n_lanes, block)
    grid = min(max(n_tiles, 1), MAX_CTAS)
    with torch_device_fn.device(src.device):
        _alias_copy_kernel[(grid,)](
            src_view,
            dst_view,
            n_lanes,
            BLOCK=block,
            MASKED=bool(n_lanes % block),
            num_warps=4,
        )
