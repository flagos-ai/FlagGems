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
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.one_hot import one_hot as _generic_one_hot
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


# A bound launcher retains only the compiled kernel and grid, not the tensors.
# FlagTree lite mode needs extra arguments provided by the regular JIT path.
_LAUNCHERS = {}
_CAN_BIND = triton.__version__.startswith("3.6.") and not os.getenv("TRITON_INTERPRET")


@triton.jit
def _one_hot_wide(ids, out, classes, rows, BLOCK: tl.constexpr, ALIGNED: tl.constexpr):
    if ALIGNED:
        # Independent programs write adjacent tiles, even for a single ID.
        row = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        label = tl.load(ids + row)
        tl.store(out + row * classes + col, label == col, mask=col < classes)
    else:
        # Tile flat storage to align writes even for odd class counts.
        # BLOCK <= classes, so a tile intersects at most two adjacent rows.
        start = tl.program_id(0) * BLOCK
        row = start // classes
        offsets = start + tl.arange(0, BLOCK)
        col = offsets - row * classes
        left = tl.load(ids + row)
        right = tl.load(ids + row + 1, mask=row + 1 < rows, other=-1)
        value = tl.where(col < classes, col == left, col - classes == right)
        tl.store(out + offsets, value, mask=offsets < rows * classes)


def _encode(ids, classes, device, rows):
    out = ids.new_empty((*ids.shape, classes))
    block = 4096
    aligned = classes % 16 == 0
    bind = _CAN_BIND and not os.getenv("FLAGTREE_LITE_DIST")
    if bind:
        # Both tensors are int64. Offset views can change the JIT alignment.
        key = (device, rows, classes, ids.data_ptr() & 15, out.data_ptr() & 15)
        run = _LAUNCHERS.get(key)
        if run is not None:
            # The bound runner looks up the current stream on each launch.
            run(ids, out, classes, rows, block, aligned)
            return out

    if aligned:
        grid = ((classes + block - 1) // block, rows, 1)
    else:
        grid = ((classes * rows + block - 1) // block, 1, 1)
    kernel = _one_hot_wide[grid](ids, out, classes, rows, block, aligned)
    if bind and kernel is not None:
        if len(_LAUNCHERS) >= 128:
            _LAUNCHERS.clear()
        _LAUNCHERS[key] = kernel[grid]
    return out


def one_hot(tensor: torch.Tensor, num_classes: int = -1) -> torch.Tensor:
    logger.debug("GEMS_METAX ONE_HOT")
    if type(num_classes) is not int or not 16384 <= num_classes <= 262144:
        return _generic_one_hot(tensor, num_classes)

    rows = tensor.numel()
    if (
        1 <= rows <= 256
        and tensor.dtype == torch.int64
        and tensor.is_contiguous()
        and tensor.is_cuda
    ):
        device = tensor.get_device()
        if _is_c588(device):
            if device == torch_device_fn.current_device():
                return _encode(tensor, num_classes, device, rows)
            with torch_device_fn.device(device):
                return _encode(tensor, num_classes, device, rows)
    return _generic_one_hot(tensor, num_classes)
