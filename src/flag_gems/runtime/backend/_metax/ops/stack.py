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

from flag_gems.ops.stack import stack as _generic_stack
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _stack_transposed(a, b, c, d, out, m, n, start, TILE: tl.constexpr):
    pid = tl.program_id(0)
    slot = tl.program_id(1)
    if slot == 0:
        src = a
    elif slot == 1:
        src = b
    elif slot == 2:
        src = c
    else:
        src = d

    # Coalesce along the physical row, then write directly into the final
    # stack slice. No input-sized contiguous temporary is needed.
    tiles = tl.cdiv(n, TILE)
    rows = (pid // tiles) * TILE + tl.arange(0, TILE)
    cols = (pid % tiles) * TILE + tl.arange(0, TILE)
    values = tl.load(
        src + cols[:, None] * m + rows[None, :],
        mask=(cols[:, None] < n) & (rows[None, :] < m),
        other=0.0,
    )
    dst = out + (start + slot) * m * n
    tl.store(
        dst + rows[:, None] * n + cols[None, :],
        tl.trans(values),
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


def stack(tensors, dim=0):
    """Stack transposed FP16 matrices along a new leading dimension."""
    logger.debug("GEMS_METAX STACK")
    if dim not in (0, -3) or not tensors:
        return _generic_stack(tensors, dim)
    x = tensors[0]
    if not (
        x.is_cuda
        and x.ndim == 2
        and min(x.shape) >= 32
        and len(tensors) * x.numel() < 2**31
        and all(
            t.device == x.device
            and t.dtype == torch.float16
            and t.layout == torch.strided
            and t.shape == x.shape
            and t.stride() == (1, x.shape[0])
            and not t.requires_grad
            and not t.is_neg()
            for t in tensors
        )
    ):
        return _generic_stack(tensors, dim)

    logger.debug("GEMS_METAX STACK tiled transpose")
    m, n = x.shape
    out = torch.empty((len(tensors), m, n), dtype=x.dtype, device=x.device)
    tile = 32
    tiles = triton.cdiv(m, tile) * triton.cdiv(n, tile)
    with torch_device_fn.device(x.device):
        for start in range(0, len(tensors), 4):
            group = tuple(tensors[start : start + 4])
            grid = (tiles, len(group))
            # Padded pointers are outside the launch grid.
            args = group + (group[0],) * (4 - len(group))
            _stack_transposed[grid](*args, out, m, n, start, TILE=tile, num_warps=4)
    return out
