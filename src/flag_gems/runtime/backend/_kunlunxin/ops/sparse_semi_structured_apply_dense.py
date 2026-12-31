# Copyright 2026, The FlagOS Contributors.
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

"""Use byte-addressed masks on KL3, including unaligned storage offsets."""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.sparse_semi_structured_apply_dense import (
    _BLOCK_C,
    _BLOCK_R,
    _NUM_WARPS,
)
from flag_gems.ops.sparse_semi_structured_apply_dense import (
    _sparse_semi_structured_apply_dense as _generic_apply,
)
from flag_gems.ops.sparse_semi_structured_apply_dense import _validate
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_INT32_MAX = (1 << 31) - 1
# Leave room for the final cluster increment in the signed i32 grid loop.
_MAX_GRID_PROGRAMS = 1 << 30


def _iter_grids(row_blocks, col_blocks):
    for col_start in range(0, col_blocks, _MAX_GRID_PROGRAMS):
        width = min(col_blocks - col_start, _MAX_GRID_PROGRAMS)
        step = _MAX_GRID_PROGRAMS // width
        for row_start in range(0, row_blocks, step):
            yield (min(row_blocks - row_start, step), width), row_start, col_start


@triton.jit
def _sssd_apply_kernel(
    X,
    M,
    OUT,
    mask_stride,
    sr,
    sc,
    cols,
    row_start,
    col_start,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if WIDE_OFFSETS:
        # Widen before multiplying by the block size or a tensor stride.
        pid_r = pid_r.to(tl.int64)
        pid_c = pid_c.to(tl.int64)

    r = (pid_r + row_start) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = (pid_c + col_start) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_bounds = c[None, :] < cols

    # Each 8x8 tile has four 4x4 quadrants. Each byte holds two rows
    # of one quadrant. Read it directly to avoid a cross-core reshape.
    i = r % 8
    j = c % 8
    byte = (4 * (i // 4) + (i % 4) // 2)[:, None] + (2 * (j // 4))[None, :]
    bit = (4 * (i % 2))[:, None] + (j % 4)[None, :]
    tile = (r // 8)[:, None] * mask_stride + ((c // 8) * 8)[None, :]
    packed = tl.load(M + tile + byte, mask=in_bounds, other=0)
    keep = ((packed.to(tl.int32) >> bit) & 1) != 0

    value = tl.load(X + r[:, None] * sr + c[None, :] * sc, mask=in_bounds, other=0)
    tl.store(
        OUT + r[:, None] * cols + c[None, :], tl.where(keep, value, 0), mask=in_bounds
    )


def sparse_semi_structured_apply_dense(input, thread_masks):
    rows, cols, sr, sc, mask_stride = _validate(input, thread_masks)
    with torch_device_fn.device(input.device):
        if triton.runtime.driver.active.get_current_target().arch != 3:
            return _generic_apply(input, thread_masks)
        logger.debug("GEMS_KUNLUNXIN SPARSE_SEMI_STRUCTURED_APPLY_DENSE")
        if input.device != thread_masks.device:
            raise RuntimeError("Expected input and mask on the same device")
        out = input.new_empty((rows, cols))
        if not out.numel():
            return out
        # Include the last byte of a partial 8x8 mask tile.
        wide = (
            max(
                (rows - 1) * sr + (cols - 1) * sc,
                rows * cols - 1,
                ((rows - 1) // 8) * mask_stride + ((cols - 1) // 8) * 8 + 7,
            )
            > _INT32_MAX
        )
        # Fully masked rows can emit zero-byte DMA on KL3. Tile rows exactly.
        block_r = _BLOCK_R if rows % _BLOCK_R == 0 else 1
        # Select integer words to preserve NaN payloads and signed zeros.
        words = input.view(torch.int16)
        result = out.view(torch.int16)
        grids = _iter_grids(rows // block_r, triton.cdiv(cols, _BLOCK_C))
        for grid, row_start, col_start in grids:
            _sssd_apply_kernel[grid](
                words,
                thread_masks,
                result,
                mask_stride,
                sr,
                sc,
                cols,
                row_start,
                col_start,
                BLOCK_R=block_r,
                BLOCK_C=_BLOCK_C,
                WIDE_OFFSETS=wide,
                num_warps=_NUM_WARPS,
            )
        return out


def _sparse_semi_structured_apply_dense(input, thread_masks):
    warnings.warn(
        "_sparse_semi_structured_apply_dense is deprecated "
        "and will be removed in a future release; "
        "use sparse_semi_structured_apply_dense instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_semi_structured_apply_dense(input, thread_masks)
