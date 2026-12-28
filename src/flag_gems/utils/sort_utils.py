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

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from flag_gems.ops.argsort import _argsort_row_offset

MAX_SORT_ROW_LENGTH = 1 << 31
MAX_SORT_ROWS = 1 << 31
MAX_SORT_NUMEL = 1 << 31


@dataclass(frozen=True)
class SortTuning:
    dense_grid_factor: int = 8
    sparse_block: int = 512
    dense_block_32: int = 1024
    sparse_warps: int = 4
    dense_warps: int = 1
    sparse_merge_block: int = 256
    merge_block_32: int = 1024
    merge_block_64: int = 512
    dense_wide_merge_tile: int = 1024
    fp32_merge_min_n: int = 128
    radix16_block: int = 512
    radix16_large_n: int = 131072
    radix16_large_block: int = 512
    radix16_warps: int = 4
    radix16_scatter_warps: int = 8
    radix16_passes: int = 2
    radix32_block: int = 512
    radix32_prefix_bins: int = 16
    radix32_warps: int = 4
    radix32_scatter_warps: int = 8
    radix32_passes: int = 4
    radix32_min_n: int = 128 * 1024
    radix32_max_n: int = 1 << 31
    radix32_max_rows: int = 16
    long_wide_block: int = 2048
    long_wide_warps: int = 8
    long_wide_merge_block: int = 2048
    init_maxnreg: int = 64
    final_maxnreg: int = 72
    merge_maxnreg: int = 80
    row_warps_1024: int = 1
    row_warps_512: int = 1
    row_warps_256: int = 1
    row_warps_64: int = 1
    row_warps_small_narrow: int = 1
    singleton_warps: int = 4
    row_warp_threshold: int = 256
    row_warps_many_narrow: int = 2
    row_warps_few_narrow: int = 2
    row_warps_many_wide: int = 8
    row_warps_few_wide: int = 8


def normalize_sort_dim(inp, dim):
    """Normalize a sort dimension using ATen-compatible scalar rules."""
    rank = max(inp.ndim, 1)
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    return dim % rank


def validate_sort_extent(n, rows):
    """Reject row counts that exceed the kernels' 32-bit index contract."""
    if n >= MAX_SORT_ROW_LENGTH:
        raise NotImplementedError("sort supports fewer than 2**31 elements per row")
    if rows >= MAX_SORT_ROWS:
        raise NotImplementedError("sort supports fewer than 2**31 rows")
    if n * rows >= MAX_SORT_NUMEL:
        raise NotImplementedError("sort supports fewer than 2**31 elements")


def packed_merge_buffers(rows, n, key_dtype, indices, block):
    """Allocate ping-pong keys, reusing int64 indices when keys are int64."""
    if key_dtype == torch.int64:
        scratch = torch.empty((rows, n), dtype=key_dtype, device=indices.device)
        merges = 0
        run = block
        while run < n:
            merges += 1
            run *= 2
        if merges % 2:
            return scratch, indices
        return indices, scratch
    keys = torch.empty((rows, n), dtype=key_dtype, device=indices.device)
    return keys, torch.empty_like(keys)


@triton.jit
def sort_singleton_kernel(
    inp,
    values_out,
    indices_out,
    NUMEL: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < NUMEL
    source = _argsort_row_offset(offsets, SHAPE, STRIDES)
    values = tl.load(inp + source, mask, other=0)
    tl.store(values_out + offsets, values, mask)
    tl.store(indices_out + offsets, tl.zeros((BLOCK,), tl.int64), mask)
