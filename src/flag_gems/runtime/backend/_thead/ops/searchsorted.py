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

import triton
import triton.language as tl

from flag_gems.ops.searchsorted import (
    _SUPPORTED_INPUT_DTYPES,
    _check_tensor_values_shape,
    _normalize_right,
    _prepare_out,
)
from flag_gems.ops.searchsorted import searchsorted as _generic_searchsorted
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _searchsorted_row_kernel(
    boundaries,
    values,
    out,
    queries_per_row,
    tiles_per_row,
    LOG_LENGTH: tl.constexpr,
    RIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // tiles_per_row
    query = pid % tiles_per_row * BLOCK + tl.arange(0, BLOCK)
    offset = row * queries_per_row + query
    valid = query < queries_per_row
    x = tl.load(values + offset, valid, other=0)
    length: tl.constexpr = 1 << LOG_LENGTH
    row_ptr = boundaries + row * length
    table = tl.load(row_ptr + tl.arange(0, length))

    # For a power-of-two row, successive midpoint distances halve exactly.
    # Position zero is ambiguous until the first boundary is compared.
    pos = tl.full((BLOCK,), 0, tl.int32)
    for level in tl.static_range(LOG_LENGTH):
        step = length >> (level + 1)
        pivot = tl.gather(table, pos + step, axis=0)
        if RIGHT:
            advance = ~(x < pivot)
        else:
            advance = ~(x <= pivot)
        pos += tl.where(advance, step, 0)
    first = tl.load(row_ptr)
    if RIGHT:
        past_first = ~(x < first)
    else:
        past_first = ~(x <= first)
    tl.store(out + offset, pos + ((pos != 0) | past_first).to(tl.int32), valid)


def searchsorted(
    sorted_sequence, self, *, out_int32=False, right=False, side=None, sorter=None
):
    logger.debug("GEMS_THEAD SEARCHSORTED")
    length = sorted_sequence.shape[-1] if sorted_sequence.ndim else 0
    queries_per_row = (
        self.numel() if sorted_sequence.ndim == 1 or self.ndim == 0 else self.shape[-1]
    )
    if (
        sorter is not None
        or queries_per_row < 32
        or not 32 <= length <= 1024
        or (length & (length - 1)) != 0
        or sorted_sequence.dtype != self.dtype
        or self.element_size() > 4
        or self.dtype not in _SUPPORTED_INPUT_DTYPES
        or sorted_sequence.device != self.device
        or not sorted_sequence.is_contiguous()
        or not self.is_contiguous()
        or self.numel() == 0
        or max(sorted_sequence.numel(), self.numel()) >= 2**31
    ):
        return _generic_searchsorted(
            sorted_sequence,
            self,
            out_int32=out_int32,
            right=right,
            side=side,
            sorter=sorter,
        )

    right = _normalize_right(right, side)
    _check_tensor_values_shape(sorted_sequence, self)
    rows = sorted_sequence.numel() // length
    if length <= 256:
        block = 32
    elif rows == 1:
        block = 64
    else:
        block = 128
    tiles = triton.cdiv(queries_per_row, block)
    out = _prepare_out(self, out_int32, None)
    with torch_device_fn.device(self.device):
        _searchsorted_row_kernel[(rows * tiles,)](
            sorted_sequence,
            self,
            out,
            queries_per_row,
            tiles,
            length.bit_length() - 1,
            right,
            block,
            num_warps=block // 32,
        )
    return out
