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

import triton
import triton.language as tl

from flag_gems.ops.argsort import _argsort_row_offset


def normalize_sort_dim(inp, dim):
    """Normalize a sort dimension using ATen-compatible scalar rules."""
    rank = max(inp.ndim, 1)
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    return dim % rank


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
