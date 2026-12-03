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
import operator

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

_MAX_GRID = 65535


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _copy_diagonal_value(value):
    return value


@triton.jit
def _diagonal_copy_kernel(
    src,
    dst,
    N: tl.constexpr,
    SIZES: tl.constexpr,
    STRIDES: tl.constexpr,
    START: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for block in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
        if WIDE_INDEX:
            block = block.to(tl.int64)
        linear = block * BLOCK + tl.arange(0, BLOCK)
        valid = linear < N
        remaining = tl.where(valid, linear, 0)
        source = tl.full((BLOCK,), START, tl.int64 if WIDE_INDEX else tl.int32)
        for axis in tl.static_range(len(SIZES) - 1, 0, -1):
            source += (remaining % SIZES[axis]) * STRIDES[axis]
            remaining = remaining // SIZES[axis]
        source += remaining * STRIDES[0]

        values = tl.load(src + source, valid, other=0)
        tl.store(dst + linear, values, valid)


def _normalize_dim(dim, rank):
    dim = operator.index(dim)
    if not -rank <= dim < rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    return dim % rank


def diagonal_copy(
    self: torch.Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1
) -> torch.Tensor:
    """Copy a diagonal into a new contiguous tensor."""
    logger.debug("GEMS_ASCEND DIAGONAL_COPY")
    rank = self.ndim
    dim1 = _normalize_dim(dim1, rank)
    dim2 = _normalize_dim(dim2, rank)
    if dim1 == dim2:
        raise RuntimeError("diagonal dimensions cannot be identical")

    offset = operator.index(offset)
    row_start = max(-offset, 0)
    col_start = max(offset, 0)
    length = max(0, min(self.shape[dim1] - row_start, self.shape[dim2] - col_start))
    other_dims = [axis for axis in range(rank) if axis not in (dim1, dim2)]
    shape = tuple(self.shape[axis] for axis in other_dims) + (length,)
    output = torch.empty(shape, dtype=self.dtype, device=self.device)
    size = output.numel()
    if not size:
        return output

    strides = self.stride()
    start = row_start * strides[dim1] + col_start * strides[dim2]
    copy_strides = tuple(strides[axis] for axis in other_dims) + (
        strides[dim1] + strides[dim2],
    )
    last_source = start + sum(
        (extent - 1) * stride for extent, stride in zip(shape, copy_strides)
    )
    block = 128
    # The padded last block also participates in offset arithmetic.
    wide_index = max(size + block, last_source) >= 2**31
    if self.element_size() == 1 or wide_index:
        # Byte operands with non-unit strides can be misread by the Ascend
        # pointwise code generator. Explicit offsets also cover large views.
        grid = (min(triton.cdiv(size, block), _MAX_GRID),)
        with torch_device_fn.device(self.device):
            _diagonal_copy_kernel[grid](
                self, output, size, shape, copy_strides, start, wide_index, block
            )
    else:
        source = StridedBuffer(self, shape=shape, strides=copy_strides, offset=start)
        _copy_diagonal_value.instantiate(len(shape))(source, out0=output)
    return output
