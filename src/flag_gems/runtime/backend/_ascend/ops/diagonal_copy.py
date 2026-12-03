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
from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

_COPY_CONFIG = get_codegen_config()


@triton.jit
def _copy_diagonal_value(value):
    return value


_STRIDED_COPIES = {
    tile: pointwise_dynamic(
        is_tensor=[True],
        promotion_methods=[(0, "DEFAULT")],
        config=replace(_COPY_CONFIG, max_tile_size=tile),
    )(_copy_diagonal_value)
    for tile in (32, 128, 512)
}


@triton.jit(do_not_specialize=["size", "shape", "strides", "start"])
def _diagonal_copy_kernel(
    src,
    dst,
    size,
    shape,
    strides,
    start,
    WIDE_INDEX: tl.constexpr,
    NEGATIVE: tl.constexpr,
    CONJUGATE: tl.constexpr,
    SIGN_BIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for block in range(tl.program_id(0), tl.cdiv(size, BLOCK), tl.num_programs(0)):
        if WIDE_INDEX:
            block = block.to(tl.int64)
        linear = block * BLOCK + tl.arange(0, BLOCK)
        valid = linear < size
        remaining = tl.where(valid, linear, 0)
        source = remaining * 0 + start
        for axis in tl.static_range(len(shape) - 1, 0, -1):
            source += (remaining % shape[axis]) * strides[axis]
            remaining = remaining // shape[axis]
        source += remaining * strides[0]

        values = tl.load(src + source, valid, other=0)
        if SIGN_BIT:
            if CONJUGATE:
                # Complex storage has the real component in even lanes.
                flip = (linear % 2 == 0) if NEGATIVE else (linear % 2 != 0)
                values = tl.where(flip, values ^ SIGN_BIT, values)
            elif NEGATIVE:
                values ^= SIGN_BIT
        elif NEGATIVE:
            values = -values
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
    negative = self.is_neg()
    complex_input = self.is_complex()
    element_size = self.element_size()
    if (
        rank == 3
        and min(dim1, dim2) == 1
        and not offset
        and self.is_contiguous()
        and element_size in (2, 4)
        and length * element_size % 32 == 0
        and not (wide_index or negative or complex_input)
    ):
        # Small outputs need enough independent tiles to occupy the device.
        # For large outputs, 128 elements also reduces strided-transfer time.
        if size <= 256:
            tile = 32
        elif size <= 2048 or size >= 65536:
            tile = 128
        else:
            tile = 512
        source = StridedBuffer(self, shape=shape, strides=copy_strides)
        _STRIDED_COPIES[tile].instantiate(2)(source, out0=output)
        return output

    # Interleaved and byte-strided views need explicit address calculation on
    # Ascend to avoid codegen assumptions about the input layout.
    src, dst = self, output
    sign_bit = 0
    conjugate = False
    if complex_input or self.dtype == torch.float64:
        # Triton on Ascend can copy these bit patterns through integer
        # pointers, independently of its FP64 and complex arithmetic support.
        if complex_input:
            element_size //= 2
            shape += (2,)
            copy_strides = tuple(stride * 2 for stride in copy_strides) + (1,)
            start *= 2
            size *= 2
            last_source = last_source * 2 + 1
            wide_index = max(size + block, last_source) >= 2**31
            conjugate = self.is_conj()
        storage_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[element_size]
        src = StridedBuffer(self, dtype=storage_dtype)
        dst = StridedBuffer(output, dtype=storage_dtype)
        sign_bit = -(1 << (element_size * 8 - 1))

    grid = (min(triton.cdiv(size, block), _COPY_CONFIG.max_grid_size[0]),)
    with torch_device_fn.device(self.device):
        _diagonal_copy_kernel[grid](
            src,
            dst,
            size,
            shape,
            copy_strides,
            start,
            wide_index,
            negative,
            conjugate,
            sign_bit,
            block,
        )
    return output
