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
from flag_gems.runtime.backend._ascend.ops._diagonal_copy_dma import (
    diagonal_copy_dma_kernel,
    prepare_dma,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)
_MAX_DMA_BLOCK = 512


@triton.jit(
    do_not_specialize=["rows", "length", "pitch", "step", "start", "group"],
    do_not_specialize_on_alignment=[
        "src",
        "rows",
        "length",
        "pitch",
        "step",
        "start",
        "group",
    ],
)
def _diagonal_copy_panel(
    src,
    dst,
    rows,
    length,
    pitch,
    step,
    start,
    group,
    WIDE_INDEX: tl.constexpr,
    PANEL: tl.constexpr,
    PACKED: tl.constexpr,
    STRIP: tl.constexpr,
):
    # Reuse the same in-panel permutation on every grid-stride iteration.
    lane = tl.arange(0, PACKED)
    row = lane // length
    col = lane - row * length
    if STRIP:
        offset = col * group + row
    else:
        offset = start + row * pitch + col * step
    positions = tl.where(lane < group * length, offset, 0)
    first = tl.program_id(0) * group
    if WIDE_INDEX:
        first = first.to(tl.int64)
        rows = rows.to(tl.int64)
    for base in range(first, rows, tl.num_programs(0) * group):
        count = tl.minimum(rows - base, group)
        if STRIP:
            # Default axes leave the innermost dimension contiguous.
            x = tl.arange(0, PANEL // STRIP)
            y = tl.arange(0, STRIP)
            if WIDE_INDEX:
                y = y.to(tl.int64)
            strip = tl.load(
                src + start + base + x[None, :] + y[:, None] * step,
                (x[None, :] < count) & (y[:, None] < length),
                other=0,
            )
            data = tl.reshape(strip, (PANEL,))
        else:
            x = tl.arange(0, PANEL)
            data = tl.load(src + base * pitch + x, x < count * pitch, other=0)
        values = tl.gather(data, positions, 0)
        tl.store(dst + base * length + lane, values, lane < count * length)


@triton.jit(
    do_not_specialize=["size", "shape", "strides", "start"],
    do_not_specialize_on_alignment=["src", "dst", "size", "shape", "strides", "start"],
)
def _diagonal_copy_kernel(
    src,
    dst,
    size,
    shape,
    strides,
    start,
    WIDE_INDEX: tl.constexpr,
    NEGATIVE: tl.constexpr,
    STORAGE_WORDS: tl.constexpr,
    SIGN_WORDS: tl.constexpr,
    SIGN_SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if WIDE_INDEX:
        size = size.to(tl.int64)
    for block in range(tl.program_id(0), tl.cdiv(size, BLOCK), tl.num_programs(0)):
        if WIDE_INDEX:
            block = block.to(tl.int64)
        linear = block * BLOCK + tl.arange(0, BLOCK)
        valid = linear < size
        remaining = tl.where(valid, linear, 0)
        source = remaining * 0 + start
        for axis in tl.static_range(len(shape) - 1, 0, -1):
            extent = shape[axis] >> 1
            stride = (strides[axis] >> 1) - 1
            source += (remaining % extent) * stride
            remaining = remaining // extent
        source += remaining * ((strides[0] >> 1) - 1)

        values = tl.load(src + source, valid, other=0)
        if SIGN_WORDS:
            # The high word of each floating component holds its sign bit.
            flip = (SIGN_WORDS >> (linear % STORAGE_WORDS).to(tl.int32)) & 1
            values ^= (flip << SIGN_SHIFT).to(values.dtype)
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
    wide_index = max(size + 8192, last_source) >= 2**31
    negative = self.is_neg()
    complex_input = self.is_complex()
    element_size = self.element_size()
    with torch_device_fn.device(self.device):
        core_count = triton.runtime.driver.active.utils.get_device_properties(
            self.device.index
        )["num_vectorcore"]

    if rank in (2, 3) and element_size in (2, 4) and not (negative or complex_input):
        rows = size // length
        row_stride = copy_strides[0] if rank == 3 else 0
        diagonal_stride = copy_strides[-1]
        # The Ascend gather accepts floating storage words. Integer copies
        # use the same bit pattern without a numeric conversion.
        src, dst = self, output
        if not self.dtype.is_floating_point:
            word = torch.float16 if element_size == 2 else torch.float32
            src = StridedBuffer(self, dtype=word)
            dst = StridedBuffer(output, dtype=word)
        # Dense panels avoid issuing one DMA per short diagonal. Limit
        # the traffic to two 32-byte transactions per selected element.
        strip = 0
        group = 0
        if row_stride == 1 and diagonal_stride >= rows and length <= 256:
            # Keep at least one 32-byte burst in the contiguous direction.
            panel = packed = 4096
            strip = max(64, triton.next_power_of_2(length))
            group = panel // strip
        elif (
            rank == 3
            and other_dims == [0]
            and self.is_contiguous()
            and row_stride * element_size <= 64 * length
            and row_stride == self.shape[1] * self.shape[2]
        ):
            # Below a wave of rows, keep just a small matrix panel and
            # its packed output live. Larger waves amortize a 32 KiB read.
            if rows < core_count:
                panel, packed = 4096, 256
            else:
                panel, packed = 32768 // element_size, 2048
            group = min(panel // row_stride, packed // length)
        # A partial wave is sufficient. Requiring a full wave of panels
        # would force thousands of short rows through individual DMAs.
        if group and (rows >= core_count or (not strip and size * element_size >= 256)):
            with torch_device_fn.device(self.device):
                _diagonal_copy_panel[(min(core_count, triton.cdiv(rows, group)),)](
                    src,
                    dst,
                    rows,
                    length,
                    row_stride,
                    diagonal_stride,
                    start,
                    group,
                    wide_index,
                    panel,
                    packed,
                    strip,
                )
            return output

        if (
            self.device.type == "npu"
            and torch_device_fn.get_device_name(self.device).startswith("Ascend910B")
            and 0 < diagonal_stride <= (2**32 // element_size)
        ):
            fingerprint = prepare_dma()
            if fingerprint is not None:
                # Each burst occupies one 32-byte UB slot. Amortize the
                # gather and store over multiple rows, targeting at least
                # one vector of useful data per program on short diagonals.
                # Once a pair of waves is available, assigning multiple
                # long rows per program can leave an extra partial wave.
                saturated = rows >= 2 * core_count
                block_cols = (
                    256
                    if length <= 128 or (saturated and length <= 256)
                    else _MAX_DMA_BLOCK
                )
                if rows < core_count and length > block_cols:
                    block_cols = min(
                        block_cols,
                        max(
                            128,
                            triton.next_power_of_2(
                                triton.cdiv(length, core_count // rows)
                            ),
                        ),
                    )
                group = min(
                    max(1, block_cols // length),
                    max(
                        triton.cdiv(128, length),
                        min(4, triton.cdiv(rows, max(1, core_count // 2))),
                    ),
                )
                row_programs = min(triton.cdiv(rows, group), core_count)
                column_programs = min(
                    triton.cdiv(length, block_cols), core_count // row_programs
                )
                with torch_device_fn.device(self.device):
                    diagonal_copy_dma_kernel[(row_programs, column_programs)](
                        src,
                        dst,
                        rows,
                        length,
                        row_stride,
                        diagonal_stride,
                        start,
                        group,
                        wide_index,
                        block_cols,
                        length > block_cols,
                        fingerprint,
                        enable_legacy_insert_load_store_for_mix_cv=True,
                    )
                return output
    # Decode higher ranks, byte storage and lazy signs explicitly.
    src, dst = self, output
    storage_words, sign_words, sign_shift = 1, 0, 0
    if (
        complex_input
        or self.dtype == torch.float64
        or (self.dtype.is_floating_point and (element_size == 1 or negative))
    ):
        # Address storage words directly. This supports copy-only dtypes
        # without relying on device arithmetic or changing NaN payload bits.
        component_size = element_size // 2 if complex_input else element_size
        word_size = min(component_size, 4)
        storage_words = element_size // word_size
        storage_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32}[word_size]
        if storage_words > 1:
            shape += (storage_words,)
            copy_strides = tuple(stride * storage_words for stride in copy_strides) + (
                1,
            )
            start *= storage_words
            size *= storage_words
            last_source = (last_source + 1) * storage_words - 1
            wide_index = max(size + block, last_source) >= 2**31
        if negative:
            sign_words |= 1 << (component_size // word_size - 1)
        if complex_input and negative != self.is_conj():
            sign_words |= 1 << (storage_words - 1)
        sign_shift = word_size * 8 - 1
        negative = False
        src = StridedBuffer(self, dtype=storage_dtype)
        dst = StridedBuffer(output, dtype=storage_dtype)

    # Triton specializes tuple members independently of do_not_specialize.
    # Tag metadata as odd integers > 1 to keep both unit and aligned
    # dimensions dynamic. Extents are positive, but strides can be zero.
    # A singleton axis never contributes an offset, even for huge strides.
    tagged_strides = tuple(
        ((stride + 1) << 1) | 1 if extent > 1 else 3
        for extent, stride in zip(shape, copy_strides)
    )
    tagged_shape = tuple((extent << 1) | 1 for extent in shape)
    grid = (min(triton.cdiv(size, block), core_count),)
    with torch_device_fn.device(self.device):
        _diagonal_copy_kernel[grid](
            src,
            dst,
            size,
            tagged_shape,
            tagged_strides,
            start,
            wide_index,
            negative,
            storage_words,
            sign_words,
            sign_shift,
            block,
        )
    return output
