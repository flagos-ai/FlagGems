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

from flag_gems.ops.roll import _as_tuple, _canonicalize_dim, validate_inputs
from flag_gems.runtime import torch_device_fn

from ..utils import CORE_NUM

logger = logging.getLogger(__name__)


@triton.jit
def _roll_flat_kernel(src, dst, n, shift, BLOCK: tl.constexpr, WIDE: tl.constexpr):
    if WIDE:
        n = n.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        if WIDE:
            tile = tile.to(tl.int64)
        start = tile * BLOCK
        source = start - shift
        source = tl.where(source < 0, source + n, source)
        count = tl.minimum(BLOCK, n - start)
        first_count = tl.minimum(count, n - source)
        first_mask = lanes < first_count
        first = tl.load(src + source + lanes, first_mask, other=0)
        tl.store(dst + start + lanes, first, first_mask)
        if first_count < count:
            # Only a tile whose valid span crosses the wrap needs a second copy.
            second_mask = lanes < count - first_count
            second = tl.load(src + lanes, second_mask, other=0)
            tl.store(dst + start + first_count + lanes, second, second_mask)


@triton.jit
def _roll_flat_chunk_kernel(src, dst, n, shift, BLOCK: tl.constexpr):
    tiles = n // BLOCK
    pid = tl.program_id(0)
    chunk = tl.cdiv(tiles, tl.num_programs(0))
    lane = tl.arange(0, BLOCK)
    for tile in range(pid * chunk, tl.minimum(tiles, (pid + 1) * chunk)):
        start = tile * BLOCK
        if tile == 0:
            prefix_mask = lane < shift
            prefix = tl.load(src + n - shift + lane, prefix_mask, other=0)
            tl.store(dst + lane, prefix, prefix_mask)
            suffix_mask = lane < BLOCK - shift
            suffix = tl.load(src + lane, suffix_mask, other=0)
            tl.store(dst + shift + lane, suffix, suffix_mask)
        else:
            value = tl.load(src + start - shift + lane)
            tl.store(dst + start + lane, value)


@triton.jit
def _roll_contiguous_kernel(
    src,
    dst,
    n,
    AXES: tl.constexpr,
    BLOCK: tl.constexpr,
    MOVES_IN_BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        n = n.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        if WIDE:
            tile = tile.to(tl.int64)
        start = tile * BLOCK
        index = start + lanes
        # A tile that divides every rolled stride has a single displacement.
        coordinate_base = index if MOVES_IN_BLOCK else start
        source = coordinate_base
        for axis in tl.static_range(len(AXES)):
            size, stride, shift = AXES[axis]
            coord = coordinate_base // stride % size
            source += tl.where(coord < shift, size - shift, -shift) * stride
        offsets = source if MOVES_IN_BLOCK else source + lanes
        values = tl.load(src + offsets, index < n, other=0)
        tl.store(dst + index, values, index < n)


@triton.jit
def _roll_last_axis_kernel(
    src,
    dst,
    n,
    AXES: tl.constexpr,
    ROW_SIZE: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        n = n.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    for tile in tl.range(
        tl.program_id(0), n // BLOCK, tl.num_programs(0), num_stages=1
    ):
        if WIDE:
            tile = tile.to(tl.int64)
        start = tile * BLOCK
        col_start = start % ROW_SIZE
        row_start = start - col_start
        source_row = row_start
        for axis in tl.static_range(len(AXES)):
            size, stride, shift = AXES[axis]
            coord = row_start // stride % size
            source_row += tl.where(coord < shift, size - shift, -shift) * stride
        source_col = col_start - SHIFT
        source_col = tl.where(source_col < 0, source_col + ROW_SIZE, source_col)
        source = source_row + source_col + lanes
        if source_col + BLOCK <= ROW_SIZE:
            values = tl.load(src + source)
        else:
            # Only the tile containing the wrap needs two contiguous transfers.
            wraps = source_col + lanes >= ROW_SIZE
            head = tl.load(src + source, ~wraps, other=0)
            tail = tl.load(src + source - ROW_SIZE, wraps, other=0)
            values = tl.where(wraps, tail, head)
        tl.store(dst + start + lanes, values)


@triton.jit
def _roll_suffix_kernel(
    src,
    dst,
    n,
    AXES: tl.constexpr,
    PLANE: tl.constexpr,
    WRAP: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        n = n.to(tl.int64)
    first_tiles: tl.constexpr = triton.cdiv(WRAP, BLOCK)
    last_tiles: tl.constexpr = triton.cdiv(PLANE - WRAP, BLOCK)
    tiles_per_plane: tl.constexpr = first_tiles + last_tiles
    tile_count = (n // PLANE) * tiles_per_plane
    pid = tl.program_id(0)
    chunk = tl.cdiv(tile_count, tl.num_programs(0))
    lanes = tl.arange(0, BLOCK)
    for tile in range(pid * chunk, tl.minimum(tile_count, (pid + 1) * chunk)):
        if WIDE:
            tile = tile.to(tl.int64)
        base = (tile // tiles_per_plane) * PLANE
        source_base = base
        for axis in tl.static_range(len(AXES)):
            size, stride, shift = AXES[axis]
            coord = base // stride % size
            source_base += tl.where(coord < shift, size - shift, -shift) * stride
        local_tile = tile % tiles_per_plane
        first = local_tile < first_tiles
        start = tl.where(
            first, local_tile * BLOCK, WRAP + (local_tile - first_tiles) * BLOCK
        )
        source = tl.where(first, start + PLANE - WRAP, start - WRAP)
        if WRAP % BLOCK == 0 and (PLANE - WRAP) % BLOCK == 0:
            values = tl.load(src + source_base + source + lanes)
            tl.store(dst + base + start + lanes, values)
        else:
            valid = lanes < tl.where(first, WRAP, PLANE) - start
            values = tl.load(src + source_base + source + lanes, valid, other=0)
            tl.store(dst + base + start + lanes, values, valid)


@triton.jit
def _roll_strided_kernel(
    src,
    dst,
    n,
    SHIFT: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    AXIS_SHIFTS: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        n = n.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(n * WORDS, BLOCK), tl.num_programs(0)):
        if WIDE:
            tile = tile.to(tl.int64)
        index = tile * BLOCK + lanes
        logical = index // WORDS
        remaining = logical - SHIFT
        remaining = tl.where(remaining < 0, remaining + n, remaining)
        offsets = tl.full((BLOCK,), 0, tl.int64 if WIDE else tl.int32)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            size = SHAPE[dim]
            shift = AXIS_SHIFTS[dim]
            coordinate = remaining % size
            if shift:
                coordinate += tl.where(coordinate < shift, size - shift, -shift)
            offsets += coordinate * STRIDES[dim]
            remaining = remaining // size
        offsets = offsets * WORDS + index % WORDS
        mask = logical < n
        tl.store(dst + index, tl.load(src + offsets, mask, other=0), mask)


@triton.jit
def _roll_strided_rows_kernel(
    src,
    dst,
    rows,
    ROW_SHIFT: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    AXIS_SHIFTS: tl.constexpr,
    WORDS: tl.constexpr,
    ROW_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if WIDE:
        rows = rows.to(tl.int64)
    tiles_per_row: tl.constexpr = triton.cdiv(ROW_SIZE, BLOCK)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), rows * tiles_per_row, tl.num_programs(0)):
        row = tile // tiles_per_row
        col = (tile % tiles_per_row) * BLOCK + lanes
        remaining = row - ROW_SHIFT
        remaining = tl.where(remaining < 0, remaining + rows, remaining)
        source = row * 0
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            size = SHAPE[dim]
            shift = AXIS_SHIFTS[dim]
            coordinate = remaining % size
            if shift:
                coordinate += tl.where(coordinate < shift, size - shift, -shift)
            source += coordinate * STRIDES[dim]
            remaining = remaining // size
        mask = col < ROW_SIZE
        values = tl.load(src + source * WORDS + col, mask, other=0)
        tl.store(dst + row * ROW_SIZE + col, values, mask)


def _launch_strided(src, dst, n, flat_shift, shape, strides, shifts, words, word_bytes):
    highest = sum((size - 1) * stride for size, stride in zip(shape, strides))
    span = 1
    prefix = len(shape)
    for size, stride, shift in reversed(tuple(zip(shape, strides, shifts))):
        if shift or (size > 1 and stride != span):
            break
        span *= size
        prefix -= 1
    row_size = span * words
    # Use contiguous transfers when the unchanged suffix is a complete aligned row.
    if (
        row_size * word_bytes >= 32
        and row_size * word_bytes % 32 == 0
        and flat_shift % span == 0
    ):
        block = min(4096, triton.next_power_of_2(row_size))
        rows = n // span
        tiles = rows * triton.cdiv(row_size, block)
        _roll_strided_rows_kernel[(min(CORE_NUM, tiles),)](
            src,
            dst,
            rows,
            flat_shift // span,
            shape[:prefix],
            strides[:prefix],
            shifts[:prefix],
            words,
            row_size,
            block,
            max(n, highest + 1) * words + block >= 2**31,
        )
    else:
        block = 256
        _roll_strided_kernel[(min(CORE_NUM, triton.cdiv(n * words, block)),)](
            src,
            dst,
            n,
            flat_shift,
            shape,
            strides,
            shifts,
            words,
            block,
            max(n, highest + 1) * words + block >= 2**31,
        )


def _storage_pointers(inp, out):
    # Reinterpret types for which only a bitwise copy is needed and storage
    # wider than Triton's scalar type support as two words per element.
    if inp.dtype.is_complex:
        words = max(1, inp.element_size() // 8)
        word_type = tl.int32 if inp.element_size() == 4 else tl.int64
        return (
            triton.reinterpret(inp, word_type),
            triton.reinterpret(out, word_type),
            words,
        )
    if inp.dtype == torch.float64:
        return triton.reinterpret(inp, tl.int64), triton.reinterpret(out, tl.int64), 1
    return inp, out, 1


def roll(inp: torch.Tensor, shifts, dims=None) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ROLL")
    validate_inputs(inp, shifts, dims)
    shifts = _as_tuple(shifts)
    dims = () if dims is None else _as_tuple(dims)
    shape = tuple(inp.shape)
    strides = inp.stride()
    n = inp.numel()
    effective = [0] * len(shape)
    for shift, dim in zip(shifts, dims):
        dim = _canonicalize_dim(dim, len(shape), allow_empty_wrap=n == 0)
        if shape[dim]:
            effective[dim] = (effective[dim] + shift) % shape[dim]
    if n == 0:
        return torch.empty_like(inp)

    flat_shift = 0 if dims else shifts[0] % n
    memory_format = torch.contiguous_format
    if dims and any(effective) and not inp.is_contiguous():
        # An explicit roll of a channels-last tensor preserves that format.
        if len(shape) == 4 and inp.is_contiguous(memory_format=torch.channels_last):
            memory_format = torch.channels_last
        elif len(shape) == 5 and inp.is_contiguous(
            memory_format=torch.channels_last_3d
        ):
            memory_format = torch.channels_last_3d
        if memory_format != torch.contiguous_format:
            order = (0, *range(2, len(shape)), 1)
            shape = tuple(shape[dim] for dim in order)
            strides = tuple(strides[dim] for dim in order)
            effective = [effective[dim] for dim in order]
    if memory_format == torch.contiguous_format:
        out = torch.empty_like(inp, memory_format=torch.contiguous_format)
    else:
        # Ascend empty_like can fall back to the base format. The kernel
        # below writes in physical channels-last order, so request the
        # strides explicitly.
        out = torch.empty_strided(
            inp.shape, inp.stride(), dtype=inp.dtype, device=inp.device
        )
    src, dst, words = _storage_pointers(inp, out)
    with torch_device_fn.device(inp.device):
        if inp.is_contiguous(memory_format=memory_format):
            axes = tuple(
                (size, stride * words, shift)
                for size, stride, shift in zip(shape, strides, effective)
                if shift
            )
            if len(axes) == 1 and n * words == axes[0][0] * axes[0][1]:
                _, stride, shift = axes[0]
                flat_shift = shift * stride // words
                axes = ()
            count = n * words
            if axes:
                size, stride, shift = axes[-1]
                row_size = size * words
                word_bytes = inp.element_size() // words
                copy_block = 16 * 1024 // word_bytes
                row_block = min(row_size & -row_size, 4096, copy_block)
                plane = size * stride
                wrap = shift * stride
                if stride == words and row_block >= 64:
                    _roll_last_axis_kernel[(min(CORE_NUM, count // row_block),)](
                        src,
                        dst,
                        count,
                        axes[:-1],
                        row_size,
                        shift * words,
                        row_block,
                        count + row_block >= 2**31,
                    )
                elif (
                    len(axes) > 1
                    and stride * word_bytes % 32 == 0
                    and plane >= 4 * copy_block
                    and count >= CORE_NUM * copy_block
                ):
                    # Each plane has two contiguous source spans with aligned
                    # output boundaries. Larger tiles can cross suffix rows.
                    tiles = (count // plane) * (
                        triton.cdiv(wrap, copy_block)
                        + triton.cdiv(plane - wrap, copy_block)
                    )
                    _roll_suffix_kernel[(min(CORE_NUM, tiles),)](
                        src,
                        dst,
                        count,
                        axes[:-1],
                        plane,
                        wrap,
                        copy_block,
                        count + copy_block >= 2**31,
                        num_stages=2,
                    )
                else:
                    contiguous_tile = min(stride & -stride, 4096)
                    block = contiguous_tile if contiguous_tile >= 128 else 256
                    _roll_contiguous_kernel[
                        (min(CORE_NUM, triton.cdiv(count, block)),)
                    ](
                        src,
                        dst,
                        count,
                        axes,
                        block,
                        block > contiguous_tile,
                        count + block >= 2**31,
                    )
            else:
                word_bytes = inp.element_size() // words
                shift = flat_shift * words
                chunk_block = 16 * 1024
                if (
                    word_bytes == 2
                    and 2**26 <= count < 2**31
                    and count % chunk_block == 0
                    and 0 < shift < chunk_block
                ):
                    # Each core walks a contiguous address range. Only the
                    # first tile needs masked wrap transfers.
                    _roll_flat_chunk_kernel[(min(CORE_NUM, count // chunk_block),)](
                        src, dst, count, shift, chunk_block, num_stages=1
                    )
                else:
                    # Cap a tile by bytes across storage widths to leave room in UB.
                    block = (
                        min(8192, 16 * 1024 // word_bytes) if count >= 2**20 else 256
                    )
                    _roll_flat_kernel[(min(CORE_NUM, triton.cdiv(count, block)),)](
                        src, dst, count, shift, block, count + block >= 2**31
                    )
        else:
            _launch_strided(
                src,
                dst,
                n,
                flat_shift,
                shape,
                strides,
                tuple(effective),
                words,
                inp.element_size() // words,
            )
    if inp.is_conj():
        out = out.conj()
    if inp.is_neg():
        out = out._neg_view()
    return out
