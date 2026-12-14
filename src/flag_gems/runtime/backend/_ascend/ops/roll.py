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
from functools import lru_cache
from math import gcd

import torch
import triton
import triton.language as tl

from flag_gems.ops.roll import _as_tuple, _canonicalize_dim, validate_inputs
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Ascend tiles have a 32-byte transfer granularity. Limit each data tile to
# 16 KiB to leave UB space for the two source spans of a wrapping tile.
_DMA_BYTES = 32
_TILE_BYTES = 16 * 1024
# FlagTree specializes the leaves of runtime tuples even when the parameter
# is marked do_not_specialize. Encode leaves as odd i64s unequal to one.
_METADATA_BIAS = tl.constexpr((1 << 33) + 3)


@triton.jit(
    do_not_specialize=[
        "plane",
        "wrap",
        "tiles_per_plane",
        "tiles",
        "tiles_per_group",
        "groups_per_core",
        "extra_groups",
    ],
    do_not_specialize_on_alignment=["src"],
)
def _roll_dense(
    src,
    dst,
    plane: tl.int64,
    wrap: tl.int64,
    tiles_per_plane,
    tiles,
    tiles_per_group,
    groups_per_core,
    extra_groups,
    # Shifted outer axes only. Strides count storage words.
    # Each (size, stride, shift) leaf is bias + 2*v, an odd i64 other
    # than 1 to prevent FlagTree tuple specialization on values/alignment.
    outer_axes,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if WIDE else tl.int32
    # Use one scalar ABI across the sign boundary, then narrow local indexing.
    plane = plane.to(index_ty)
    wrap = wrap.to(index_ty)
    pid = tl.program_id(0).to(index_ty)
    start = (pid * groups_per_core + tl.minimum(pid, extra_groups)) * tiles_per_group
    owned = (groups_per_core + (pid < extra_groups)) * tiles_per_group
    end = start + tl.minimum(owned, tiles - start)
    lanes = tl.arange(0, BLOCK)
    for tile in tl.range(start, end, num_stages=1):
        base = (tile // tiles_per_plane) * plane
        col = (tile % tiles_per_plane) * BLOCK
        src_base = base
        for axis in tl.static_range(len(outer_axes)):
            encoded_size, encoded_stride, encoded_shift = outer_axes[axis]
            size = ((encoded_size - _METADATA_BIAS) >> 1).to(index_ty)
            stride = ((encoded_stride - _METADATA_BIAS) >> 1).to(index_ty)
            shift = ((encoded_shift - _METADATA_BIAS) >> 1).to(index_ty)
            coordinate = base // stride % size
            src_base += tl.where(coordinate < shift, size - shift, -shift) * stride

        source = col - wrap
        source = tl.where(source < 0, source + plane, source)
        count = tl.minimum(BLOCK, plane - col)
        first_count = tl.minimum(count, plane - source)
        values = tl.load(src + src_base + source + lanes, lanes < first_count, other=0)
        if first_count < count:
            tail = tl.load(
                src + src_base + lanes - first_count,
                (lanes >= first_count) & (lanes < count),
                other=0,
            )
            values = tl.where(lanes < first_count, values, tail)
        tl.store(dst + base + col + lanes, values, lanes < count)


@triton.jit(
    do_not_specialize=[
        "rows",
        "row_size",
        "row_shift",
        "tiles_per_row",
        "tiles",
        "group",
    ],
    do_not_specialize_on_alignment=["src"],
)
def _roll_rows(
    src,
    dst,
    rows: tl.int64,
    row_size: tl.int64,
    row_shift: tl.int64,
    tiles_per_row,
    tiles,
    group,
    # Prefix axes only. Strides count elements before packing.
    # Each (size, stride, shift) leaf is bias + 2*v, an odd i64 other
    # than 1 to prevent FlagTree tuple specialization on values/alignment.
    axes,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if WIDE else tl.int32
    rows = rows.to(index_ty)
    row_size = row_size.to(index_ty)
    row_shift = row_shift.to(index_ty)
    lanes = tl.arange(0, BLOCK)
    start = tl.program_id(0).to(index_ty) * group
    for base in range(start, tiles, tl.num_programs(0) * group):
        for tile in range(base, tl.minimum(base + group, tiles)):
            row = tile // tiles_per_row
            col = (tile % tiles_per_row) * BLOCK + lanes
            remaining = row - row_shift
            remaining = tl.where(remaining < 0, remaining + rows, remaining)
            source = row * 0
            for axis in tl.static_range(len(axes) - 1, -1, -1):
                encoded_size, encoded_stride, encoded_shift = axes[axis]
                size = ((encoded_size - _METADATA_BIAS) >> 1).to(index_ty)
                stride = ((encoded_stride - _METADATA_BIAS) >> 1).to(index_ty)
                shift = ((encoded_shift - _METADATA_BIAS) >> 1).to(index_ty)
                coordinate = remaining % size
                coordinate += tl.where(coordinate < shift, size - shift, -shift)
                source += coordinate * stride
                remaining = remaining // size
            mask = col < row_size
            values = tl.load(src + source * WORDS + col, mask, other=0)
            tl.store(dst + row * row_size + col, values, mask)


@triton.jit(
    do_not_specialize=["n", "flat_shift", "tiles"],
    do_not_specialize_on_alignment=["src"],
)
def _roll_strided(
    src,
    dst,
    n: tl.int64,
    flat_shift: tl.int64,
    tiles,
    # All non-singleton axes. Strides count input elements.
    # Each (size, stride, shift) leaf is bias + 2*v, an odd i64 other
    # than 1 to prevent FlagTree tuple specialization on values/alignment.
    axes,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    index_ty: tl.constexpr = tl.int64 if WIDE else tl.int32
    n = n.to(index_ty)
    flat_shift = flat_shift.to(index_ty)
    lanes = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0).to(index_ty), tiles, tl.num_programs(0)):
        index = tile * BLOCK + lanes
        logical = index // WORDS
        remaining = logical - flat_shift
        remaining = tl.where(remaining < 0, remaining + n, remaining)
        offsets = tl.full((BLOCK,), 0, index_ty)
        for axis in tl.static_range(len(axes) - 1, -1, -1):
            encoded_size, encoded_stride, encoded_shift = axes[axis]
            size = ((encoded_size - _METADATA_BIAS) >> 1).to(index_ty)
            stride = ((encoded_stride - _METADATA_BIAS) >> 1).to(index_ty)
            shift = ((encoded_shift - _METADATA_BIAS) >> 1).to(index_ty)
            coordinate = remaining % size
            coordinate += tl.where(coordinate < shift, size - shift, -shift)
            offsets += coordinate * stride
            remaining = remaining // size
        mask = logical < n
        offsets = offsets * WORDS + index % WORDS
        tl.store(dst + index, tl.load(src + offsets, mask, other=0), mask)


@lru_cache(maxsize=None)
def _vector_cores(device_index):
    return triton.runtime.driver.active.utils.get_device_properties(device_index)[
        "num_vectorcore"
    ]


def _encode_axes(axes):
    return tuple(
        tuple((value << 1) + _METADATA_BIAS.value for value in axis) for axis in axes
    )


def _launch_dense(src, dst, n, flat_shift, axes, words, word_bytes, cores):
    count = n * words
    rolled = tuple(
        (size, stride * words, shift) for size, stride, shift in axes if shift
    )
    if rolled:
        size, stride, shift = rolled[-1]
        plane, wrap = size * stride, shift * stride
        outer_axes = rolled[:-1]
    else:
        plane, wrap, outer_axes = count, flat_shift * words, ()

    plane_bytes = plane * word_bytes
    # Use a quarter tile when a full tile cannot fill a wave. Only
    # cap short planes if a single small tile covers the whole plane.
    bytes_per_core = count * word_bytes // cores
    block = 256
    if plane > block:
        if bytes_per_core >= _TILE_BYTES:
            block = _TILE_BYTES // word_bytes
        elif bytes_per_core >= _TILE_BYTES // 4:
            block = _TILE_BYTES // (4 * word_bytes)
    tiles_per_plane = triton.cdiv(plane, block)
    tiles = (count // plane) * tiles_per_plane
    # For an unaligned plane, give one core all planes until the next aligned
    # boundary so stores from different cores never share a transfer unit.
    alignment = _DMA_BYTES // gcd(plane_bytes, _DMA_BYTES)
    tiles_per_group = (
        alignment * tiles_per_plane if plane != count and alignment > 1 else 1
    )
    groups = triton.cdiv(tiles, tiles_per_group)
    grid = min(cores, groups)
    groups_per_core, extra_groups = divmod(groups, grid)
    _roll_dense[(grid,)](
        src,
        dst,
        plane,
        wrap,
        tiles_per_plane,
        tiles,
        tiles_per_group,
        groups_per_core,
        extra_groups,
        _encode_axes(outer_axes),
        block,
        count + block + cores >= 2**31,
    )


def _launch_strided(src, dst, n, flat_shift, axes, words, word_bytes, cores):
    highest = sum((size - 1) * stride for size, stride, _ in axes)
    span = 1
    prefix = len(axes)
    for size, stride, shift in reversed(axes):
        if shift or stride != span:
            break
        span *= size
        prefix -= 1
    row_size = span * words
    wide = max(n, highest + 1) * words + _TILE_BYTES >= 2**31
    if span > 1 and flat_shift % span == 0:
        block = min(4096, _TILE_BYTES // word_bytes)
        rows = n // span
        tiles_per_row = triton.cdiv(row_size, block)
        tiles = rows * tiles_per_row
        # Keep unaligned row boundaries on the same core. For aligned rows
        # a group is a single tile, retaining parallelism within long rows.
        alignment = _DMA_BYTES // gcd(row_size * word_bytes, _DMA_BYTES)
        group = alignment * tiles_per_row if alignment > 1 else 1
        _roll_rows[(min(cores, triton.cdiv(tiles, group)),)](
            src,
            dst,
            rows,
            row_size,
            flat_shift // span,
            tiles_per_row,
            tiles,
            group,
            _encode_axes(axes[:prefix]),
            words,
            block,
            wide,
        )
    else:
        # Spread short gathers across cores instead of serializing a
        # large vector of irregular input addresses on a few cores.
        # Up to three short waves avoid idle cores in a long
        # gather. Use larger tiles for sustained throughput beyond that.
        block = 64 if n * words <= cores * 64 * 3 else 256
        tiles = triton.cdiv(n * words, block)
        _roll_strided[(min(cores, tiles),)](
            src,
            dst,
            n,
            flat_shift,
            tiles,
            _encode_axes(axes),
            words,
            block,
            wide,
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


def _roll_impl(inp, shifts, dims):
    validate_inputs(inp, shifts, dims)
    shifts = _as_tuple(shifts)
    dims = () if dims is None else _as_tuple(dims)
    shape = tuple(inp.shape)
    strides = inp.stride()
    n = inp.numel()
    effective = [0] * len(shape)
    # ATen rolls axes sequentially. A zero rotation loses channels-last
    # even when other axes move. Two nonzero rotations can cancel and
    # still retain the layout, so test each shift before combining them.
    preserve_layout = bool(dims)
    for shift, dim in zip(shifts, dims):
        dim = _canonicalize_dim(dim, len(shape), allow_empty_wrap=n == 0)
        if shape[dim]:
            preserve_layout &= shift % shape[dim] != 0
            effective[dim] = (effective[dim] + shift) % shape[dim]
    if n == 0:
        return torch.empty_like(inp)

    flat_shift = 0 if dims else shifts[0] % n
    memory_format = torch.contiguous_format
    if preserve_layout and not inp.is_contiguous():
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
    word_bytes = inp.element_size() // words
    axes = tuple(
        (size, stride, shift)
        for size, stride, shift in zip(shape, strides, effective)
        if size > 1
    )
    with torch_device_fn.device(inp.device):
        cores = _vector_cores(inp.device.index)
        if inp.is_contiguous(memory_format=memory_format):
            _launch_dense(src, dst, n, flat_shift, axes, words, word_bytes, cores)
        else:
            _launch_strided(src, dst, n, flat_shift, axes, words, word_bytes, cores)
    if inp.is_conj():
        out = out.conj()
    if inp.is_neg():
        out = out._neg_view()
    return out


def roll_backward(grad: torch.Tensor, shifts, dims=None) -> torch.Tensor:
    """Invert the permutation in one launch, including repeated axes."""
    logger.debug("GEMS_ASCEND ROLL_BACKWARD")
    inverse_shifts = tuple(-shift for shift in reversed(_as_tuple(shifts)))
    inverse_dims = None if dims is None else tuple(reversed(_as_tuple(dims)))
    return _roll_impl(grad, inverse_shifts, inverse_dims)


class RollAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, shifts, dims):
        ctx.shifts = _as_tuple(shifts)
        ctx.dims = None if dims is None else _as_tuple(dims)
        return _roll_impl(inp, ctx.shifts, ctx.dims)

    @staticmethod
    def backward(ctx, grad_output):
        return roll_backward(grad_output, ctx.shifts, ctx.dims), None, None


def roll(inp: torch.Tensor, shifts, dims=None) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ROLL")
    if torch.is_grad_enabled() and inp.requires_grad:
        return RollAutogradFunction.apply(inp, shifts, dims)
    return _roll_impl(inp, shifts, dims)
