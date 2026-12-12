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

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_MAX_BLOCK = 4096
_STRIDED_BLOCK = 256
_DMA_ALIGNMENT = 32
_DMA_MIN_ELEMENTS = 1 << 18
_INDEX_LIMIT = 1 << 31
_PAIR_MIN_ELEMENTS = 1 << 22
_PAIR_MAX_ELEMENTS = 1 << 24
_FP32_SMALL_TILE_MAX_ELEMENTS = 1 << 24
_FP32_WRITEBACK_MIN_ELEMENTS = 1 << 26
_PAIRED_DMA_BLOCKS = {torch.bfloat16: 8192, torch.float32: 4096}
_DMA_BLOCKS = {
    torch.float16: (16384, 1),
    torch.bfloat16: (32768, 2),
    torch.float32: (16384, 2),
}


@lru_cache(maxsize=None)
def _vector_core_count(device):
    return torch_device_fn.get_device_properties(device).vector_core_num


@triton.jit
def _truncate(x):
    if x.dtype == tl.float32:
        word: tl.constexpr = tl.int32
        sign_bit: tl.constexpr = -2147483648
    else:
        word: tl.constexpr = tl.int16
        sign_bit: tl.constexpr = -32768

    # Restore the original sign, including when a negative fraction becomes zero.
    sign = x.to(word, bitcast=True) & sign_bit
    integral = tl.floor(tl.abs(x)).to(x.dtype).to(word, bitcast=True)
    return (integral | sign).to(x.dtype, bitcast=True)


@triton.jit
def _truncate_tail(x, y, first, numel):
    tail_block: tl.constexpr = 1024
    start = first + tl.program_id(0) * tail_block
    step = tl.num_programs(0) * tail_block
    for base in range(start, numel, step):
        positions = base + tl.arange(0, tail_block)
        valid = positions < numel
        value = tl.load(x + positions, valid, other=0)
        tl.store(y + positions, _truncate(value), valid)


@triton.jit(do_not_specialize=["pairs", "numel"])
def _truncate_pairs(
    x, y, pairs, block: tl.constexpr, numel=0, has_tail: tl.constexpr = False
):
    pid = tl.program_id(0)
    per_core = tl.cdiv(pairs, tl.num_programs(0))
    first = pid * per_core
    last = tl.minimum(first + per_core, pairs)
    lane = tl.arange(0, block)
    left_buf = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    right_buf = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    for pair in range(first, last):
        if x.dtype.element_ty == tl.float32:
            left = pair * block + lane
            right = left + pairs * block
        else:
            left = pair * (2 * block) + lane
            right = left + block
        tle.dsa.copy(x + left, left_buf, [block], inter_no_alias=True)
        tle.dsa.copy(x + right, right_buf, [block], inter_no_alias=True)
        left_value = tle.dsa.to_tensor(left_buf, writable=False)
        right_value = tle.dsa.to_tensor(right_buf, writable=False)
        tl.store(y + left, _truncate(left_value))
        tl.store(y + right, _truncate(right_value))
    if has_tail:
        _truncate_tail(x, y, pairs * (2 * block), numel)


@triton.jit(do_not_specialize=["numel"])
def _truncate_bulk(
    x, y, numel, block: tl.constexpr, fragments: tl.constexpr, has_tail: tl.constexpr
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    tiles = numel // block
    tiles_per_core = tl.cdiv(tiles, cores)
    first = pid * tiles_per_core
    last = tl.minimum(first + tiles_per_core, tiles)
    lane = tl.arange(0, block)
    part: tl.constexpr = block // fragments
    part_lane = tl.arange(0, part)
    staging = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )

    # x and y alias within a tile. Iterations own disjoint tiles, so loads of
    # future tiles can overlap the preceding tile's vector work and stores.
    for tile in tle.dsa.pipeline(first, last, 1, num_stages=2):
        start = tile * block
        tle.dsa.copy(x + start + lane, staging, [block], inter_no_alias=True)
        for fragment in tl.static_range(fragments):
            offset = fragment * part
            if fragments == 1:
                view = staging
            else:
                view = tle.dsa.subview(staging, [offset], [part], [1])
            value = tle.dsa.to_tensor(view, writable=False)
            tl.store(y + start + offset + part_lane, _truncate(value))

    if has_tail:
        _truncate_tail(x, y, tiles * block, numel)


@triton.jit(do_not_specialize=["numel", "sizes", "strides"])
def _truncate_strided(
    x,
    numel,
    sizes,
    strides,
    block: tl.constexpr,
    wide: tl.constexpr,
):
    if wide:
        numel = numel.to(tl.int64)
    lane = tl.arange(0, block)
    step = tl.num_programs(0) * block
    for start in range(tl.program_id(0) * block, numel, step):
        remaining = start + lane
        valid = remaining < numel
        offset = tl.full((block,), 0, tl.int64)
        for axis in tl.static_range(len(sizes) - 1, -1, -1):
            offset += (remaining % sizes[axis]).to(tl.int64) * strides[axis]
            remaining = remaining // sizes[axis]
        value = tl.load(x + offset, valid, other=0)
        tl.store(x + offset, _truncate(value), valid)


@triton.jit(do_not_specialize=["numel"])
def _truncate_contiguous(
    x, numel, block: tl.constexpr, even: tl.constexpr, wide: tl.constexpr
):
    if wide:
        numel = numel.to(tl.int64)
    lane = tl.arange(0, block)
    tiles_per_core = tl.cdiv(tl.cdiv(numel, block), tl.num_programs(0))
    begin = tl.program_id(0) * tiles_per_core * block
    end = tl.minimum(numel, begin + tiles_per_core * block)
    for start in tl.range(begin, end, block, num_stages=2):
        index = start + lane
        if even:
            value = tl.load(x + index)
            tl.store(x + index, _truncate(value))
        else:
            valid = index < numel
            value = tl.load(x + index, valid, other=0)
            tl.store(x + index, _truncate(value), valid)


def trunc_(A):
    logger.debug("GEMS_ASCEND TRUNC_")
    if A.dtype in _INT_DTYPES:
        return A
    if A.dtype not in _FLOAT_DTYPES:
        raise RuntimeError(f"trunc_ is not implemented for {A.dtype} on Ascend")

    numel = A.numel()
    if numel == 0:
        return A
    layout = has_internal_overlapping(A)
    if layout == MemOverlap.Yes:
        raise RuntimeError("trunc_ cannot write to an internally overlapping tensor")
    with torch_device_fn.device(A.device):
        cores = _vector_core_count(A.device)
        dma_block, fragments = _DMA_BLOCKS[A.dtype]
        if A.dtype == torch.float32 and numel <= _FP32_SMALL_TILE_MAX_ELEMENTS:
            dma_block //= 2
        elif A.dtype == torch.bfloat16 and numel > _PAIR_MAX_ELEMENTS:
            dma_block //= 2
        if layout == MemOverlap.No:
            if (
                _DMA_MIN_ELEMENTS <= numel <= _INDEX_LIMIT - dma_block * cores
                and A.data_ptr() % _DMA_ALIGNMENT == 0
            ):
                paired_block = _PAIRED_DMA_BLOCKS.get(A.dtype)
                if (
                    paired_block is not None
                    and _PAIR_MIN_ELEMENTS <= numel <= _PAIR_MAX_ELEMENTS
                ):
                    pairs, tail = divmod(numel, 2 * paired_block)
                    grid = (min(cores, pairs),)
                    if tail:
                        _truncate_pairs[grid](
                            A, A, pairs, paired_block, numel, True, multibuffer=False
                        )
                    else:
                        _truncate_pairs[grid](
                            A, A, pairs, paired_block, multibuffer=False
                        )
                elif A.dtype == torch.float32 and numel >= _FP32_WRITEBACK_MIN_ELEMENTS:
                    tiles, tail = divmod(numel, dma_block)
                    grid = (min(cores, tiles),)
                    if tail:
                        _truncate_fp32_adaptive[grid](
                            A,
                            A,
                            tiles,
                            dma_block,
                            fragments,
                            numel,
                            True,
                            multibuffer=False,
                        )
                    else:
                        _truncate_fp32_adaptive[grid](
                            A, A, tiles, dma_block, fragments, multibuffer=False
                        )
                else:
                    grid = (min(cores, numel // dma_block),)
                    _truncate_bulk[grid](
                        A,
                        A,
                        numel,
                        dma_block,
                        fragments,
                        bool(numel % dma_block),
                        multibuffer=False,
                    )
            else:
                block = min(_MAX_BLOCK, triton.next_power_of_2(numel))
                grid = (min(cores, triton.cdiv(numel, block)),)
                _truncate_contiguous[grid](
                    A,
                    numel,
                    block,
                    numel % block == 0,
                    numel > _INDEX_LIMIT - block * cores,
                    num_stages=2,
                )
        else:
            grid = (min(cores, triton.cdiv(numel, _STRIDED_BLOCK)),)
            _truncate_strided[grid](
                A,
                numel,
                tuple(A.shape),
                A.stride(),
                _STRIDED_BLOCK,
                numel > _INDEX_LIMIT - _STRIDED_BLOCK * cores,
            )
    return A


@triton.jit
def _max_writeback_flag(left, right):
    return tl.maximum(left, right)


@triton.jit(do_not_specialize=["tiles"])
def _truncate_fp32_check_fragments(
    x, y, tiles, block: tl.constexpr, fragments: tl.constexpr
):
    pid = tl.program_id(0)
    tiles_per_core = tl.cdiv(tiles, tl.num_programs(0))
    first = pid * tiles_per_core
    last = tl.minimum(first + tiles_per_core, tiles)
    lane = tl.arange(0, block)
    part: tl.constexpr = block // fragments
    part_lane = tl.arange(0, part)
    staging = tle.dsa.alloc([block], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    for tile in tle.dsa.pipeline(first, last, 1, num_stages=2):
        start = tile * block
        tle.dsa.copy(x + start + lane, staging, [block], inter_no_alias=True)
        for fragment in tl.static_range(fragments):
            offset = fragment * part
            view = tle.dsa.subview(staging, [offset], [part], [1])
            value = tle.dsa.to_tensor(view, writable=False)
            # Signed floor is only used to check whether the fragment is already integral.
            flags = tl.where(
                value != tl.floor(value),
                tl.full((part,), 1.0, tl.float16),
                tl.full((part,), 0.0, tl.float16),
            )
            if tl.reduce(flags, axis=0, combine_fn=_max_writeback_flag) != 0:
                rounded = tl.floor(tl.abs(value))
                sign = value.to(tl.int32, bitcast=True) & -2147483648
                result = (rounded.to(tl.int32, bitcast=True) | sign).to(
                    tl.float32, bitcast=True
                )
                tl.store(y + start + offset + part_lane, result)


@triton.jit(do_not_specialize=["tiles", "numel"])
def _truncate_fp32_adaptive(
    x,
    y,
    tiles,
    block: tl.constexpr,
    fragments: tl.constexpr,
    numel=0,
    has_tail: tl.constexpr = False,
):
    first = tl.program_id(0) * tl.cdiv(tiles, tl.num_programs(0))
    positions = first * block + tl.arange(0, 128)
    values = tl.load(x + positions, positions < tiles * block, other=0)
    magnitude = tl.abs(values)
    # The short probe selects a loop. Only a full fragment check can skip a store.
    if tl.max((magnitude != tl.floor(magnitude)).to(tl.int32), axis=0):
        _truncate_bulk(x, y, tiles * block, block, fragments, False)
    else:
        _truncate_fp32_check_fragments(x, y, tiles, block, fragments)
    if has_tail:
        _truncate_tail(x, y, tiles * block, numel)
