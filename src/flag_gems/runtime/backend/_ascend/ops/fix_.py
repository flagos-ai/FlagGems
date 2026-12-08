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
from torch.autograd import forward_ad

from flag_gems.ops.fill import fill_scalar_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_MAX_BLOCK = 4096
_SMALL_BLOCK = 1024
_STRIDED_BLOCK = 256
_DMA_ALIGNMENT = 32
_DMA_MIN_ELEMENTS = 1 << 18
_FP32_HBM_MIN_ELEMENTS = 1 << 27
_INDEX_LIMIT = 1 << 31
_PAIR_MIN_ELEMENTS = 1 << 22
_PAIR_MAX_ELEMENTS = 1 << 24
_FP32_SMALL_TILE_MAX_ELEMENTS = 1 << 24
_PAIRED_DMA_BLOCKS = {torch.bfloat16: 8192, torch.float32: 4096}
_DMA_BLOCKS = {
    torch.float16: (16384, 1),
    torch.bfloat16: (16384, 2),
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


@triton.jit(do_not_specialize=["pairs"])
def _truncate_pairs(x, y, pairs, block: tl.constexpr):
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


@triton.jit
def _truncate_tail(x, y, numel, begin):
    block: tl.constexpr = 1024
    pid = tl.program_id(0)
    for start in range(begin + pid * block, numel, tl.num_programs(0) * block):
        positions = start + tl.arange(0, block)
        valid = positions < numel
        value = tl.load(x + positions, valid, other=0)
        tl.store(y + positions, _truncate(value), valid)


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
        _truncate_tail(x, y, numel, tiles * block)


@triton.jit
def _maximum_flag(left, right):
    return tl.maximum(left, right)


@triton.jit(do_not_specialize=["numel"])
def _truncate_fp32_bulk(
    x,
    y,
    numel,
    block: tl.constexpr,
    skip_unchanged: tl.constexpr,
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    tiles = numel // block
    tiles_per_core = tl.cdiv(tiles, cores)
    first = pid * tiles_per_core
    last = tl.minimum(first + tiles_per_core, tiles)
    lane = tl.arange(0, block)
    part: tl.constexpr = block // 2
    part_lane = tl.arange(0, part)
    staging = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )

    # x and y alias within a tile. Iterations own disjoint tiles, so loads of
    # future tiles can overlap the preceding tile's vector work and stores.
    for tile in tle.dsa.pipeline(first, last, 1, num_stages=2):
        start = tile * block
        tle.dsa.copy(x + start + lane, staging, [block], inter_no_alias=True)
        for fragment in tl.static_range(2):
            offset = fragment * part
            view = tle.dsa.subview(staging, [offset], [part], [1])
            value = tle.dsa.to_tensor(view, writable=False)
            magnitude = tl.abs(value)
            integral = tl.floor(magnitude)
            writeback = True
            if skip_unchanged:
                # A NaN forces the normal write path. The sign of an existing
                # zero or any other integral value already matches the result.
                zero = tl.full((), 0.0, tl.float16)
                one = tl.full((), 1.0, tl.float16)
                changed = tl.where(magnitude != integral, one, zero)
                writeback = tl.reduce(changed, 0, _maximum_flag) > 0.0
            if writeback:
                sign = value.to(tl.int32, bitcast=True) & -2147483648
                word = integral.to(tl.int32, bitcast=True) | sign
                tl.store(
                    y + start + offset + part_lane, word.to(tl.float32, bitcast=True)
                )


@triton.jit(do_not_specialize=["numel"])
def _truncate_fp32_hbm(x, y, numel, block: tl.constexpr):
    tiles = numel // block
    first = tl.program_id(0) * tl.cdiv(tiles, tl.num_programs(0))
    positions = first * block + tl.arange(0, 128)
    probe = tl.load(x + positions, positions < numel, other=0)
    magnitude = tl.abs(probe)
    if tl.max((magnitude != tl.floor(magnitude)).to(tl.int32), axis=0):
        # A fractional sample favors the unconditional bulk write path.
        _truncate_fp32_bulk(x, y, numel, block, False)
    else:
        _truncate_fp32_bulk(x, y, numel, block, True)
    _truncate_tail(x, y, numel, tiles * block)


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
def _truncate_tile(x, numel, block: tl.constexpr, even: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    if even:
        value = tl.load(x + index)
        tl.store(x + index, _truncate(value))
    else:
        valid = index < numel
        value = tl.load(x + index, valid, other=0)
        tl.store(x + index, _truncate(value), valid)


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


def _fix_inplace(self):
    if self.dtype in _INT_DTYPES:
        return self
    if self.dtype not in _FLOAT_DTYPES:
        raise RuntimeError(f"fix_ is not implemented for {self.dtype} on Ascend")

    numel = self.numel()
    if numel == 0:
        return self
    layout = has_internal_overlapping(self)
    if layout == MemOverlap.Yes:
        raise RuntimeError("fix_ cannot write to an internally overlapping tensor")
    with torch_device_fn.device(self.device):
        cores = _vector_core_count(self.device)
        dma_block, fragments = _DMA_BLOCKS[self.dtype]
        if self.dtype == torch.float32 and numel <= _FP32_SMALL_TILE_MAX_ELEMENTS:
            dma_block //= 2
        if layout == MemOverlap.No:
            if (
                _DMA_MIN_ELEMENTS <= numel <= _INDEX_LIMIT - dma_block * cores
                and self.data_ptr() % _DMA_ALIGNMENT == 0
            ):
                paired_block = _PAIRED_DMA_BLOCKS.get(self.dtype)
                if (
                    paired_block is not None
                    and _PAIR_MIN_ELEMENTS <= numel <= _PAIR_MAX_ELEMENTS
                    and numel % (2 * paired_block) == 0
                ):
                    pairs = numel // (2 * paired_block)
                    grid = (min(cores, pairs),)
                    _truncate_pairs[grid](
                        self, self, pairs, paired_block, multibuffer=False
                    )
                elif self.dtype == torch.float32 and numel >= _FP32_HBM_MIN_ELEMENTS:
                    _truncate_fp32_hbm[(cores,)](
                        self, self, numel, dma_block, multibuffer=False
                    )
                else:
                    grid = (min(cores, numel // dma_block),)
                    _truncate_bulk[grid](
                        self,
                        self,
                        numel,
                        dma_block,
                        fragments,
                        bool(numel % dma_block),
                        multibuffer=False,
                    )
            else:
                if numel <= cores * _SMALL_BLOCK:
                    block = min(_SMALL_BLOCK, triton.next_power_of_2(numel))
                    grid = (triton.cdiv(numel, block),)
                    _truncate_tile[grid](self, numel, block, numel % block == 0)
                    return self
                block = min(_MAX_BLOCK, triton.next_power_of_2(numel))
                grid = (min(cores, triton.cdiv(numel, block)),)
                _truncate_contiguous[grid](
                    self,
                    numel,
                    block,
                    numel % block == 0,
                    numel > _INDEX_LIMIT - block * cores,
                    num_stages=2,
                )
        else:
            grid = (min(cores, triton.cdiv(numel, _STRIDED_BLOCK)),)
            _truncate_strided[grid](
                self,
                numel,
                tuple(self.shape),
                self.stride(),
                _STRIDED_BLOCK,
                numel > _INDEX_LIMIT - _STRIDED_BLOCK * cores,
            )
    return self


class _FixInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self):
        result = _fix_inplace(self)
        ctx.mark_dirty(self)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output)

    @staticmethod
    def jvp(ctx, tangent):
        return fill_scalar_(tangent, 0)


def fix_(self):
    """Truncate real NPU tensor elements toward zero in place."""
    logger.debug("GEMS_ASCEND FIX_")
    if self.is_inference() and not torch._C.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to an inference tensor outside InferenceMode"
        )
    if torch.is_grad_enabled() and self.requires_grad:
        # fix_ aliases trunc_ at the composite key, so an override owns the
        # pre-write in-place validation and the version bump.
        if self.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        base = self._base
        if base is not None and base.is_leaf and base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
        return _FixInplace.apply(self)
    if forward_ad.unpack_dual(self).tangent is not None:
        return _FixInplace.apply(self)
    result = _fix_inplace(self)
    torch.autograd.graph.increment_version(self)
    return result
