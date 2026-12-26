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

"""Shared Ascend implementation for in-place truncation toward zero.

``aten::fix_`` and ``aten::trunc_`` are semantic aliases in PyTorch. This
private helper holds the shared TLE/Triton kernels, dynamic shape/stride
dispatch, and autograd/view/version handling so ``fix_.py`` (used by this PR)
and the sibling ``trunc_.py`` backend operator can reuse one implementation
without duplicating kernel and dispatch code.
"""

from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from torch import is_inference_mode_enabled
from torch.autograd.forward_ad import unpack_dual

from flag_gems.ops.zeros import zeros_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_DMA_ALIGNMENT = 32
_INDEX_LIMIT = 1 << 31
_PAIR_BLOCKS = {torch.float16: 8192, torch.bfloat16: 8192, torch.float32: 4096}
_DMA_BLOCKS = {
    torch.float16: (16384, 1),
    torch.bfloat16: (16384, 2),
    torch.float32: (16384, 2),
}


@lru_cache(maxsize=None)
def _device_limits(device):
    properties = torch_device_fn.get_device_properties(device)
    return properties.vector_core_num, properties.L2_cache_size


@triton.jit
def _truncate(value):
    if value.dtype == tl.float32:
        word: tl.constexpr = tl.int32
        sign_bit: tl.constexpr = -2147483648
    else:
        word: tl.constexpr = tl.int16
        sign_bit: tl.constexpr = -32768
    sign = value.to(word, bitcast=True) & sign_bit
    integral = tl.floor(tl.abs(value)).to(value.dtype).to(word, bitcast=True)
    return (integral | sign).to(value.dtype, bitcast=True)


@triton.jit
def _truncate_tail(x, y, first, numel):
    block: tl.constexpr = 1024
    start = first + tl.program_id(0) * block
    step = tl.num_programs(0) * block
    for base in range(start, numel, step):
        index = base + tl.arange(0, block)
        valid = index < numel
        value = tl.load(x + index, valid, other=0)
        tl.store(y + index, _truncate(value), valid)


@triton.jit(do_not_specialize=["numel"])
def _truncate_pairs(x, y, numel, block: tl.constexpr):
    pairs = numel // (2 * block)
    per_core = tl.cdiv(pairs, tl.num_programs(0))
    first = tl.program_id(0) * per_core
    last = tl.minimum(first + per_core, pairs)
    lane = tl.arange(0, block)
    left_ub = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    right_ub = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    for pair in tle.dsa.pipeline(first, last, 1, num_stages=2):
        if x.dtype.element_ty == tl.float32:
            left = pair * block + lane
            right = left + pairs * block
        else:
            left = pair * (2 * block) + lane
            right = left + block
        tle.dsa.copy(x + left, left_ub, [block], inter_no_alias=True)
        tle.dsa.copy(x + right, right_ub, [block], inter_no_alias=True)
        left_value = tle.dsa.to_tensor(left_ub, writable=False)
        right_value = tle.dsa.to_tensor(right_ub, writable=False)
        tl.store(y + left, _truncate(left_value))
        tl.store(y + right, _truncate(right_value))
    _truncate_tail(x, y, pairs * (2 * block), numel)


@triton.jit
def _maximum(left, right):
    return tl.maximum(left, right)


@triton.jit
def _dma_tiles(
    x, y, first, last, block: tl.constexpr, fragments: tl.constexpr, check: tl.constexpr
):
    lane = tl.arange(0, block)
    part: tl.constexpr = block // fragments
    part_lane = tl.arange(0, part)
    ub = tle.dsa.alloc(
        [block], dtype=x.dtype.element_ty, mem_addr_space=tle.dsa.ascend.UB
    )
    # Each program owns disjoint tiles, including when x and y alias.
    for tile in tle.dsa.pipeline(first, last, 1, num_stages=2):
        start = tile * block
        tle.dsa.copy(x + start + lane, ub, [block], inter_no_alias=True)
        for fragment in tl.static_range(fragments):
            offset = fragment * part
            if fragments == 1:
                view = ub
            else:
                view = tle.dsa.subview(ub, [offset], [part], [1])
            value = tle.dsa.to_tensor(view, writable=False)
            if check:
                # Floor is used only to detect a changed fragment. The store
                # still rounds toward zero and restores the original sign.
                flags = tl.where(value != tl.floor(value), 1.0, 0.0).to(tl.float16)
                if tl.reduce(flags, axis=0, combine_fn=_maximum) != 0:
                    tl.store(y + start + offset + part_lane, _truncate(value))
            else:
                tl.store(y + start + offset + part_lane, _truncate(value))


@triton.jit(do_not_specialize=["numel"])
def _truncate_dma(
    x, y, numel, block: tl.constexpr, fragments: tl.constexpr, wide: tl.constexpr
):
    if wide:
        numel = numel.to(tl.int64)
    tiles = numel // block
    per_core = tl.cdiv(tiles, tl.num_programs(0))
    first = tl.program_id(0) * per_core
    last = tl.minimum(first + per_core, tiles)
    if x.dtype.element_ty == tl.float32:
        sample_index = first * block + tl.arange(0, 128)
        sample = tl.load(x + sample_index, sample_index < tiles * block, other=0)
        magnitude = tl.abs(sample)
        if tl.max((magnitude != tl.floor(magnitude)).to(tl.int32), axis=0):
            _dma_tiles(x, y, first, last, block, fragments, False)
        else:
            _dma_tiles(x, y, first, last, block, fragments, True)
    else:
        _dma_tiles(x, y, first, last, block, fragments, False)
    _truncate_tail(x, y, tiles * block, numel)


@triton.jit(do_not_specialize=["numel", "sizes", "strides"])
def _truncate_indexed(
    x, numel, sizes, strides, block: tl.constexpr, wide: tl.constexpr
):
    if wide:
        numel = numel.to(tl.int64)
    lane = tl.arange(0, block)
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    if len(sizes) == 0:
        for start in range(pid * block, numel, cores * block):
            index = start + lane
            valid = index < numel
            value = tl.load(x + index, valid, other=0)
            tl.store(x + index, _truncate(value), valid)
    else:
        inner_size = (sizes[-1] - 3) // 2
        inner_stride = (strides[-1] - 3) // 2
        tiles_per_row = tl.cdiv(inner_size, block)
        tiles = (numel // inner_size) * tiles_per_row
        for tile in range(pid, tiles, cores):
            row = tile // tiles_per_row
            column = (tile % tiles_per_row) * block + lane
            base = tl.full((), 0, tl.int64)
            # Decompose the row once per tile, outside the vector lanes.
            for axis in tl.static_range(len(sizes) - 2, -1, -1):
                size = (sizes[axis] - 3) // 2
                stride = (strides[axis] - 3) // 2
                base += (row % size).to(tl.int64) * stride
                row = row // size
            offset = base + column.to(tl.int64) * inner_stride
            valid = column < inner_size
            value = tl.load(x + offset, valid, other=0)
            tl.store(x + offset, _truncate(value), valid)


def _launch(A):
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
        cores, l2_bytes = _device_limits(A.device)
        dma_block, fragments = _DMA_BLOCKS[A.dtype]
        pair_block = _PAIR_BLOCKS[A.dtype]
        if (
            layout == MemOverlap.No
            and A.data_ptr() % _DMA_ALIGNMENT == 0
            and numel >= cores * dma_block
        ):
            pairs = numel // (2 * pair_block)
            # Leave room in L2 for other streams and concurrent accesses.
            if pairs >= cores and numel * A.element_size() <= l2_bytes // 2:
                _truncate_pairs[(cores,)](A, A, numel, pair_block, multibuffer=False)
            else:
                wide = numel > _INDEX_LIMIT - dma_block * cores
                _truncate_dma[(cores,)](
                    A, A, numel, dma_block, fragments, wide, multibuffer=False
                )
        else:
            contiguous = layout == MemOverlap.No
            # FlagTree specializes tuple entries equal to 1 or divisible by the
            # alignment. Encode runtime metadata as odd values greater than 1.
            if contiguous:
                sizes, strides = (), ()
                block = 1024
                tiles = triton.cdiv(numel, block)
            else:
                dimensions = sorted(
                    (
                        (size, stride)
                        for size, stride in zip(A.shape, A.stride())
                        if size != 1
                    ),
                    key=lambda dim: dim[1],
                    reverse=True,
                )
                sizes = tuple(2 * size + 3 for size, _ in dimensions)
                strides = tuple(2 * stride + 3 for _, stride in dimensions)
                block = 256
                inner_size = dimensions[-1][0]
                tiles = (numel // inner_size) * triton.cdiv(inner_size, block)
            grid = (min(cores, tiles),)
            wide = numel > _INDEX_LIMIT - block * cores
            _truncate_indexed[grid](A, numel, sizes, strides, block, wide)
    return A


@triton.jit(do_not_specialize=["numel"])
def _zero_gradient_kernel(out, numel, block: tl.constexpr):
    # Keep length alignment out of the launch key. The shared zero loop
    # is inlined here, so its own launch specializations do not apply.
    zeros_kernel(out, numel, block)


def _zero_gradient(grad):
    # An upstream gradient can be expanded or shared with the caller.
    out = torch.empty_like(grad, memory_format=torch.contiguous_format)
    n = out.numel()
    if n:
        cores, _ = _device_limits(grad.device)
        # A 16K tile writes at most 64 KiB for our floating dtypes. Use
        # smaller tiles when a full wave would leave vector cores idle.
        block = 16384 if n >= cores * 16384 else 1024
        grid = (min(cores, triton.cdiv(n, block)),)
        with torch_device_fn.device(grad.device):
            _zero_gradient_kernel[grid](out, n, block)
    return out


class _TruncInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark_dirty(x)
        return _launch(x)

    @staticmethod
    def backward(ctx, grad):
        return _zero_gradient(grad)

    @staticmethod
    def jvp(ctx, tangent):
        from flag_gems.ops.fill import fill_scalar_

        # A dirty primal requires a dirty tangent with the same aliasing.
        # fill_scalar_ respects the tangent strides and bumps its version.
        return fill_scalar_(tangent, 0)


def _check_inplace(x):
    # Function.mark_dirty validates after forward, too late for a device write.
    if x._is_view():
        # Only creation metadata distinguishes a normal non-leaf view
        # from one created by split, a custom Function or no_grad.
        meta = torch._C._autograd._get_creation_meta(x)
        if meta != torch._C._autograd.CreationMeta.DEFAULT:
            raise RuntimeError(f"Cannot modify a view created with {meta} in-place")
        if x._base.requires_grad and x._base.is_leaf:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad "
                "is being used in an in-place operation."
            )
    if x.is_leaf:
        raise RuntimeError(
            "a leaf Variable that requires grad "
            "is being used in an in-place operation."
        )


def trunc_inplace(self):
    """Shared Ascend implementation for the in-place trunc and fix aliases."""
    if self.is_inference() and not is_inference_mode_enabled():
        raise RuntimeError("Inplace update to inference tensor outside InferenceMode")
    # During ATen redispatch the outer autograd and ADInplaceOrView kernels
    # already own view checks, differentiation and the single version bump.
    if torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        return _launch(self)
    if torch.is_grad_enabled() and self.requires_grad:
        _check_inplace(self)
        return _TruncInplace.apply(self)
    if unpack_dual(self).tangent is not None:
        return _TruncInplace.apply(self)
    result = _launch(self)
    torch.autograd.graph.increment_version(self)
    return result
