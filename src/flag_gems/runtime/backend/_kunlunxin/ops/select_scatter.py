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

from flag_gems.ops.select_scatter import _make_select_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing import contiguous_strides
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)


@triton.jit
def _offset64(linear, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    # Compute the physical offset of a linear index for a strided view.
    # XPU miscompiles the single-iteration remainder/division loop for 1-D
    # shapes when the result feeds a store pointer; the direct multiply is
    # exact for the live range (0 <= linear < SHAPE[0]).
    if len(SHAPE) == 1:
        return linear * STRIDES[0]
    result = tl.full(linear.shape, 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        result += linear % SHAPE[d] * STRIDES[d]
        linear = linear // SHAPE[d]
    return result


@triton.jit
def _copy_flat_kernel(SRC, DST, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < N
    value = tl.load(SRC + i, live, other=0)
    tl.store(DST + i, value, live)


@triton.jit
def _copy_flat_kernel_nomask(SRC, DST, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(SRC + i)
    tl.store(DST + i, value)


@triton.jit
def _copy_flat_kernel_i64(SRC, DST, N, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    live = i < N
    value = tl.load(SRC + i, live, other=0)
    tl.store(DST + i, value, live)


def _copy_flat(src, dst):
    # Copy equal-length contiguous 1-D views byte-exactly. Packing into
    # 64-bit lanes keeps the XPU copy near the native clone bandwidth.
    n = src.numel()
    if (
        (n * src.element_size()) % 8 == 0
        and src.data_ptr() % 8 == 0
        and dst.data_ptr() % 8 == 0
    ):
        src = src.view(torch.int64)
        dst = dst.view(torch.int64)
        n = src.numel()
    block = min(16384, max(256, triton.next_power_of_2(n)))
    if n <= 0x7FFFFFFF - 0x4000:
        grid = (triton.cdiv(n, block),)
        if n % block == 0:
            _copy_flat_kernel_nomask[grid](src, dst, block)
        else:
            _copy_flat_kernel[grid](src, dst, n, block)
    else:
        _copy_flat_kernel_i64[(triton.cdiv(n, block),)](src, dst, n, block)


@triton.jit
def _gather_dense_kernel(
    S,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    live = i < N
    value = tl.load(S + _offset64(i, SHAPE, SS), live, other=0)
    tl.store(O + i, value, live)


@triton.jit
def _scatter_strided_kernel(
    S,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    OS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    live = i < N
    value = tl.load(S + _offset64(i, SHAPE, SS), live, other=0)
    tl.store(O + _offset64(i, SHAPE, OS), value, live)


def _select_forward(inp, src, dim, index):
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("dimension out of range")
    dim %= inp.ndim
    if not -inp.shape[dim] <= index < inp.shape[dim]:
        raise IndexError("select index out of range")
    index %= inp.shape[dim]
    expected = list(inp.shape)
    expected.pop(dim)
    if tuple(src.shape) != tuple(expected):
        raise RuntimeError("source shape does not match selection")
    if src.device != inp.device:
        raise RuntimeError("select_scatter expects self and src on the same device")
    start = index
    # Restrict the bulk copy fast path to canonical dense storage. Views
    # retaining offsets, padding, arbitrary singleton strides or overlap keep
    # the storage contract.
    canonical = (
        inp.is_contiguous()
        and inp.storage_offset() == 0
        and tuple(inp.stride()) == contiguous_strides(inp.shape)
        and inp.untyped_storage().nbytes() == inp.numel() * inp.element_size()
    )
    with torch_device_fn.device(inp.device):
        if canonical:
            out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
            n = inp.numel()
            if n:
                _copy_flat(inp.view(-1), out.view(-1))
        elif has_internal_overlapping(inp) == MemOverlap.Yes:
            out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
            if inp.numel():
                _gather_dense_kernel[(triton.cdiv(inp.numel(), 256),)](
                    inp,
                    out,
                    inp.numel(),
                    tuple(inp.shape),
                    inp.stride(),
                    256,
                )
        else:
            # Native clone_preserve_strides copies the full storage, including
            # padding, and retains the input view's offset as well as its strides.
            n = inp.untyped_storage().nbytes() // inp.element_size()
            storage = torch.empty((n,), dtype=inp.dtype, device=inp.device)
            if n:
                # Buffer loads cannot address bytes before the view pointer.
                source = inp.as_strided((n,), (1,), 0)
                _copy_flat(source, storage)
            out = storage.as_strided_(inp.shape, inp.stride(), inp.storage_offset())
        strides = list(out.stride())
        strides.pop(dim)
        target = torch.as_strided(
            out,
            tuple(src.shape),
            tuple(strides),
            out.storage_offset() + start * out.stride(dim),
        )
        if src.numel():
            _scatter_strided_kernel[(triton.cdiv(src.numel(), 256),)](
                src,
                target,
                src.numel(),
                tuple(src.shape),
                src.stride(),
                target.stride(),
                256,
            )
    return out


class IndexBackwardFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, inp, src, dim, index):
        result = _select_forward(inp, src, dim, index)
        ctx.prepared = _make_select_backward(inp, src, dim, index)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad)
        dx, ds = ctx.prepared(grad)
        return dx, ds, None, None


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad):
    return IndexBackwardFunction.backward(ctx, grad)


def select_scatter(inp, src, dim, index):
    logger.debug("GEMS_KUNLUNXIN SELECT_SCATTER")
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexBackwardFunction.apply(inp, src, dim, index)
    return _select_forward(inp, src, dim, index)


__all__ = ["select_scatter"]
