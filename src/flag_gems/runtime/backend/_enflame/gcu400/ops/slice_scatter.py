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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

# GCU launcher caps grid.x at 65535; the y axis carries the remaining row blocks.
_MAX_GRID_X = 65535


def contiguous_strides(shape):
    out = []
    stride = 1
    for n in reversed(shape):
        out.append(stride)
        stride *= max(n, 1)
    return tuple(reversed(out))


@triton.jit
def offset(linear, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    result = tl.full(linear.shape, 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        result += linear % SHAPE[d] * STRIDES[d]
        linear = linear // SHAPE[d]
    return result


@triton.jit
def stripe_kernel(
    G,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    DIM: tl.constexpr,
    INNER: tl.constexpr,
    START: tl.constexpr,
    STOP: tl.constexpr,
    STEP: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < N
    c = i // INNER % SHAPE[DIM]
    selected = (c >= START) & (c < STOP) & ((c - START) % STEP == 0)
    value = tl.load(G + offset(i, SHAPE, GS), live, other=0)
    tl.store(O + i, tl.where(selected, 0, value), live)


def stripe(grad, src, dim, start, stop, step, select=False):
    dim %= grad.ndim
    out = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
    n = grad.numel()
    if n:
        stripe_kernel[triton.cdiv(n, 256),](
            grad,
            out,
            n,
            tuple(grad.shape),
            grad.stride(),
            dim,
            math.prod(grad.shape[dim + 1 :]),
            start,
            stop,
            step,
            256,
        )
    strides = list(grad.stride())
    if select:
        strides.pop(dim)
    else:
        strides[dim] *= step
    selected = torch.as_strided(
        grad,
        tuple(src.shape) if isinstance(src, torch.Tensor) else tuple(src),
        tuple(strides),
        grad.storage_offset() + start * grad.stride(dim),
    )
    return (out, selected)


def _slice_spec(inp, src, dim, start, end, step):
    # This backend requires both operands on one device. ATen can also copy
    # CPU sources into CUDA destinations; that transfer is outside this kernel.
    if src.device != inp.device:
        raise RuntimeError("inp and src must reside on the same device")
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("dimension out of range")
    if step <= 0:
        raise ValueError("slice step must be positive")
    dim %= inp.ndim
    start, stop, step = slice(start, end, step).indices(inp.shape[dim])
    shape = list(inp.shape)
    shape[dim] = len(range(start, stop, step))
    if tuple(src.shape) != tuple(shape):
        raise RuntimeError("source shape does not match slice")
    return dim, start, stop, step


def slice_scatter_backward(grad_output, self, src, dim=0, start=None, end=None, step=1):
    dim, start, stop, step = _slice_spec(self, src, dim, start, end, step)
    with torch_device_fn.device(grad_output.device):
        return stripe(grad_output, src, dim, start, stop, step)


class Launch:
    """Cache code per graph; the public launcher reads the current stream/hooks."""

    def __init__(self, grid, constants):
        self.grid = (grid, 1, 1)
        self.constants = constants
        self.compiled = None

    def __call__(self, grad, out):
        if self.compiled is None:
            self.compiled = stripe_kernel[self.grid](
                grad, out, *self.constants, num_warps=4
            )
        else:
            self.compiled[self.grid](grad, out, *self.constants)


def prepare_index(x, src, spec):
    # slice_scatter's derivative needs shapes and slice parameters only.
    # Capturing input tensors or saving them would add needless version checks.
    shape, dtype, device, n = tuple(x.shape), x.dtype, x.device, x.numel()
    dim, start, stop, step = spec
    strides = list(contiguous_strides(shape))
    view_offset = start * strides[dim]
    strides[dim] *= step
    srcshape, view_strides = tuple(src.shape), tuple(strides)
    constants = (
        n,
        shape,
        contiguous_strides(shape),
        dim,
        math.prod(shape[dim + 1 :]),
        start,
        stop,
        step,
        256,
    )
    launch = Launch(triton.cdiv(n, 256), constants)

    def backward(grad):
        if not grad.is_contiguous() or grad.data_ptr() & 15:
            with torch_device_fn.device(device):
                return stripe(grad, srcshape, dim, start, stop, step)
        out = torch.empty(shape, dtype=dtype, device=device)
        if n:
            with torch_device_fn.device(device):
                launch(grad, out)
        selected = torch.as_strided(
            grad, srcshape, view_strides, grad.storage_offset() + view_offset
        )
        return out, selected

    return backward


@triton.jit
def slice_scatter_kernel(
    INP,
    SRC,
    OUT,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    IS: tl.constexpr,
    SS: tl.constexpr,
    DIM: tl.constexpr,
    START: tl.constexpr,
    STOP: tl.constexpr,
    STEP: tl.constexpr,
    PRESERVE_STORAGE: tl.constexpr,
    BASE: tl.constexpr,
    ORDER: tl.constexpr,
    HAS_SRC: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    i = pid.to(tl.int64) * B + tl.arange(0, B)
    live = i < N
    if PRESERVE_STORAGE:
        # Decode storage positions, not logical indices, to copy padding as well
        # as values and preserve the native storage offset/strides in one launch.
        remaining = tl.maximum(i - BASE, 0)
        selected = i >= BASE
        source_offset = tl.full((B,), 0, tl.int64)
        for d in tl.static_range(len(ORDER)):
            coordinate = remaining // IS[ORDER[d]]
            remaining %= IS[ORDER[d]]
            selected &= coordinate < SHAPE[ORDER[d]]
            if HAS_SRC:
                if ORDER[d] == DIM:
                    selected &= (coordinate >= START) & (coordinate < STOP)
                    selected &= (coordinate - START) % STEP == 0
                    coordinate = (coordinate - START) // STEP
                source_offset += coordinate * SS[ORDER[d]]
        selected &= remaining == 0
        # A singleton axis may not occur in ORDER.
        if SHAPE[DIM] <= 1:
            selected &= (0 >= START) & (0 < STOP)
        input_offset = i - BASE
        output_offset = input_offset
    else:
        # Expanded inputs have a fresh dense output in ATen.
        remaining = i
        input_offset = tl.full((B,), 0, tl.int64)
        source_offset = tl.full((B,), 0, tl.int64)
        selected = tl.full((B,), True, tl.int1)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            coordinate = remaining % SHAPE[axis]
            remaining //= SHAPE[axis]
            input_offset += coordinate * IS[axis]
            if HAS_SRC:
                if axis == DIM:
                    selected &= (coordinate >= START) & (coordinate < STOP)
                    selected &= (coordinate - START) % STEP == 0
                    coordinate = (coordinate - START) // STEP
                source_offset += coordinate * SS[axis]
        output_offset = i
    value = tl.load(INP + input_offset, live, other=0)
    if HAS_SRC:
        replacement = tl.load(SRC + source_offset, live & selected, other=0)
        replacement = replacement.to(OUT.dtype.element_ty)
        value = tl.where(selected, replacement, value)
    tl.store(OUT + output_offset, value, live)


@triton.jit
def _copy_storage(INP, OUT, N: tl.constexpr, BASE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    value = tl.load(INP + i - BASE, i < N, other=0)
    tl.store(OUT + i - BASE, value, i < N)


@triton.jit
def assign_kernel(
    S,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    OS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < N
    value = tl.load(S + offset(i, SHAPE, SS), live, other=0)
    tl.store(O + offset(i, SHAPE, OS), value, live)


def _storage_order(inp):
    axes = sorted(
        (d for d, n in enumerate(inp.shape) if n > 1), key=lambda d: inp.stride(d)
    )
    span = 1
    for d in axes:
        if inp.stride(d) < span:
            return None
        span += (inp.shape[d] - 1) * inp.stride(d)
    return tuple(reversed(axes))


def _slice_scatter_forward_impl(inp, src, spec):
    dim, start, stop, step = spec
    with torch_device_fn.device(inp.device):
        if has_internal_overlapping(inp) == MemOverlap.Yes:
            out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
            n, base, order, preserve = inp.numel(), 0, (), False
        else:
            # Native clone_preserve_strides clones the underlying storage, so
            # gapped/offset views retain both their metadata and padding values.
            n = inp.untyped_storage().nbytes() // inp.element_size()
            storage = torch.empty((n,), dtype=inp.dtype, device=inp.device)
            base, preserve = inp.storage_offset(), True
            # Bind metadata on the allocation itself: returning a view from a
            # custom Function forbids later output mutation in autograd.
            out = storage.as_strided_(inp.shape, inp.stride(), base)
            order = _storage_order(inp)
        if not n:
            return out
        if preserve and order is None:
            # Irregular overlapping layouts cannot be inverted uniquely. Mirror
            # ATen's storage-copy followed by slice assignment for this case.
            _copy_storage[(triton.cdiv(n, 256),)](inp, out, n, base, 256)
            if src.numel():
                strides = list(out.stride())
                strides[dim] *= step
                target = torch.as_strided(
                    out, src.shape, strides, base + start * out.stride(dim)
                )
                assign_kernel[(triton.cdiv(src.numel(), 256),)](
                    src,
                    target,
                    src.numel(),
                    tuple(src.shape),
                    src.stride(),
                    target.stride(),
                    256,
                )
        else:
            # 256 elements per CTA keeps the copy/scatter memory path compact.
            nblocks = triton.cdiv(n, 256)
            gx = min(nblocks, _MAX_GRID_X)
            slice_scatter_kernel[(gx, triton.cdiv(nblocks, gx))](
                inp,
                src,
                out,
                n,
                tuple(inp.shape),
                inp.stride(),
                src.stride(),
                dim,
                start,
                stop,
                step,
                preserve,
                base,
                order,
                bool(src.numel()),
                256,
            )
        return out


class IndexBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, inp, src):
        result = _slice_scatter_forward_impl(inp, src, spec)
        ctx.prepared = prepare_index(inp, src, spec)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad)
        return None, *ctx.prepared(grad)


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad):
    return IndexBackwardFunction.backward(ctx, grad)


def slice_scatter(inp, src, dim=0, start=None, end=None, step=1):
    logger.debug("GEMS_ENFLAME_GCU400 SLICE_SCATTER")
    spec = _slice_spec(inp, src, dim, start, end, step)
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        return IndexBackwardFunction.apply(spec, inp, src)
    return _slice_scatter_forward_impl(inp, src, spec)


__all__ = ["slice_scatter", "slice_scatter_backward"]
