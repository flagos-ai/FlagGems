# Copyright 2026, The FlagOS Contributors.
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
#
import functools
import logging

import torch
import torch_npu
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

from flag_gems.ops.atanh import _atanh_derivative
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)


@triton.jit
def _atanh_value(x, RATIO: tl.constexpr, COMPACT: tl.constexpr = False):
    if COMPACT and x.dtype != tl.float32:
        # For |x| < 1/64, atanh(x) differs by less than half an ulp in
        # either 16-bit format. Preserve the input, including signed zero.
        value = x.to(tl.float32)
        far = 0.5 * (tl.log(1.0 + value) - tl.log(1.0 - value))
        return tl.where(tl.abs(value) < 1.0 / 64.0, value, far)
    x = x.to(tl.float32)
    square = x * x
    if COMPACT:
        # Shorten the live polynomial for single-wave FP32 tiles. Balance the
        # cubic relative error at the endpoint and the interior extremum.
        near = tl.math.fma(x * square, 0.334145, x)
        far = 0.5 * tl.log((1.0 + x) / (1.0 - x))
        return tl.where(tl.abs(x) < 0.07, near, far)
    # Use the Taylor expansion near zero to avoid cancellation in the log.
    polynomial = tl.math.fma(square, 1.0 / 5.0, 1.0 / 3.0)
    near = tl.math.fma(x * square, polynomial, x)
    if RATIO:
        far = 0.5 * tl.log((1.0 + x) / (1.0 - x))
    else:
        far = 0.5 * (tl.log(1.0 + x) - tl.log(1.0 - x))
    return tl.where(tl.abs(x) < 0.09375, near, far)


@libentry(cache_binding=True)
@triton.jit(
    do_not_specialize=["n", "width", "pitch", "step"],
)
def _atanh_tile_kernel(
    x, n, width, pitch, step, LAYOUT: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    if LAYOUT == "rows":
        for tile in range(tl.program_id(0), (n - 1) // BLOCK + 1, tl.num_programs(0)):
            i = tile.to(n.dtype) * BLOCK + lane
            offset = i.to(tl.int64) * step
            if pitch != 0:
                padding = pitch - width.to(tl.int64) * step
                offset += (i // width).to(tl.int64) * padding
            value = tl.load(x + offset, i < n, other=0)
            tl.store(x + offset, _atanh_value(value, False).to(value.dtype), i < n)
    else:
        # A single wave. Only the last worker may need a partial tile.
        i = tl.program_id(0) * BLOCK + lane
        offset = i * step if LAYOUT == "vector" else i
        value = tl.load(x + offset, i < n, other=0)
        result = _atanh_value(value, False, True)
        tl.store(x + offset, result.to(value.dtype), i < n)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n"])
def _atanh_stream_kernel(
    source, target, n, BLOCK: tl.constexpr, PREFETCH: tl.constexpr
):
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    tiles = n // BLOCK
    tiles_per_worker = tiles // workers
    extra = tiles % workers
    first = pid * tiles_per_worker + tl.minimum(pid, extra)
    end = first + tiles_per_worker + (pid < extra).to(tl.int32)
    lane = tl.arange(0, BLOCK)

    if PREFETCH:
        # Separate source and target operands let the next aligned tile load
        # overlap the preceding tile's writeback even though both alias.
        previous = tl.load(source + first.to(tl.int64) * BLOCK + lane)
        for tile in tl.range(first + 1, end, num_stages=2):
            offset = tile.to(tl.int64) * BLOCK + lane
            current = tl.load(source + offset)
            result = _atanh_value(previous, True).to(previous.dtype)
            tl.store(target + offset - BLOCK, result)
            previous = current
        result = _atanh_value(previous, True).to(previous.dtype)
        tl.store(target + (end - 1).to(tl.int64) * BLOCK + lane, result)
    else:
        for tile in tl.range(first, end, num_stages=2):
            offset = tile.to(tl.int64) * BLOCK + lane
            value = tl.load(source + offset)
            result = _atanh_value(value, False, True).to(value.dtype)
            tl.store(target + offset, result)

    # Start at the least loaded worker. A short tail should not execute
    # a whole extra UB tile on the critical path.
    tail = n % BLOCK
    for start in range((workers - 1 - pid) * 256, tail, workers * 256):
        part = start + tl.arange(0, 256)
        tail_offset = tiles.to(tl.int64) * BLOCK + part
        valid = part < tail
        tail_value = tl.load(source + tail_offset, valid, other=0)
        tail_result = _atanh_value(tail_value, PREFETCH, not PREFETCH).to(
            tail_value.dtype
        )
        tl.store(target + tail_offset, tail_result, valid)


@triton.jit(
    do_not_specialize=["n", "rank"],
    do_not_specialize_on_alignment=["x", "grad", "out", "layout"],
)
def _atanh_layout_kernel(
    x,
    grad,
    out,
    layout,
    n,
    rank,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    NEG_GRAD: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    tiles = (n - 1) // BLOCK + 1
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        linear = tile.to(tl.int64) * BLOCK + lane
        if MODE == "flat_copy" or MODE == "flat_backward":
            x_offset = linear
            grad_offset = linear
        else:
            remaining = linear
            x_offset = tl.full((BLOCK,), 0, tl.int64)
            grad_offset = tl.full((BLOCK,), 0, tl.int64)
            for dim in range(rank - 1, -1, -1):
                size = tl.load(layout + dim)
                coord = remaining % size
                x_offset += coord * tl.load(layout + rank + dim)
                if MODE == "backward":
                    grad_offset += coord * tl.load(layout + 2 * rank + dim)
                remaining //= size
        valid = linear < n
        value = tl.load(x + x_offset, valid, other=0)
        if MODE == "inplace":
            result = _atanh_value(value, False)
            tl.store(out + x_offset, result.to(out.dtype.element_ty), valid)
        else:
            if MODE == "backward" or MODE == "flat_backward":
                gradient = tl.load(grad + grad_offset, valid, other=0)
                if NEG_GRAD:
                    gradient = -gradient
                value = _atanh_derivative(value, gradient)
            tl.store(out + linear, value.to(out.dtype.element_ty), valid)


def _rows(x):
    # In-place pointwise updates may visit a permutation in storage order.
    axes = sorted(
        (stride, size) for stride, size in zip(x.stride(), x.shape) if size > 1
    )
    step, width = axes[0]
    rows, pitch = 1, 0
    for stride, size in axes[1:]:
        if not pitch and stride == width * step:
            width *= size
        elif not pitch:
            pitch, rows = stride, size
        elif stride == pitch * rows:
            rows *= size
        else:
            return None
    return width, pitch, step


def _launch_layout(x, out, mode, grad=None):
    n = x.numel()
    if n == 0:
        return out
    if x.is_contiguous() and (grad is None or grad.is_contiguous()):
        # The flat modes compile out all layout loads. Pass a real tensor
        # so profiler hooks can still inspect the unused pointer argument.
        layout, rank = x, 0
        mode = "flat_" + mode
        block = 4096
    else:
        strides = x.stride() if grad is None else (*x.stride(), *grad.stride())
        layout = torch.tensor((*x.shape, *strides), dtype=torch.int64, device=x.device)
        rank = x.ndim
        block = 128
    with torch_device_fn.device(x.device):
        grid = (min(_grid_limit(x.device), triton.cdiv(n, block)),)
        _atanh_layout_kernel[grid](
            x,
            x if grad is None else grad,
            out,
            layout,
            n,
            rank,
            mode,
            block,
            grad is not None and grad.is_neg(),
        )
    return out


def _copy_for_backward(x):
    # atanh is odd, so updating the underlying values preserves a negative
    # view. The derivative only needs their squares, independent of sign.
    return _launch_layout(
        x, torch.empty(x.shape, dtype=x.dtype, device=x.device), "copy"
    )


# Only cache the compiled runner, never a tensor, shape, stride or stream.
_ROW_RUNNERS = {}
_raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)


@functools.lru_cache(maxsize=None)
def _grid_limit(device):
    # Query the public configuration inside the corresponding device context.
    return get_codegen_config().max_grid_size[0]


def _apply_rows(x, n, width, pitch, step, cores):
    # Use a single vector wave when its masked indices also fit in i32.
    vector = not pitch and n <= cores * 16 and (n + 15) * step < 2**31
    block = 16 if vector else 32
    workers = min(cores, (n + block - 1) // block)
    # LibEntry owns the ABI for wide scalars. Only reuse the fixed i32 ABI.
    if max(n, pitch, step) >= 2**31:
        _atanh_tile_kernel[(workers,)](x, n, width, pitch, step, "rows", 32)
        return x
    mode = "vector" if vector else "rows"
    key = (mode, x.device, x.dtype, workers, x.data_ptr() % 16 == 0)
    run = _ROW_RUNNERS.get(key)
    if run is None:
        kernel, _ = _atanh_tile_kernel[(workers,)](
            x, n, width, pitch, step, mode, block
        )
        _ROW_RUNNERS[key] = kernel[(workers, 1, 1)]
    else:
        stream = (
            _raw_stream(x.device.index)
            if _raw_stream
            else torch_device_fn.current_stream().npu_stream
        )
        run(x, n, width, pitch, step, mode, block, stream=stream)
    return x


def _atanh_inplace(x):
    n = x.numel()
    if n == 0:
        return x
    if x.device.index != torch_device_fn.current_device():
        with torch_device_fn.device(x.device):
            return _atanh_inplace(x)

    cores = _grid_limit(x.device)
    if not x.is_contiguous():
        if x.ndim == 1:
            return _apply_rows(x, n, n, 0, x.stride(0), cores)
        rows = _rows(x)
        if rows is None:
            return _launch_layout(x, x, "inplace")
        width, pitch, step = rows
        if width != n or step != 1:
            return _apply_rows(x, n, width, pitch, step, cores)

    prefetch = x.element_size() == 4
    stream_tile = 4096 if prefetch else 8192
    if n > 8192 * cores:
        _atanh_stream_kernel[(cores,)](x, x, n, stream_tile, prefetch)
    else:
        load = triton.cdiv(n, cores)
        # For large tiles, round to 512 elements to keep more
        # workers active without doubling the number of masked lanes.
        if load > 4096:
            block = triton.cdiv(load, 512) * 512
        else:
            # Limit excess workers and masked lanes together on short vectors.
            block = triton.next_power_of_2(max(512, load, min(1024, 3 * load)))
        grid = (triton.cdiv(n, block),)
        _atanh_tile_kernel[grid](x, n, n, 0, 1, "dense", block)
    return x


def _check_inplace(x):
    if x.is_inference() and not torch._C.is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed"
        )
    if torch.is_grad_enabled() and x.requires_grad:
        # mark_dirty would detect a forbidden rebase only after the kernel
        # had already changed the storage shared by the other views.
        if x._base is not None:
            meta = torch._C._autograd._get_creation_meta(x)
            kinds = torch._C._autograd.CreationMeta
            if meta == kinds.MULTI_OUTPUT_NODE:
                raise RuntimeError(
                    "Cannot modify an output of a function that returns multiple views inplace"
                )
            if meta == kinds.NO_GRAD_MODE:
                raise RuntimeError(
                    "A view was created in no_grad mode and is being modified "
                    "inplace with grad mode enabled"
                )
            if meta != kinds.DEFAULT:
                raise RuntimeError(f"Cannot modify a view created under {meta} inplace")
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if x._base is not None and x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    strides = x.stride()
    if 0 in strides and any(
        size > 1 and stride == 0 for size, stride in zip(x.shape, strides)
    ):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
        )


class _AtanhInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        saved = _copy_for_backward(x)
        result = _atanh_inplace(x)
        # Saving the output also detects subsequent in-place changes.
        ctx.save_for_backward(saved, result)
        ctx.mark_dirty(x)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, _ = ctx.saved_tensors
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        return _launch_layout(x, out, "backward", grad)


def atanh_(A):
    """Compute the inverse hyperbolic tangent in place."""
    logger.debug("GEMS_ASCEND ATANH_")
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            f"result type Float can't be cast to the desired output type {A.dtype}"
        )
    _check_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return _AtanhInplace.apply(A)
    result = _atanh_inplace(A)
    increment_version(A)
    return result
