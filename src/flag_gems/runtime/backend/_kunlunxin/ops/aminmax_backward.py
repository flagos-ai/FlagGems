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

"""Kunlunxin fused aminmax backward.

The gradient of ``amin``/``amax`` is ``grad / count`` at the extremum positions,
where ``count`` is the number of elements tied with the extremum. The shared
implementation keeps one program per batch row and masks the scalar extrema
loads with ``row < M`` even though the launch grid is exactly ``M`` wide; this
XPU compiles that into an all-NaN gradient. It is also slow: the per-element
offset arithmetic defeats vectorization and the in-loop ``tl.sum`` tie counts
are pathological for multi-tile rows.

This override keeps the fused (count + write) structure but uses two
vectorized forms:

* ``aminmax_backward_2d``: [BLOCK_M, BLOCK_N] tiles with per-lane int32 tie
  counters reduced once per row. This is the fast path for contiguous rows
  (last-axis reductions and the flattened whole-tensor reduction).
* the same kernel on a permuted contiguous copy when the reduction axis is in
  the middle of a contiguous tensor (missing inner strides would otherwise
  force gather loads).
* ``aminmax_backward_kernel``: the strides-aware per-row form as a fallback for
  non-contiguous inputs and multi-axis reductions.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .copy import copy_

logger = logging.getLogger(__name__)

_MAX_BLOCK_N = 256
_MAX_BLOCK_M = 32


@triton.jit
def _logical_offset(linear, shapes: tl.constexpr, strides: tl.constexpr):
    offset = linear * 0
    for axis in tl.static_range(len(shapes) - 1, -1, -1):
        coordinate = linear % shapes.value[axis]
        linear = linear // shapes.value[axis]
        offset += coordinate * strides.value[axis]
    return offset


@libentry()
@triton.jit
def aminmax_backward_2d(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    grad_input,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    row_mask = rows < M
    inp = inp + rows * N
    grad_input = grad_input + rows * N
    minimum = tl.load(min_output + rows, mask=row_mask, other=0.0)
    maximum = tl.load(max_output + rows, mask=row_mask, other=0.0)

    # One tie counter per lane, reduced once per row after the loop. Reducing
    # inside the loop is far slower on this XPU for multi-tile rows.
    min_ties = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
    max_ties = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
    nan_ties = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        if NEED_MASK:
            mask = row_mask & (cols < N)
            value = tl.load(inp + cols, mask=mask)
            min_ties += tl.where(mask & (value == minimum), 1, 0)
            max_ties += tl.where(mask & (value == maximum), 1, 0)
            nan_ties += tl.where(mask & (value != value), 1, 0)
        else:
            value = tl.load(inp + cols)
            min_ties += (value == minimum).to(tl.int32)
            max_ties += (value == maximum).to(tl.int32)
            nan_ties += (value != value).to(tl.int32)

    min_count = tl.sum(min_ties, axis=1)[:, None]
    max_count = tl.sum(max_ties, axis=1)[:, None]
    nan_count = tl.sum(nan_ties, axis=1)[:, None]
    scaled_min_grad = tl.load(grad_min + rows, mask=row_mask, other=0.0).to(
        tl.float32
    ) * (1.0 / min_count.to(tl.float32))
    scaled_max_grad = tl.load(grad_max + rows, mask=row_mask, other=0.0).to(
        tl.float32
    ) * (1.0 / max_count.to(tl.float32))
    # A NaN anywhere in the reduced group (native amin/amax propagate NaN, so
    # the extrema themselves can also be NaN) taints the whole gradient, as
    # does an empty tie set.
    bad_group = (
        (min_count == 0)
        | (max_count == 0)
        | (nan_count > 0)
        | (minimum != minimum)
        | (maximum != maximum)
    )

    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        if NEED_MASK:
            mask = row_mask & (cols < N)
            value = tl.load(inp + cols, mask=mask)
            result = tl.where(value == minimum, scaled_min_grad, 0.0) + tl.where(
                value == maximum, scaled_max_grad, 0.0
            )
            result = tl.where(bad_group, float("nan"), result)
            tl.store(grad_input + cols, result, mask=mask)
        else:
            value = tl.load(inp + cols)
            result = tl.where(value == minimum, scaled_min_grad, 0.0) + tl.where(
                value == maximum, scaled_max_grad, 0.0
            )
            result = tl.where(bad_group, float("nan"), result)
            tl.store(grad_input + cols, result)


@libentry()
@triton.jit
def aminmax_backward_kernel(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    grad_input,
    M,
    N: tl.constexpr,
    BATCH_SHAPES: tl.constexpr,
    BATCH_INPUT_STRIDES: tl.constexpr,
    BATCH_MIN_RESULT_STRIDES: tl.constexpr,
    BATCH_MAX_RESULT_STRIDES: tl.constexpr,
    BATCH_MIN_GRAD_STRIDES: tl.constexpr,
    BATCH_MAX_GRAD_STRIDES: tl.constexpr,
    BATCH_OUTPUT_STRIDES: tl.constexpr,
    REDUCE_SHAPES: tl.constexpr,
    REDUCE_INPUT_STRIDES: tl.constexpr,
    REDUCE_OUTPUT_STRIDES: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = ext.program_id(0)
    input_base = _logical_offset(row, BATCH_SHAPES, BATCH_INPUT_STRIDES)
    min_result_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MIN_RESULT_STRIDES)
    max_result_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MAX_RESULT_STRIDES)
    min_grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MIN_GRAD_STRIDES)
    max_grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MAX_GRAD_STRIDES)
    output_base = _logical_offset(row, BATCH_SHAPES, BATCH_OUTPUT_STRIDES)
    # The launch grid is exactly (M,), so the row always maps to a valid batch
    # entry and the scalar loads need no mask.
    minimum = tl.load(min_output + min_result_offset)
    maximum = tl.load(max_output + max_result_offset)

    min_count = tl.zeros((), dtype=tl.int32)
    max_count = tl.zeros((), dtype=tl.int32)
    nan_count = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_N):
        reduced = start + tl.arange(0, BLOCK_N)
        mask = reduced < N
        input_offset = input_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
        )
        value = tl.load(inp + input_offset, mask=mask)
        min_count += tl.sum(((value == minimum) & mask).to(tl.int32), axis=0)
        max_count += tl.sum(((value == maximum) & mask).to(tl.int32), axis=0)
        nan_count += tl.sum(((value != value) & mask).to(tl.int32), axis=0)

    # A NaN anywhere in the reduced group taints both gradients, matching the
    # native amin/amax derivative.
    nan_group = nan_count > 0
    min_count = tl.where(nan_group, 0, min_count)
    max_count = tl.where(nan_group, 0, max_count)
    min_grad = tl.load(grad_min + min_grad_offset).to(tl.float32)
    max_grad = tl.load(grad_max + max_grad_offset).to(tl.float32)
    scaled_min_grad = min_grad * (1.0 / min_count.to(tl.float32))
    scaled_max_grad = max_grad * (1.0 / max_count.to(tl.float32))
    bad_group = (min_count == 0) | (max_count == 0)

    for start in range(0, N, BLOCK_N):
        reduced = start + tl.arange(0, BLOCK_N)
        mask = reduced < N
        input_offset = input_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
        )
        output_offset = output_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_OUTPUT_STRIDES
        )
        value = tl.load(inp + input_offset, mask=mask)
        min_result = tl.where(value == minimum, scaled_min_grad, 0.0)
        max_result = tl.where(value == maximum, scaled_max_grad, 0.0)
        result = min_result + max_result
        result = tl.where(bad_group, float("nan"), result)
        tl.store(grad_input + output_offset, result, mask=mask)


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def _pick_tiles(M, N):
    # BLOCK_M: 32 rows is the measured sweet spot for multi-row tiles; a
    # single-row launch keeps the whole reduction lane in one program.
    if M >= 32 and M % 32 == 0:
        block_m = 32
    elif M >= 8:
        block_m = 8
    elif M >= 2:
        block_m = max(1, min(8, triton.next_power_of_2(M)))
    else:
        block_m = 1
    power_n = triton.next_power_of_2(N)
    # Keep BLOCK_M * BLOCK_N within the measured 8192-lane budget while
    # allowing a single row to use a wide tile. Narrow masked tiles are
    # unstable on this XPU: under 32 lanes the three-counter loop miscompiles,
    # and the [BLOCK_M=8, BLOCK_N=32] masked tile intermittently raises an
    # unspecified launch failure (error 719). Keeping at least 64 lanes avoids
    # both; [1, 64], [8, 64] and [32, 64] masked tiles each ran 1000 launches
    # without a fault.
    block_n = min(max(power_n, 64), max(_MAX_BLOCK_N, 8192 // block_m), 4096)
    if N % block_n != 0 and block_m > 8:
        # The masked path is fastest at 8 rows on this XPU.
        block_m = 8
        block_n = min(max(power_n, 64), max(_MAX_BLOCK_N, 8192 // block_m), 4096)
    need_mask = (M % block_m != 0) or (N % block_n != 0)
    return block_m, block_n, need_mask


def _launch_2d(
    grad_min,
    grad_max,
    inp,
    min_flat,
    max_flat,
    grad_input,
    M,
    N,
    block_m,
    block_n,
    need_mask,
    device,
):
    with torch_device_fn.device(device):
        aminmax_backward_2d[(triton.cdiv(M, block_m),)](
            grad_min,
            grad_max,
            inp,
            min_flat,
            max_flat,
            grad_input,
            M,
            N=N,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            NEED_MASK=need_mask,
            num_warps=4,
        )


def _fast_2d(grad_min, grad_max, inp, min_output, max_output, M, N):
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    min_flat = min_output.reshape(-1)
    max_flat = max_output.reshape(-1)
    gm_flat = grad_min.reshape(-1)
    gx_flat = grad_max.reshape(-1)
    block_m, block_n, need_mask = _pick_tiles(M, N)
    _launch_2d(
        gm_flat,
        gx_flat,
        inp,
        min_flat,
        max_flat,
        grad_input,
        M,
        N,
        block_m,
        block_n,
        need_mask,
        inp.device,
    )
    return grad_input


def _fast_last_axis(grad_min, grad_max, inp, min_output, max_output, M, N):
    """Contiguous rows of length N: no layout changes needed."""
    return _fast_2d(grad_min, grad_max, inp, min_output, max_output, M, N)


def _fast_middle_axis(grad_min, grad_max, inp, min_output, max_output, axis, M, N):
    """Reduce a middle axis of a contiguous tensor through a permuted copy.

    Rows along the reduced axis are strided by the trailing extent, which this
    XPU handles with gather loads. Materializing the (batch..., reduce) layout
    once turns both passes into the vectorized tile kernel; the gradient is
    copied back into the caller's contiguous layout.
    """
    ndim = inp.ndim
    order = [i for i in range(ndim) if i != axis] + [axis]
    view = inp.permute(order)
    src = torch.empty(view.shape, dtype=inp.dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        copy_(src, view)
    grad_src = torch.empty(src.shape, dtype=inp.dtype, device=inp.device)
    min_flat = min_output.reshape(-1)
    max_flat = max_output.reshape(-1)
    gm_flat = grad_min.reshape(-1)
    gx_flat = grad_max.reshape(-1)
    block_m, block_n, need_mask = _pick_tiles(M, N)
    _launch_2d(
        gm_flat,
        gx_flat,
        src,
        min_flat,
        max_flat,
        grad_src,
        M,
        N,
        block_m,
        block_n,
        need_mask,
        inp.device,
    )
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    inv = [order.index(i) for i in range(ndim)]
    with torch_device_fn.device(inp.device):
        copy_(grad_input, grad_src.permute(inv))
    return grad_input


def _strided_fallback(
    grad_min, grad_max, inp, min_output, max_output, reduce_dims, keepdim
):
    ndim = inp.ndim
    batch_dims = tuple(axis for axis in range(ndim) if axis not in reduce_dims)
    batch_shapes = tuple(inp.shape[axis] for axis in batch_dims)
    reduce_shapes = tuple(inp.shape[axis] for axis in reduce_dims)
    contiguous_strides = _contiguous_strides(inp.shape)
    batch_input_strides = tuple(inp.stride(axis) for axis in batch_dims)
    reduce_input_strides = tuple(inp.stride(axis) for axis in reduce_dims)
    batch_output_strides = tuple(contiguous_strides[axis] for axis in batch_dims)
    reduce_output_strides = tuple(contiguous_strides[axis] for axis in reduce_dims)
    if keepdim:
        batch_min_result_strides = tuple(min_output.stride(axis) for axis in batch_dims)
        batch_max_result_strides = tuple(max_output.stride(axis) for axis in batch_dims)
        batch_min_grad_strides = tuple(grad_min.stride(axis) for axis in batch_dims)
        batch_max_grad_strides = tuple(grad_max.stride(axis) for axis in batch_dims)
    else:
        # The squeezed outputs keep the batch axes in their original order.
        reduced_rank = range(len(batch_dims))
        batch_min_result_strides = tuple(
            min_output.stride(axis) for axis in reduced_rank
        )
        batch_max_result_strides = tuple(
            max_output.stride(axis) for axis in reduced_rank
        )
        batch_min_grad_strides = tuple(grad_min.stride(axis) for axis in reduced_rank)
        batch_max_grad_strides = tuple(grad_max.stride(axis) for axis in reduced_rank)

    M = math.prod(batch_shapes)
    N = math.prod(reduce_shapes)
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    block_n = min(512, triton.next_power_of_2(N))
    with torch_device_fn.device(inp.device):
        aminmax_backward_kernel[(M,)](
            grad_min,
            grad_max,
            inp,
            min_output,
            max_output,
            grad_input,
            M,
            N=N,
            BATCH_SHAPES=batch_shapes,
            BATCH_INPUT_STRIDES=batch_input_strides,
            BATCH_MIN_RESULT_STRIDES=batch_min_result_strides,
            BATCH_MAX_RESULT_STRIDES=batch_max_result_strides,
            BATCH_MIN_GRAD_STRIDES=batch_min_grad_strides,
            BATCH_MAX_GRAD_STRIDES=batch_max_grad_strides,
            BATCH_OUTPUT_STRIDES=batch_output_strides,
            REDUCE_SHAPES=reduce_shapes,
            REDUCE_INPUT_STRIDES=reduce_input_strides,
            REDUCE_OUTPUT_STRIDES=reduce_output_strides,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return grad_input


def aminmax_backward(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    dim=None,
    keepdim=False,
):
    """Fuse the tie-aware amin and amax input gradients into one launch."""
    logger.debug("GEMS_KUNLUNXIN AMINMAX_BACKWARD")
    ndim = inp.ndim
    if dim is None:
        reduce_dims = tuple(range(ndim))
    elif isinstance(dim, int):
        reduce_dims = (dim % ndim,)
    else:
        reduce_dims = tuple(axis % ndim for axis in dim)

    batch_dims = tuple(axis for axis in range(ndim) if axis not in reduce_dims)
    batch_shapes = tuple(inp.shape[axis] for axis in batch_dims)
    reduce_shapes = tuple(inp.shape[axis] for axis in reduce_dims)
    M = math.prod(batch_shapes)
    N = math.prod(reduce_shapes)

    # The tiled paths assume unit-stride gradients, including after flattening.
    if (
        inp.is_contiguous()
        and ndim > 0
        and grad_min.is_contiguous()
        and grad_max.is_contiguous()
    ):
        if len(reduce_dims) == ndim:
            # Whole-tensor reduction: one batch row over the flat buffer.
            return _fast_last_axis(
                grad_min, grad_max, inp, min_output, max_output, M, N
            )
        if len(reduce_dims) == 1:
            axis = reduce_dims[0]
            if axis == ndim - 1:
                return _fast_last_axis(
                    grad_min, grad_max, inp, min_output, max_output, M, N
                )
            if N >= 16 and M * N >= 512:
                return _fast_middle_axis(
                    grad_min, grad_max, inp, min_output, max_output, axis, M, N
                )
    return _strided_fallback(
        grad_min, grad_max, inp, min_output, max_output, reduce_dims, keepdim
    )
