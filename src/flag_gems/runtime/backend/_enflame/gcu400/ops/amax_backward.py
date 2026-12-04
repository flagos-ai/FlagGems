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

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _logical_offset(linear, shapes: tl.constexpr, strides: tl.constexpr):
    offset = linear * 0
    for axis in tl.static_range(len(shapes) - 1, -1, -1):
        coordinate = linear % shapes.value[axis]
        linear = linear // shapes.value[axis]
        offset += coordinate * strides.value[axis]
    return offset


@triton.jit
def amax_backward_kernel(
    grad_output,
    inp,
    output,
    grad_input,
    M,
    N: tl.constexpr,
    BATCH_SHAPES: tl.constexpr,
    BATCH_INPUT_STRIDES: tl.constexpr,
    BATCH_RESULT_STRIDES: tl.constexpr,
    BATCH_GRAD_STRIDES: tl.constexpr,
    BATCH_OUTPUT_STRIDES: tl.constexpr,
    REDUCE_SHAPES: tl.constexpr,
    REDUCE_INPUT_STRIDES: tl.constexpr,
    REDUCE_OUTPUT_STRIDES: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    row_mask = row < M
    input_base = _logical_offset(row, BATCH_SHAPES, BATCH_INPUT_STRIDES)
    result_offset = _logical_offset(row, BATCH_SHAPES, BATCH_RESULT_STRIDES)
    grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_GRAD_STRIDES)
    output_base = _logical_offset(row, BATCH_SHAPES, BATCH_OUTPUT_STRIDES)
    maximum = tl.load(output + result_offset, mask=row_mask)

    count = 0
    nan_count = 0
    for start in range(0, N, BLOCK_N):
        reduced = start + tl.arange(0, BLOCK_N)
        mask = row_mask & (reduced < N)
        input_offset = input_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
        )
        value = tl.load(inp + input_offset, mask=mask)
        count += tl.sum((value == maximum).to(tl.int32), axis=0)
        nan_count += tl.sum((value != value).to(tl.int32), axis=0)

    grad = tl.load(grad_output + grad_offset, mask=row_mask).to(tl.float32)
    count = tl.where(nan_count > 0, 0, count)
    scaled_grad = grad / count
    for start in range(0, N, BLOCK_N):
        reduced = start + tl.arange(0, BLOCK_N)
        mask = row_mask & (reduced < N)
        input_offset = input_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
        )
        output_offset = output_base + _logical_offset(
            reduced, REDUCE_SHAPES, REDUCE_OUTPUT_STRIDES
        )
        value = tl.load(inp + input_offset, mask=mask)
        is_maximum = value == maximum
        result = tl.where(is_maximum, scaled_grad, 0.0)
        # A NaN maximum compares unequal to every input value. PyTorch's
        # scale_grad_by_count consequently returns NaN for the whole group.
        result = tl.where(count == 0, float("nan"), result)
        tl.store(grad_input + output_offset, result, mask=mask)


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def amax_backward(grad_output, inp, output, dim=None, keepdim=False):
    """Compute the tie-aware amax input gradient in one Triton launch."""
    logger.debug("GEMS_ENFLAME AMAX_BACKWARD")
    if dim is None or (not isinstance(dim, int) and len(dim) == 0):
        reduce_dims = tuple(range(inp.ndim))
    elif isinstance(dim, int):
        reduce_dims = (dim % inp.ndim,)
    else:
        reduce_dims = tuple(axis % inp.ndim for axis in dim)

    batch_dims = tuple(axis for axis in range(inp.ndim) if axis not in reduce_dims)
    batch_shapes = tuple(inp.shape[axis] for axis in batch_dims)
    reduce_shapes = tuple(inp.shape[axis] for axis in reduce_dims)
    contiguous_strides = _contiguous_strides(inp.shape)
    batch_input_strides = tuple(inp.stride(axis) for axis in batch_dims)
    reduce_input_strides = tuple(inp.stride(axis) for axis in reduce_dims)
    batch_output_strides = tuple(contiguous_strides[axis] for axis in batch_dims)
    reduce_output_strides = tuple(contiguous_strides[axis] for axis in reduce_dims)
    if keepdim:
        batch_result_strides = tuple(output.stride(axis) for axis in batch_dims)
        batch_grad_strides = tuple(grad_output.stride(axis) for axis in batch_dims)
    else:
        batch_result_strides = tuple(
            output.stride(axis) for axis in range(len(batch_dims))
        )
        batch_grad_strides = tuple(
            grad_output.stride(axis) for axis in range(len(batch_dims))
        )

    M = math.prod(batch_shapes)
    N = math.prod(reduce_shapes)
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    # A 512-element tile keeps register pressure modest while amortizing the
    # two passes (tie count and gradient write) over each reduction group.
    block_n = min(512, triton.next_power_of_2(N))
    with torch_device_fn.device(inp.device):
        amax_backward_kernel[(M,)](
            grad_output,
            inp,
            output,
            grad_input,
            M,
            N=N,
            BATCH_SHAPES=batch_shapes,
            BATCH_INPUT_STRIDES=batch_input_strides,
            BATCH_RESULT_STRIDES=batch_result_strides,
            BATCH_GRAD_STRIDES=batch_grad_strides,
            BATCH_OUTPUT_STRIDES=batch_output_strides,
            REDUCE_SHAPES=reduce_shapes,
            REDUCE_INPUT_STRIDES=reduce_input_strides,
            REDUCE_OUTPUT_STRIDES=reduce_output_strides,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return grad_input
