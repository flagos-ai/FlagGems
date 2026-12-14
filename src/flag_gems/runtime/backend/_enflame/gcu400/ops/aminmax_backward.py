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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# A persistent 48-CTA grid saturates the GCU400 SIP topology; a per-row grid
# degrades launch-bound kernels on this backend.
_GRID_CAP = 48
# Rows whose reduction fits this many elements are handled by a single masked
# tile so the input is loaded once for both the tie count and the gradient write.
_SINGLE_TILE_CAP = 8192
_MULTI_TILE_BLOCK = 2048
# Element budget for the reduce-last row block; keeps the tile in one DMA
# transaction while amortizing per-row scalar bookkeeping.
_INNER_TILE_CAP = 32768
# Upper bound on rows per reduce-last tile so small inputs still fan out across CTAs.
_INNER_MAX_ROWS = 8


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
def aminmax_backward_kernel(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    grad_input,
    M,
    N,
    REDUCE_STRIDE,
    REDUCE_OUT_STRIDE,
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
    GRID: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    CONTIG_REDUCE: tl.constexpr,
):
    pid = tl.program_id(0)
    for row in range(pid, M, GRID):
        input_base = _logical_offset(row, BATCH_SHAPES, BATCH_INPUT_STRIDES)
        min_result_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MIN_RESULT_STRIDES)
        max_result_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MAX_RESULT_STRIDES)
        min_grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MIN_GRAD_STRIDES)
        max_grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_MAX_GRAD_STRIDES)
        output_base = _logical_offset(row, BATCH_SHAPES, BATCH_OUTPUT_STRIDES)
        minimum = tl.load(min_output + min_result_offset)
        maximum = tl.load(max_output + max_result_offset)
        min_grad = tl.load(grad_min + min_grad_offset).to(tl.float32)
        max_grad = tl.load(grad_max + max_grad_offset).to(tl.float32)

        if SINGLE_TILE:
            reduced = tl.arange(0, BLOCK_N)
            mask = reduced < N
            if CONTIG_REDUCE:
                input_offset = input_base + reduced * REDUCE_STRIDE
                output_offset = output_base + reduced * REDUCE_OUT_STRIDE
            else:
                input_offset = input_base + _logical_offset(
                    reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
                )
                output_offset = output_base + _logical_offset(
                    reduced, REDUCE_SHAPES, REDUCE_OUTPUT_STRIDES
                )
            value = tl.load(inp + input_offset, mask=mask, other=minimum)
            min_count = tl.sum((mask & (value == minimum)).to(tl.int32), axis=0)
            max_count = tl.sum((mask & (value == maximum)).to(tl.int32), axis=0)
            nan_count = tl.sum((mask & (value != value)).to(tl.int32), axis=0)
            min_count = tl.where(nan_count > 0, 0, min_count)
            max_count = tl.where(nan_count > 0, 0, max_count)
            scaled_min_grad = min_grad / min_count
            scaled_max_grad = max_grad / max_count
            min_result = tl.where(value == minimum, scaled_min_grad, 0.0)
            max_result = tl.where(value == maximum, scaled_max_grad, 0.0)
            # Both native reductions propagate NaN gradients to their whole group.
            min_result = tl.where(min_count == 0, float("nan"), min_result)
            max_result = tl.where(max_count == 0, float("nan"), max_result)
            tl.store(grad_input + output_offset, min_result + max_result, mask=mask)
        else:
            min_count = 0
            max_count = 0
            nan_count = 0
            for start in range(0, N, BLOCK_N):
                reduced = start + tl.arange(0, BLOCK_N)
                mask = reduced < N
                input_offset = input_base + _logical_offset(
                    reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
                )
                value = tl.load(inp + input_offset, mask=mask, other=minimum)
                min_count += tl.sum((mask & (value == minimum)).to(tl.int32), axis=0)
                max_count += tl.sum((mask & (value == maximum)).to(tl.int32), axis=0)
                nan_count += tl.sum((mask & (value != value)).to(tl.int32), axis=0)
            min_count = tl.where(nan_count > 0, 0, min_count)
            max_count = tl.where(nan_count > 0, 0, max_count)
            scaled_min_grad = min_grad / min_count
            scaled_max_grad = max_grad / max_count
            for start in range(0, N, BLOCK_N):
                reduced = start + tl.arange(0, BLOCK_N)
                mask = reduced < N
                input_offset = input_base + _logical_offset(
                    reduced, REDUCE_SHAPES, REDUCE_INPUT_STRIDES
                )
                output_offset = output_base + _logical_offset(
                    reduced, REDUCE_SHAPES, REDUCE_OUTPUT_STRIDES
                )
                value = tl.load(inp + input_offset, mask=mask, other=minimum)
                min_result = tl.where(value == minimum, scaled_min_grad, 0.0)
                max_result = tl.where(value == maximum, scaled_max_grad, 0.0)
                min_result = tl.where(min_count == 0, float("nan"), min_result)
                max_result = tl.where(max_count == 0, float("nan"), max_result)
                tl.store(grad_input + output_offset, min_result + max_result, mask=mask)


@libentry()
@triton.jit
def aminmax_backward_inner_kernel(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    grad_input,
    M,
    N,
    BATCH_SHAPES: tl.constexpr,
    BATCH_INPUT_STRIDES: tl.constexpr,
    BATCH_MIN_RESULT_STRIDES: tl.constexpr,
    BATCH_MAX_RESULT_STRIDES: tl.constexpr,
    BATCH_MIN_GRAD_STRIDES: tl.constexpr,
    BATCH_MAX_GRAD_STRIDES: tl.constexpr,
    BATCH_OUTPUT_STRIDES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRID: tl.constexpr,
    SIMPLE_FLAT: tl.constexpr,
):
    # Reduce-last-dim fast path: contiguous rows are loaded as one [BLOCK_M,
    # BLOCK_N] tile so scalar row bookkeeping is amortized and the reduction
    # runs as a per-row axis=1 sum.
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    num_tiles = tl.cdiv(M, BLOCK_M)
    for tile in range(pid, num_tiles, GRID):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        if SIMPLE_FLAT:
            # Contiguous reduce-last input: a flat row index maps directly to
            # stride*row offsets, so skip the per-row modulo/divide decomposition.
            input_base = rows * N
            min_off = rows
            max_off = rows
            ming_off = rows
            maxg_off = rows
            out_base = rows * N
        else:
            input_base = _logical_offset(rows, BATCH_SHAPES, BATCH_INPUT_STRIDES)
            min_off = _logical_offset(rows, BATCH_SHAPES, BATCH_MIN_RESULT_STRIDES)
            max_off = _logical_offset(rows, BATCH_SHAPES, BATCH_MAX_RESULT_STRIDES)
            ming_off = _logical_offset(rows, BATCH_SHAPES, BATCH_MIN_GRAD_STRIDES)
            maxg_off = _logical_offset(rows, BATCH_SHAPES, BATCH_MAX_GRAD_STRIDES)
            out_base = _logical_offset(rows, BATCH_SHAPES, BATCH_OUTPUT_STRIDES)
        minimum = tl.load(min_output + min_off, mask=row_mask)
        maximum = tl.load(max_output + max_off, mask=row_mask)
        min_grad = tl.load(grad_min + ming_off, mask=row_mask).to(tl.float32)
        max_grad = tl.load(grad_max + maxg_off, mask=row_mask).to(tl.float32)
        mask2d = row_mask[:, None] & col_mask[None, :]
        value = tl.load(
            inp + input_base[:, None] + cols[None, :],
            mask=mask2d,
            other=minimum[:, None],
        )
        min_count = tl.sum((mask2d & (value == minimum[:, None])).to(tl.int32), axis=1)
        max_count = tl.sum((mask2d & (value == maximum[:, None])).to(tl.int32), axis=1)
        nan_count = tl.sum((mask2d & (value != value)).to(tl.int32), axis=1)
        min_count = tl.where(nan_count > 0, 0, min_count)
        max_count = tl.where(nan_count > 0, 0, max_count)
        scaled_min_grad = min_grad / min_count
        scaled_max_grad = max_grad / max_count
        min_result = tl.where(value == minimum[:, None], scaled_min_grad[:, None], 0.0)
        max_result = tl.where(value == maximum[:, None], scaled_max_grad[:, None], 0.0)
        min_result = tl.where(min_count[:, None] == 0, float("nan"), min_result)
        max_result = tl.where(max_count[:, None] == 0, float("nan"), max_result)
        tl.store(
            grad_input + out_base[:, None] + cols[None, :],
            min_result + max_result,
            mask=mask2d,
        )


@libentry()
@triton.jit
def aminmax_backward_allreduce_count_kernel(
    inp,
    min_output,
    max_output,
    partial_counts,
    N,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    # Whole-tensor reduction: the tie counts are global, so one kernel gathers
    # per-CTA partial counts and a second kernel finalizes and writes, letting
    # every CTA work instead of a single serial program over N.
    pid = tl.program_id(0)
    minimum = tl.load(min_output)
    maximum = tl.load(max_output)
    min_count = 0
    max_count = 0
    nan_count = 0
    for start in range(pid * BLOCK, N, GRID * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        value = tl.load(inp + offs, mask=mask, other=minimum)
        min_count += tl.sum((mask & (value == minimum)).to(tl.int32), axis=0)
        max_count += tl.sum((mask & (value == maximum)).to(tl.int32), axis=0)
        nan_count += tl.sum((mask & (value != value)).to(tl.int32), axis=0)
    tl.store(partial_counts + pid * 3 + 0, min_count)
    tl.store(partial_counts + pid * 3 + 1, max_count)
    tl.store(partial_counts + pid * 3 + 2, nan_count)


@libentry()
@triton.jit
def aminmax_backward_allreduce_write_kernel(
    inp,
    grad_min,
    grad_max,
    min_output,
    max_output,
    grad_input,
    partial_counts,
    N,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    minimum = tl.load(min_output)
    maximum = tl.load(max_output)
    min_count = 0
    max_count = 0
    nan_count = 0
    for partial in range(0, GRID):
        min_count += tl.load(partial_counts + partial * 3 + 0)
        max_count += tl.load(partial_counts + partial * 3 + 1)
        nan_count += tl.load(partial_counts + partial * 3 + 2)
    min_count = tl.where(nan_count > 0, 0, min_count)
    max_count = tl.where(nan_count > 0, 0, max_count)
    min_grad = tl.load(grad_min).to(tl.float32)
    max_grad = tl.load(grad_max).to(tl.float32)
    scaled_min_grad = min_grad / min_count
    scaled_max_grad = max_grad / max_count
    for start in range(pid * BLOCK, N, GRID * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        value = tl.load(inp + offs, mask=mask, other=minimum)
        min_result = tl.where(value == minimum, scaled_min_grad, 0.0)
        max_result = tl.where(value == maximum, scaled_max_grad, 0.0)
        min_result = tl.where(min_count == 0, float("nan"), min_result)
        max_result = tl.where(max_count == 0, float("nan"), max_result)
        tl.store(grad_input + offs, min_result + max_result, mask=mask)


@libentry()
@triton.jit
def aminmax_backward_mid_kernel(
    grad_min,
    grad_max,
    inp,
    min_output,
    max_output,
    grad_input,
    OUTER,
    J,
    INNER,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GRID: tl.constexpr,
):
    # Reduce-middle fast path: each (j, k) plane is row-major [J, INNER], so
    # [BLOCK_J, BLOCK_K] sub-tiles reduce down the j axis in one step.
    pid = tl.program_id(0)
    num_k = tl.cdiv(INNER, BLOCK_K)
    total = OUTER * num_k
    j_off = tl.arange(0, BLOCK_J)
    k_off = tl.arange(0, BLOCK_K)
    for work in range(pid, total, GRID):
        outer_idx = work // num_k
        k_tile = work % num_k
        k_offs = k_tile * BLOCK_K + k_off
        k_mask = k_offs < INNER
        base = outer_idx * (J * INNER)
        batch_off = outer_idx * INNER + k_offs
        minimum = tl.load(min_output + batch_off, mask=k_mask)
        maximum = tl.load(max_output + batch_off, mask=k_mask)
        min_grad = tl.load(grad_min + batch_off, mask=k_mask).to(tl.float32)
        max_grad = tl.load(grad_max + batch_off, mask=k_mask).to(tl.float32)
        min_count = tl.zeros((BLOCK_K,), dtype=tl.int32)
        max_count = tl.zeros((BLOCK_K,), dtype=tl.int32)
        nan_count = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for j0 in range(0, J, BLOCK_J):
            j_offs = j0 + j_off
            j_mask = j_offs < J
            m2d = j_mask[:, None] & k_mask[None, :]
            offs2d = base + j_offs[:, None] * INNER + k_offs[None, :]
            value = tl.load(inp + offs2d, mask=m2d, other=minimum[None, :])
            min_count += tl.sum(
                (m2d & (value == minimum[None, :])).to(tl.int32), axis=0
            )
            max_count += tl.sum(
                (m2d & (value == maximum[None, :])).to(tl.int32), axis=0
            )
            nan_count += tl.sum((m2d & (value != value)).to(tl.int32), axis=0)
        min_count = tl.where(nan_count > 0, 0, min_count)
        max_count = tl.where(nan_count > 0, 0, max_count)
        scaled_min_grad = min_grad / min_count
        scaled_max_grad = max_grad / max_count
        for j0 in range(0, J, BLOCK_J):
            j_offs = j0 + j_off
            j_mask = j_offs < J
            m2d = j_mask[:, None] & k_mask[None, :]
            offs2d = base + j_offs[:, None] * INNER + k_offs[None, :]
            value = tl.load(inp + offs2d, mask=m2d, other=minimum[None, :])
            min_result = tl.where(
                value == minimum[None, :], scaled_min_grad[None, :], 0.0
            )
            max_result = tl.where(
                value == maximum[None, :], scaled_max_grad[None, :], 0.0
            )
            min_result = tl.where(min_count[None, :] == 0, float("nan"), min_result)
            max_result = tl.where(max_count[None, :] == 0, float("nan"), max_result)
            tl.store(
                grad_input + offs2d,
                min_result + max_result,
                mask=m2d,
            )


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def _pointwise_contiguous(values):
    return all(value.is_contiguous() for value in values)


def _allreduce_fast_path(grad_min, grad_max, inp, min_output, max_output, grad_input):
    n_elements = inp.numel()
    block = 8192
    grid = max(1, min(_GRID_CAP, triton.cdiv(n_elements, block)))
    partial_counts = torch.empty(3 * grid, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        aminmax_backward_allreduce_count_kernel[(grid,)](
            inp,
            min_output,
            max_output,
            partial_counts,
            n_elements,
            BLOCK=block,
            GRID=grid,
            num_warps=4,
        )
        aminmax_backward_allreduce_write_kernel[(grid,)](
            inp,
            grad_min,
            grad_max,
            min_output,
            max_output,
            grad_input,
            partial_counts,
            n_elements,
            BLOCK=block,
            GRID=grid,
            num_warps=4,
        )


def _reduce_middle_fast_path(
    grad_min, grad_max, inp, min_output, max_output, grad_input, reduce_axis
):
    outer = math.prod(inp.shape[:reduce_axis])
    reduce_size = inp.shape[reduce_axis]
    inner = math.prod(inp.shape[reduce_axis + 1 :])
    block_k = min(1024, triton.next_power_of_2(inner))
    # 32-bit elements favor a shorter j tile; 16-bit elements keep the wider tile.
    block_j = min(
        16 if inp.element_size() >= 4 else 32, triton.next_power_of_2(reduce_size)
    )
    num_k = triton.cdiv(inner, block_k)
    grid = max(1, min(_GRID_CAP, outer * num_k))
    with torch_device_fn.device(inp.device):
        aminmax_backward_mid_kernel[(grid,)](
            grad_min,
            grad_max,
            inp,
            min_output,
            max_output,
            grad_input,
            outer,
            reduce_size,
            inner,
            BLOCK_J=block_j,
            BLOCK_K=block_k,
            GRID=grid,
            num_warps=4,
        )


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
    logger.debug("GEMS_ENFLAME_GCU400 AMINMAX_BACKWARD")
    if dim is None:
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
        batch_min_result_strides = tuple(min_output.stride(axis) for axis in batch_dims)
        batch_max_result_strides = tuple(max_output.stride(axis) for axis in batch_dims)
        batch_min_grad_strides = tuple(grad_min.stride(axis) for axis in batch_dims)
        batch_max_grad_strides = tuple(grad_max.stride(axis) for axis in batch_dims)
    else:
        reduced_rank = range(len(batch_dims))
        batch_min_result_strides = tuple(
            min_output.stride(axis) for axis in reduced_rank
        )
        batch_max_result_strides = tuple(
            max_output.stride(axis) for axis in range(len(batch_dims))
        )
        batch_min_grad_strides = tuple(
            grad_min.stride(axis) for axis in range(len(batch_dims))
        )
        batch_max_grad_strides = tuple(
            grad_max.stride(axis) for axis in range(len(batch_dims))
        )

    M = math.prod(batch_shapes)
    N = math.prod(reduce_shapes)
    contig_reduce = len(reduce_shapes) == 1
    if contig_reduce:
        reduce_stride = reduce_input_strides[0]
        reduce_out_stride = reduce_output_strides[0]
    else:
        reduce_stride = 0
        reduce_out_stride = 0
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)

    scalar_contiguous = _pointwise_contiguous(
        (min_output, max_output, grad_min, grad_max)
    )

    if (
        len(reduce_dims) == inp.ndim
        and inp.is_contiguous()
        and scalar_contiguous
        and inp.numel() > _SINGLE_TILE_CAP
    ):
        _allreduce_fast_path(
            grad_min, grad_max, inp, min_output, max_output, grad_input
        )
        return grad_input

    if (
        len(reduce_dims) == 1
        and inp.is_contiguous()
        and scalar_contiguous
        and reduce_dims[0] < inp.ndim - 1
        and math.prod(inp.shape[reduce_dims[0] + 1 :]) > 1
    ):
        _reduce_middle_fast_path(
            grad_min,
            grad_max,
            inp,
            min_output,
            max_output,
            grad_input,
            reduce_dims[0],
        )
        return grad_input

    if N <= _SINGLE_TILE_CAP:
        block_n = triton.next_power_of_2(N)
        single_tile = True
    else:
        block_n = _MULTI_TILE_BLOCK
        single_tile = False
    grid_size = max(1, min(_GRID_CAP, M))
    inner_last = (
        len(reduce_dims) == 1
        and inp.is_contiguous()
        and reduce_dims[0] == inp.ndim - 1
        and N <= _SINGLE_TILE_CAP
    )
    if inner_last:
        block_n = triton.next_power_of_2(N)
        block_m = max(1, _INNER_TILE_CAP // block_n)
        block_m = min(block_m, triton.next_power_of_2(M))
        # Cap rows per tile so a narrow reduce axis still splits into enough
        # CTAs to hide launch latency instead of running as one oversized tile.
        block_m = min(block_m, _INNER_MAX_ROWS)
        num_tiles = (M + block_m - 1) // block_m
        inner_grid = max(1, min(_GRID_CAP, num_tiles))
        with torch_device_fn.device(inp.device):
            aminmax_backward_inner_kernel[(inner_grid,)](
                grad_min,
                grad_max,
                inp,
                min_output,
                max_output,
                grad_input,
                M,
                N,
                BATCH_SHAPES=batch_shapes,
                BATCH_INPUT_STRIDES=batch_input_strides,
                BATCH_MIN_RESULT_STRIDES=batch_min_result_strides,
                BATCH_MAX_RESULT_STRIDES=batch_max_result_strides,
                BATCH_MIN_GRAD_STRIDES=batch_min_grad_strides,
                BATCH_MAX_GRAD_STRIDES=batch_max_grad_strides,
                BATCH_OUTPUT_STRIDES=batch_output_strides,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                GRID=inner_grid,
                SIMPLE_FLAT=True,
                num_warps=4,
            )
        return grad_input
    with torch_device_fn.device(inp.device):
        aminmax_backward_kernel[(grid_size,)](
            grad_min,
            grad_max,
            inp,
            min_output,
            max_output,
            grad_input,
            M,
            N,
            reduce_stride,
            reduce_out_stride,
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
            GRID=grid_size,
            SINGLE_TILE=single_tile,
            CONTIG_REDUCE=contig_reduce,
            num_warps=4,
        )
    return grad_input


class AminmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        from flag_gems.ops.aminmax import _aminmax_impl

        min_output, max_output = _aminmax_impl(inp, dim=dim, keepdim=keepdim)
        ctx.save_for_backward(inp, min_output, max_output)
        ctx.dim = dim
        ctx.keepdim = keepdim
        return min_output, max_output

    @staticmethod
    def backward(ctx, grad_min, grad_max):
        inp, min_output, max_output = ctx.saved_tensors
        return (
            aminmax_backward(
                grad_min,
                grad_max,
                inp,
                min_output,
                max_output,
                ctx.dim,
                ctx.keepdim,
            ),
            None,
            None,
        )


def aminmax(inp, dim=None, keepdim=False, *, out=None):
    # The shared forward autograd Function calls the shared aminmax_backward
    # directly, so the backend override is only reached if this entry point owns
    # the autograd graph; reuse the shared Triton forward for the reduction.
    logger.debug("GEMS_ENFLAME_GCU400 AMINMAX")
    if out is None and torch.is_grad_enabled() and inp.requires_grad:
        return AminmaxFunction.apply(inp, dim, keepdim)
    from flag_gems.ops.aminmax import _aminmax_impl

    return _aminmax_impl(inp, dim=dim, keepdim=keepdim, out=out)
