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

# MODE specializes one shared kernel per layout; host picks the mode and grid.
_MODE_GENERIC = 0
_MODE_ROW = 1
_MODE_STRIDED = 2
_MODE_FULL_COUNT = 3
_MODE_FULL_WRITE = 4
_MODE_ROW_SINGLE = 5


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
    scratch_cnt,
    scratch_nan,
    M,
    N,
    I,
    K,
    J,
    num_jt,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_G: tl.constexpr,
    G: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_J: tl.constexpr,
    BATCH_SHAPES: tl.constexpr,
    BATCH_INPUT_STRIDES: tl.constexpr,
    BATCH_RESULT_STRIDES: tl.constexpr,
    BATCH_GRAD_STRIDES: tl.constexpr,
    BATCH_OUTPUT_STRIDES: tl.constexpr,
    REDUCE_SHAPES: tl.constexpr,
    REDUCE_INPUT_STRIDES: tl.constexpr,
    REDUCE_OUTPUT_STRIDES: tl.constexpr,
):
    if MODE == 0:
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
            result = tl.where(count == 0, float("nan"), result)
            tl.store(grad_input + output_offset, result, mask=mask)

    elif MODE == 1:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        num_g = tl.cdiv(M, BLOCK_M)
        for g in range(pid, num_g, nprog):
            rows = g * BLOCK_M + tl.arange(0, BLOCK_M)
            row_mask = rows < M
            base = rows * N
            if EVEN_M:
                maximum = tl.load(output + rows)[:, None]
            else:
                maximum = tl.load(output + rows, mask=row_mask, other=0.0)[:, None]
            count = tl.zeros([BLOCK_M], dtype=tl.int32)
            for off in range(0, N, BLOCK_N):
                cols = off + tl.arange(0, BLOCK_N)[None, :]
                if EVEN_M and EVEN_N:
                    value = tl.load(inp + base[:, None] + cols)
                    count += tl.sum((value == maximum).to(tl.int32), axis=1)
                else:
                    col_mask = cols < N
                    mask = row_mask[:, None] & col_mask
                    value = tl.load(inp + base[:, None] + cols, mask=mask, other=0.0)
                    count += tl.sum(
                        ((value == maximum) & col_mask).to(tl.int32), axis=1
                    )
            if EVEN_M:
                grad = tl.load(grad_output + rows).to(tl.float32)
            else:
                grad = tl.load(grad_output + rows, mask=row_mask, other=0.0).to(
                    tl.float32
                )
            scale = grad / count.to(tl.float32)
            scale = tl.where(count == 0, float("nan"), scale)
            for off in range(0, N, BLOCK_N):
                cols = off + tl.arange(0, BLOCK_N)[None, :]
                if EVEN_M and EVEN_N:
                    value = tl.load(inp + base[:, None] + cols)
                    result = tl.where(value == maximum, scale[:, None], 0.0)
                    result = tl.where(count[:, None] == 0, float("nan"), result)
                    tl.store(grad_input + base[:, None] + cols, result)
                else:
                    col_mask = cols < N
                    mask = row_mask[:, None] & col_mask
                    value = tl.load(inp + base[:, None] + cols, mask=mask, other=0.0)
                    result = tl.where(value == maximum, scale[:, None], 0.0)
                    result = tl.where(count[:, None] == 0, float("nan"), result)
                    tl.store(grad_input + base[:, None] + cols, result, mask=mask)

    elif MODE == 2:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        total = I * num_jt
        for task in range(pid, total, nprog):
            i = task // num_jt
            jt = task % num_jt
            cols = jt * BLOCK_J + tl.arange(0, BLOCK_J)
            col_mask = cols < J
            jbase = i * J
            base = i * (K * J)
            if EVEN_J:
                maximum = tl.load(output + jbase + cols)
            else:
                maximum = tl.load(output + jbase + cols, mask=col_mask, other=0.0)
            count = tl.zeros([BLOCK_J], dtype=tl.int32)
            for off in range(0, K, BLOCK_K):
                rows = off + tl.arange(0, BLOCK_K)[:, None]
                if EVEN_K and EVEN_J:
                    value = tl.load(inp + base + rows * J + cols[None, :])
                    count += tl.sum((value == maximum[None, :]).to(tl.int32), axis=0)
                else:
                    row_mask = rows < K
                    mask = row_mask & col_mask[None, :]
                    value = tl.load(
                        inp + base + rows * J + cols[None, :], mask=mask, other=0.0
                    )
                    count += tl.sum(
                        ((value == maximum[None, :]) & col_mask[None, :]).to(tl.int32),
                        axis=0,
                    )
            if EVEN_J:
                grad = tl.load(grad_output + jbase + cols).to(tl.float32)
            else:
                grad = tl.load(grad_output + jbase + cols, mask=col_mask, other=0.0).to(
                    tl.float32
                )
            scale = grad / count.to(tl.float32)
            scale = tl.where(count == 0, float("nan"), scale)
            for off in range(0, K, BLOCK_K):
                rows = off + tl.arange(0, BLOCK_K)[:, None]
                if EVEN_K and EVEN_J:
                    value = tl.load(inp + base + rows * J + cols[None, :])
                    result = tl.where(value == maximum[None, :], scale[None, :], 0.0)
                    result = tl.where(count[None, :] == 0, float("nan"), result)
                    tl.store(grad_input + base + rows * J + cols[None, :], result)
                else:
                    row_mask = rows < K
                    mask = row_mask & col_mask[None, :]
                    value = tl.load(
                        inp + base + rows * J + cols[None, :], mask=mask, other=0.0
                    )
                    result = tl.where(value == maximum[None, :], scale[None, :], 0.0)
                    result = tl.where(count[None, :] == 0, float("nan"), result)
                    tl.store(
                        grad_input + base + rows * J + cols[None, :],
                        result,
                        mask=mask,
                    )

    elif MODE == 3:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        maximum = tl.load(output)
        eq_count = 0
        off = tl.arange(0, BLOCK_N)
        num_tiles = tl.cdiv(N, BLOCK_N)
        for t in range(pid, num_tiles, nprog):
            idx = t * BLOCK_N + off
            if EVEN_N:
                value = tl.load(inp + idx)
                eq_count += tl.sum((value == maximum).to(tl.int32))
            else:
                mask = idx < N
                value = tl.load(inp + idx, mask=mask, other=0.0)
                eq_count += tl.sum(((value == maximum) & mask).to(tl.int32))
        tl.store(scratch_cnt + pid, eq_count)

    elif MODE == 5:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        num_g = tl.cdiv(M, BLOCK_M)
        for g in range(pid, num_g, nprog):
            rows = g * BLOCK_M + tl.arange(0, BLOCK_M)
            row_mask = rows < M
            base = rows * N
            if EVEN_M:
                maximum = tl.load(output + rows)[:, None]
            else:
                maximum = tl.load(output + rows, mask=row_mask, other=0.0)[:, None]
            cols = tl.arange(0, BLOCK_N)[None, :]
            if EVEN_M and EVEN_N:
                value = tl.load(inp + base[:, None] + cols)
                count = tl.sum((value == maximum).to(tl.int32), axis=1)
            else:
                col_mask = cols < N
                mask = row_mask[:, None] & col_mask
                value = tl.load(inp + base[:, None] + cols, mask=mask, other=0.0)
                count = tl.sum(((value == maximum) & col_mask).to(tl.int32), axis=1)
            if EVEN_M:
                grad = tl.load(grad_output + rows).to(tl.float32)
            else:
                grad = tl.load(grad_output + rows, mask=row_mask, other=0.0).to(
                    tl.float32
                )
            scale = grad / count.to(tl.float32)
            scale = tl.where(count == 0, float("nan"), scale)
            result = tl.where(value == maximum, scale[:, None], 0.0)
            result = tl.where(count[:, None] == 0, float("nan"), result)
            if EVEN_M and EVEN_N:
                tl.store(grad_input + base[:, None] + cols, result)
            else:
                tl.store(grad_input + base[:, None] + cols, result, mask=mask)

    else:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        maximum = tl.load(output)
        grad = tl.load(grad_output).to(tl.float32)
        ids = tl.arange(0, BLOCK_G)
        gmask = ids < G
        count = tl.sum(tl.load(scratch_cnt + ids, mask=gmask, other=0).to(tl.int32))
        scale = grad / count.to(tl.float32)
        scale = tl.where(count == 0, float("nan"), scale)
        off = tl.arange(0, BLOCK_N)
        num_tiles = tl.cdiv(N, BLOCK_N)
        for t in range(pid, num_tiles, nprog):
            idx = t * BLOCK_N + off
            if EVEN_N:
                value = tl.load(inp + idx)
                result = tl.where(value == maximum, scale, 0.0)
                result = tl.where(count == 0, float("nan"), result)
                tl.store(grad_input + idx, result)
            else:
                mask = idx < N
                value = tl.load(inp + idx, mask=mask, other=0.0)
                result = tl.where(value == maximum, scale, 0.0)
                result = tl.where(count == 0, float("nan"), result)
                tl.store(grad_input + idx, result, mask=mask)


def _prod(seq):
    out = 1
    for v in seq:
        out *= v
    return out


def _contiguous_strides(shape):
    strides = [0] * len(shape)
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def _kernel_kwargs(**over):
    kwargs = dict(
        MODE=_MODE_GENERIC,
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_K=64,
        BLOCK_J=64,
        BLOCK_G=64,
        G=1,
        EVEN_M=False,
        EVEN_N=False,
        EVEN_K=False,
        EVEN_J=False,
        BATCH_SHAPES=(),
        BATCH_INPUT_STRIDES=(),
        BATCH_RESULT_STRIDES=(),
        BATCH_GRAD_STRIDES=(),
        BATCH_OUTPUT_STRIDES=(),
        REDUCE_SHAPES=(),
        REDUCE_INPUT_STRIDES=(),
        REDUCE_OUTPUT_STRIDES=(),
    )
    kwargs.update(over)
    return kwargs


def _launch(mode, grid, num_warps, grad_output, inp, output, grad_input, run, **over):
    kwargs = _kernel_kwargs(MODE=mode, **over)
    with torch_device_fn.device(inp.device):
        amax_backward_kernel[grid](
            grad_output,
            inp,
            output,
            grad_input,
            run["scratch_cnt"],
            run["scratch_nan"],
            run["M"],
            run["N"],
            run["I"],
            run["K"],
            run["J"],
            run["num_jt"],
            num_warps=num_warps,
            **kwargs,
        )


def _launch_rows(grad_output, inp, output, grad_input, M, N):
    esize = inp.element_size()
    n_pow2 = triton.next_power_of_2(N)
    if n_pow2 >= 2048:
        block_n = min(n_pow2, 4096)
        block_m = 8
        num_warps = 4
    else:
        if esize == 4 or inp.dtype == torch.bfloat16:
            block_n = min(n_pow2, 1024)
            lane_target = 32768
        else:
            block_n = min(n_pow2, 512)
            lane_target = 65536
        block_m = min(triton.next_power_of_2(M), lane_target // block_n, 32)
        while triton.cdiv(M, block_m) < 24 and block_m > 1:
            block_m //= 2
        num_warps = 2
    grid_size = min(triton.cdiv(M, block_m), 48)
    mode = _MODE_ROW_SINGLE if N <= block_n else _MODE_ROW
    even_m = M % block_m == 0
    even_n = N % block_n == 0
    with torch_device_fn.device(inp.device):
        amax_backward_kernel[(grid_size,)](
            grad_output,
            inp,
            output,
            grad_input,
            grad_input,
            grad_input,
            M,
            N,
            0,
            0,
            0,
            0,
            mode,
            block_m,
            block_n,
            64,
            64,
            64,
            1,
            even_m,
            even_n,
            False,
            False,
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            num_warps=num_warps,
        )


def _launch_strided(grad_output, inp, output, grad_input, I, K, J):  # noqa: E741
    esize = inp.element_size()
    acc_bytes = 4 if inp.dtype == torch.bfloat16 else esize
    max_block_j = min(triton.next_power_of_2(J), 512)
    max_block_k = min(triton.next_power_of_2(K), 128)
    block_j = max_block_j
    block_k = max_block_k
    # Narrow J tiles with a wide K tile degrade to a slow path on gcu400.
    if block_j <= 128:
        block_k = min(block_k, 64)
    while block_k > 8 and block_k * block_j * (esize + acc_bytes) > 448 * 1024:
        block_k //= 2
    # 4-byte tiles exceed the DSM budget at the widest J; halving J lets K double.
    if (
        esize == 4
        and block_j >= 512
        and block_k < max_block_k
        and max_block_k * (block_j // 2) * (esize + acc_bytes) <= 448 * 1024
    ):
        block_j //= 2
        block_k = max_block_k
    num_jt = triton.cdiv(J, block_j)
    total = I * num_jt
    grid = (min(total, 48),)
    run = dict(
        scratch_cnt=grad_input,
        scratch_nan=grad_input,
        M=0,
        N=0,
        I=I,
        K=K,
        J=J,
        num_jt=num_jt,
    )
    _launch(
        _MODE_STRIDED,
        grid,
        2,
        grad_output,
        inp,
        output,
        grad_input,
        run,
        BLOCK_K=block_k,
        BLOCK_J=block_j,
        EVEN_K=K % block_k == 0,
        EVEN_J=J % block_j == 0,
    )


_FULL_PLAN = {}


def _launch_full(grad_output, inp, output, grad_input, N):
    plan = _FULL_PLAN.get(N)
    if plan is None:
        block_n = min(32768, triton.next_power_of_2(N))
        grid_size = min(48, max(1, triton.cdiv(N, block_n)))
        block_g = triton.next_power_of_2(grid_size)
        plan = (block_n, grid_size, block_g, N % block_n == 0)
        _FULL_PLAN[N] = plan
    block_n, grid_size, block_g, even_n = plan
    scratch = torch.empty((grid_size,), dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        amax_backward_kernel[(grid_size,)](
            grad_output,
            inp,
            output,
            grad_input,
            scratch,
            scratch,
            0,
            N,
            0,
            0,
            0,
            0,
            _MODE_FULL_COUNT,
            64,
            block_n,
            64,
            64,
            64,
            1,
            False,
            even_n,
            False,
            False,
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            num_warps=1,
        )
        amax_backward_kernel[(grid_size,)](
            grad_output,
            inp,
            output,
            grad_input,
            scratch,
            scratch,
            0,
            N,
            0,
            0,
            0,
            0,
            _MODE_FULL_WRITE,
            64,
            block_n,
            64,
            64,
            block_g,
            grid_size,
            False,
            even_n,
            False,
            False,
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            (),
            num_warps=1,
        )


def _launch_generic(
    grad_output,
    inp,
    output,
    grad_input,
    dim,
    keepdim,
    reduce_dims,
    batch_dims,
    batch_shapes,
    reduce_shapes,
    contiguous_strides,
):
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
    block_n = min(512, triton.next_power_of_2(N)) if N > 0 else 1
    run = dict(
        scratch_cnt=grad_input,
        scratch_nan=grad_input,
        M=M,
        N=N,
        I=0,
        K=0,
        J=0,
        num_jt=0,
    )
    _launch(
        _MODE_GENERIC,
        (M,),
        4,
        grad_output,
        inp,
        output,
        grad_input,
        run,
        BLOCK_N=block_n,
        BATCH_SHAPES=batch_shapes,
        BATCH_INPUT_STRIDES=batch_input_strides,
        BATCH_RESULT_STRIDES=batch_result_strides,
        BATCH_GRAD_STRIDES=batch_grad_strides,
        BATCH_OUTPUT_STRIDES=batch_output_strides,
        REDUCE_SHAPES=reduce_shapes,
        REDUCE_INPUT_STRIDES=reduce_input_strides,
        REDUCE_OUTPUT_STRIDES=reduce_output_strides,
    )


def amax_backward(grad_output, inp, output, dim=None, keepdim=False):
    """Compute the tie-aware amax input gradient on GCU400."""
    logger.debug("GEMS_ENFLAME_GCU400 AMAX_BACKWARD")
    ndim = inp.ndim
    if dim is None or (not isinstance(dim, int) and len(dim) == 0):
        reduce_dims = tuple(range(ndim))
    elif isinstance(dim, int):
        reduce_dims = (dim % ndim,) if ndim > 0 else ()
    else:
        reduce_dims = tuple(axis % ndim for axis in dim) if ndim > 0 else ()

    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if inp.numel() == 0:
        return grad_input

    shape = inp.shape
    sorted_dims = sorted(set(reduce_dims))
    fast = (
        inp.is_contiguous() and output.is_contiguous() and grad_output.is_contiguous()
    )
    if (
        fast
        and sorted_dims
        and sorted_dims == list(range(sorted_dims[0], sorted_dims[-1] + 1))
    ):
        lo = sorted_dims[0]
        hi = sorted_dims[-1]
        I = _prod(shape[:lo])  # noqa: E741
        K = _prod(shape[lo : hi + 1])
        J = _prod(shape[hi + 1 :])
        groups = I * J
        if grad_output.numel() == groups and output.numel() == groups:
            if J == 1:
                if groups == 1:
                    _launch_full(grad_output, inp, output, grad_input, K)
                else:
                    _launch_rows(grad_output, inp, output, grad_input, groups, K)
            else:
                _launch_strided(grad_output, inp, output, grad_input, I, K, J)
            return grad_input

    batch_dims = tuple(axis for axis in range(ndim) if axis not in reduce_dims)
    batch_shapes = tuple(shape[axis] for axis in batch_dims)
    reduce_shapes = tuple(shape[axis] for axis in reduce_dims)
    contiguous_strides = _contiguous_strides(shape)
    _launch_generic(
        grad_output,
        inp,
        output,
        grad_input,
        dim,
        keepdim,
        reduce_dims,
        batch_dims,
        batch_shapes,
        reduce_shapes,
        contiguous_strides,
    )
    return grad_input
