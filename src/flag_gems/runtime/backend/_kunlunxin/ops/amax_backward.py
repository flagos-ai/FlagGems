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

from flag_gems.ops.amax import _contiguous_strides, _logical_offset
from flag_gems.ops.amax import amax_backward as _generic_amax_backward
from flag_gems.runtime import torch_device_fn

from .copy import copy_

logger = logging.getLogger(__name__)

# P800 tile limits: a [BLOCK_M, BLOCK_N] reduction row tile compiles with
# BLOCK_M=32/64 and BLOCK_N<=1024. A one-program-per-row (1-D) reduction is
# 10-100x slower here because tl.max along axis 0 of a 1-D tile serializes.
_BLOCK_M = 32
_BLOCK_N_MAX = 1024


@triton.jit
def amax_backward_kernel_2d(
    grad_output,
    inp,
    output,
    grad_input,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Single-pass tie-aware amax backward over a contiguous [M, N] view.

    One load and one store of the reduction row: the tie count is reduced
    in-register from the same tile that is written back. Lanes outside the
    valid range are excluded from the count (undefined masked values would
    otherwise inflate it) and their stores are masked off. NEED_MASK=False
    is used when M and N both divide by the block sizes.
    """
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    base = rows * N
    # Pack the tie count and a NaN flag into one int32 so a single reduction
    # serves both. N <= 1024 (the fast-path limit) keeps the fields disjoint.
    # The NaN flag is needed because this XPU's max ignores NaN: the saved
    # output may be the finite maximum while PyTorch's amax propagates NaN,
    # in which case the whole group's gradient must be NaN.
    if NEED_MASK:
        row_mask = rows < M
        maximum = tl.load(output + rows, mask=row_mask)
        grad = tl.load(grad_output + rows, mask=row_mask).to(tl.float32)
        mask = row_mask & (cols < N)
        value = tl.load(inp + base + cols, mask=mask)
        packed_lane = (value == maximum).to(tl.int32) * 65536 + (value != value).to(
            tl.int32
        )
        packed = tl.sum(tl.where(mask, packed_lane, 0), axis=1)
    else:
        maximum = tl.load(output + rows)
        grad = tl.load(grad_output + rows).to(tl.float32)
        value = tl.load(inp + base + cols)
        packed_lane = (value == maximum).to(tl.int32) * 65536 + (value != value).to(
            tl.int32
        )
        packed = tl.sum(packed_lane, axis=1)
    count = packed >> 16
    nan_count = packed & 0xFFFF
    count = tl.where(nan_count > 0, 0, count)
    # count == 0 covers both the all-NaN group and a NaN maximum, matching
    # PyTorch's scale_grad_by_count.
    scaled = grad / count[:, None]
    result = tl.where(value == maximum, scaled, 0.0)
    result = tl.where(count[:, None] == 0, float("nan"), result)
    if NEED_MASK:
        tl.store(grad_input + base + cols, result, mask=mask)
    else:
        tl.store(grad_input + base + cols, result)


@triton.jit
def amax_backward_single_kernel(
    grad_output,
    inp,
    grad_input,
    M,
    BATCH_SHAPES: tl.constexpr,
    BATCH_INPUT_STRIDES: tl.constexpr,
    BATCH_GRAD_STRIDES: tl.constexpr,
    BATCH_OUTPUT_STRIDES: tl.constexpr,
):
    """XPU N == 1 fast path: no reduction, hence no tie counting.

    Every reduced axis has size 1, so the reduction contributes no offset and
    the gradient is `grad_output` broadcast back to the input layout, NaN
    preserved (PyTorch's scale_grad_by_count yields NaN for a NaN maximum).
    Keeping this branch reduction-free also avoids the XPU one-lane
    masked-reduce miscompile that zeroes the tie count.
    """
    row = tl.program_id(0)
    row_mask = row < M
    input_offset = _logical_offset(row, BATCH_SHAPES, BATCH_INPUT_STRIDES)
    grad_offset = _logical_offset(row, BATCH_SHAPES, BATCH_GRAD_STRIDES)
    output_offset = _logical_offset(row, BATCH_SHAPES, BATCH_OUTPUT_STRIDES)
    grad = tl.load(grad_output + grad_offset, mask=row_mask).to(tl.float32)
    value = tl.load(inp + input_offset, mask=row_mask)
    result = tl.where(value != value, float("nan"), grad)
    tl.store(grad_input + output_offset, result, mask=row_mask)


def _permuted_contiguous(inp, batch_dims, reduce_dims):
    """Move the reduced axes innermost and return (contiguous view, inverse order).

    The inverse order is None only for the identity permutation.
    """
    order = batch_dims + tuple(
        sorted(reduce_dims, key=lambda axis: inp.stride(axis), reverse=True)
    )
    view = inp.permute(order)
    inverse = (
        None
        if order == tuple(range(inp.ndim))
        else tuple(order.index(axis) for axis in range(inp.ndim))
    )
    if view.is_contiguous():
        return view, inverse
    src = torch.empty(view.shape, dtype=inp.dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        copy_(src, view)
    return src, inverse


def amax_backward(grad_output, inp, output, dim=None, keepdim=False):
    """Tie-aware amax input gradient.

    Fast path: a single [BLOCK_M, BLOCK_N] tile per program over a contiguous
    reduction row (the P800 1-D reduce is very slow). Single-element reduction
    groups (N == 1) use a separate reduction-free kernel. Anything the fast
    paths cannot represent (N > 1024, non-contiguous grad/output) falls back
    to the generic one-program-per-row kernel.
    """
    logger.debug("GEMS_KUNLUNXIN AMAX_BACKWARD")
    if dim is None or (not isinstance(dim, int) and len(dim) == 0):
        reduce_dims = tuple(range(inp.ndim))
    elif isinstance(dim, int):
        reduce_dims = (dim % inp.ndim,)
    else:
        reduce_dims = tuple(axis % inp.ndim for axis in dim)

    batch_dims = tuple(axis for axis in range(inp.ndim) if axis not in reduce_dims)
    N = 1
    for axis in reduce_dims:
        N *= inp.shape[axis]
    M = 1
    for axis in batch_dims:
        M *= inp.shape[axis]

    if N == 1:
        batch_shapes = tuple(inp.shape[axis] for axis in batch_dims)
        contiguous_strides = _contiguous_strides(inp.shape)
        batch_input_strides = tuple(inp.stride(axis) for axis in batch_dims)
        batch_output_strides = tuple(contiguous_strides[axis] for axis in batch_dims)
        if keepdim:
            batch_grad_strides = tuple(grad_output.stride(axis) for axis in batch_dims)
        else:
            batch_grad_strides = tuple(
                grad_output.stride(axis) for axis in range(len(batch_dims))
            )
        grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            amax_backward_single_kernel[(M,)](
                grad_output,
                inp,
                grad_input,
                M,
                BATCH_SHAPES=batch_shapes,
                BATCH_INPUT_STRIDES=batch_input_strides,
                BATCH_GRAD_STRIDES=batch_grad_strides,
                BATCH_OUTPUT_STRIDES=batch_output_strides,
                num_warps=4,
            )
        return grad_input

    fast_ok = (
        inp.ndim > 0
        and N <= _BLOCK_N_MAX
        and output.is_contiguous()
        and grad_output.is_contiguous()
        and output.numel() == M
        and grad_output.numel() == M
    )
    if not fast_ok:
        return _generic_amax_backward(
            grad_output, inp, output, dim=dim, keepdim=keepdim
        )

    src, inverse = _permuted_contiguous(inp, batch_dims, reduce_dims)
    grad_input = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if inverse is None:
        out_buf = grad_input
    else:
        out_buf = torch.empty(src.shape, dtype=inp.dtype, device=inp.device)

    block_n = min(_BLOCK_N_MAX, triton.next_power_of_2(N))
    need_mask = (M % _BLOCK_M != 0) or (N % block_n != 0)
    with torch_device_fn.device(inp.device):
        amax_backward_kernel_2d[(triton.cdiv(M, _BLOCK_M),)](
            grad_output.reshape(-1),
            src.reshape(-1),
            output.reshape(-1),
            out_buf.reshape(-1),
            M,
            N=N,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=block_n,
            NEED_MASK=need_mask,
            num_warps=4,
        )
        if inverse is not None:
            copy_(grad_input, out_buf.permute(inverse))
    return grad_input
