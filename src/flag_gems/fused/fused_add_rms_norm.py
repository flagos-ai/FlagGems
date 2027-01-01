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


def _linear_stride(sub_shape, sub_strides):
    """Return a positive linear stride if sub-dimensions are contiguous up to a step."""
    base_stride = None
    expected = None
    for size, stride in zip(reversed(sub_shape), reversed(sub_strides)):
        if size == 1:
            continue
        if stride <= 0:
            return None
        if base_stride is None:
            base_stride = stride
            expected = stride * size
        else:
            if stride != expected:
                return None
            expected = stride * size
    return 0 if base_stride is None else base_stride


def _get_linear_2d_strides(tensor, dim, M, N):
    """Return non-overlapping (row_stride, col_stride) if 2D-strided, else None."""
    row_stride = _linear_stride(tensor.shape[:dim], tensor.stride()[:dim])
    col_stride = _linear_stride(tensor.shape[dim:], tensor.stride()[dim:])
    if row_stride is None or col_stride is None:
        return None
    if M > 1 and N > 1:
        if not (row_stride >= N * col_stride or col_stride >= M * row_stride):
            return None
    return row_stride, col_stride


def _is_disjoint_2d(x, x_strides, residual, r_strides, M, N):
    """Return True if two 2D-strided views do not overlap in storage."""
    if x.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr():
        return True
    x_start = x.data_ptr()
    x_end = (
        x_start
        + ((M - 1) * x_strides[0] + (N - 1) * x_strides[1] + 1) * x.element_size()
    )
    r_start = residual.data_ptr()
    r_end = (
        r_start
        + ((M - 1) * r_strides[0] + (N - 1) * r_strides[1] + 1)
        * residual.element_size()
    )
    return x_end <= r_start or r_end <= x_start


def _has_zero_stride_broadcast(tensor):
    return any(
        size > 1 and stride == 0 for size, stride in zip(tensor.shape, tensor.stride())
    )


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
    in_stride_r,  # how much to increase the pointer when moving by 1 row
    in_stride_c,  # how much to increase the pointer when moving by 1 col
    r_stride_r,  # how much to increase the pointer when moving by 1 row
    r_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in in_ptr
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)
    input_ptr += pid * in_stride_r
    residual_ptr += pid * r_stride_r

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    cols_i64 = cols.to(tl.int64)
    x = tl.load(input_ptr + cols_i64 * in_stride_c, mask, other=0.0).to(cdtype)
    r = tl.load(residual_ptr + cols_i64 * r_stride_c, mask, other=0.0).to(cdtype)

    x += r
    # A block with more threads than columns holds this row in several copies, and every
    # copy stores the residual. No copy may store before all copies have read it.
    tl.debug_barrier()
    # write back to residual
    tl.store(residual_ptr + cols_i64 * r_stride_c, x, mask=mask)

    var = tl.sum(x * x / N, axis=0)
    rrms = 1 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y = (x * rrms * w).to(cdtype)
    # write back to input
    tl.store(input_ptr + cols_i64 * in_stride_c, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_loop_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
    in_stride_r,  # how much to increase the pointer when moving by 1 row
    in_stride_c,  # how much to increase the pointer when moving by 1 col
    r_stride_r,  # how much to increase the pointer when moving by 1 row
    r_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in in_ptr
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)
    input_ptr += pid * in_stride_r
    residual_ptr += pid * r_stride_r

    # Pass 1: add residual and compute variance
    var_acc = tl.zeros((BLOCK_SIZE,), dtype=cdtype)
    num_steps = tl.cdiv(N, BLOCK_SIZE)

    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        cols_i64 = cols.to(tl.int64)
        x = tl.load(input_ptr + cols_i64 * in_stride_c, mask=mask, other=0.0).to(cdtype)
        r = tl.load(residual_ptr + cols_i64 * r_stride_c, mask=mask, other=0.0).to(
            cdtype
        )
        x = x + r
        # write back to residual
        tl.store(residual_ptr + cols_i64 * r_stride_c, x, mask=mask)
        var_acc += x * x

    var = tl.sum(var_acc) / N
    rrms = 1 / tl.sqrt(var + eps)

    # Pass 2: normalize and write back to input
    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        cols_i64 = cols.to(tl.int64)
        # Re-read from residual (which now has x+r)
        x = tl.load(residual_ptr + cols_i64 * r_stride_c, mask=mask, other=0.0).to(
            cdtype
        )
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (x * rrms * w).to(cdtype)
        tl.store(input_ptr + cols_i64 * in_stride_c, y, mask=mask)


def _launch_fused_add_rms_norm(
    x_buf, r_buf, w_buf, in_stride_r, in_stride_c, r_stride_r, r_stride_c, M, N, eps
):
    with torch_device_fn.device(x_buf.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            fused_add_rms_norm_kernel[M,](
                x_buf,
                r_buf,
                w_buf,
                in_stride_r,
                in_stride_c,
                r_stride_r,
                r_stride_c,
                N,
                eps,
                BLOCK_SIZE,
            )
        else:
            BLOCK_SIZE = 1024
            fused_add_rms_norm_loop_kernel[M,](
                x_buf,
                r_buf,
                w_buf,
                in_stride_r,
                in_stride_c,
                r_stride_r,
                r_stride_c,
                N,
                eps,
                BLOCK_SIZE,
            )


def fused_add_rms_norm(x, residual, normalized_shape, weight, eps=1e-5):
    """
    This function performs fused residual addition and RMS normalization **in-place**.
    Both `x` and `residual` tensors will be modified. Use with caution if these tensors
    are reused elsewhere or require gradients.
    """
    logger.debug(
        "GEMS FUSED_ADD_RMS_NORM FORWARD, [input shape]: %s, [residual shape]: %s, [weight shape]: %s",
        x.size(),
        residual.size(),
        weight.size(),
    )
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)
    if M == 0 or N == 0:
        return x, residual

    weight_buf = weight.contiguous()

    if (
        x.is_contiguous()
        and residual.is_contiguous()
        and _is_disjoint_2d(x, (N, 1), residual, (N, 1), M, N)
    ):
        _launch_fused_add_rms_norm(x, residual, weight_buf, N, 1, N, 1, M, N, eps)
        return x, residual

    x_strides = _get_linear_2d_strides(x, dim, M, N)
    r_strides = _get_linear_2d_strides(residual, dim, M, N)
    if (
        x_strides is not None
        and r_strides is not None
        and _is_disjoint_2d(x, x_strides, residual, r_strides, M, N)
    ):
        _launch_fused_add_rms_norm(
            x,
            residual,
            weight_buf,
            x_strides[0],
            x_strides[1],
            r_strides[0],
            r_strides[1],
            M,
            N,
            eps,
        )
        return x, residual

    if _has_zero_stride_broadcast(x) or _has_zero_stride_broadcast(residual):
        raise RuntimeError(
            "fused_add_rms_norm does not support in-place updates on tensors with "
            "expanded/zero-stride dimensions."
        )

    # General fallback for 3D+ permuted/non-linearly-strided views or aliased storages:
    # compute in contiguous buffers and write results back in-place to preserve view updates.
    x_work = x.clone(memory_format=torch.contiguous_format)
    r_work = residual.clone(memory_format=torch.contiguous_format)
    _launch_fused_add_rms_norm(x_work, r_work, weight_buf, N, 1, N, 1, M, N, eps)
    residual.copy_(r_work)
    x.copy_(x_work)
    return x, residual
