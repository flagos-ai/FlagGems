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

import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# This exact power of two leaves room for the squared sum of any FP32 row.
_OVERFLOW_SCALE = tl.constexpr(2.0**-96)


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

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(input_ptr + cols * in_stride_c, mask, other=0.0).to(cdtype)
    r = tl.load(residual_ptr + cols * r_stride_c, mask, other=0.0).to(cdtype)

    x += r
    # write back to residual
    tl.store(residual_ptr + cols * r_stride_c, x, mask=mask)

    var = tl.sum(x * x / N, axis=0)
    if tl.constexpr(cdtype == tl.float32) and var == float("inf"):
        x = x * _OVERFLOW_SCALE
        var = tl.sum(x * x, axis=0) / N
        eps = (eps * _OVERFLOW_SCALE) * _OVERFLOW_SCALE
    rrms = 1 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    y = (x * rrms * w).to(cdtype)
    # write back to input
    tl.store(input_ptr + cols * in_stride_c, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_loop_kernel(
    input_ptr,  # pointer to the input
    residual_ptr,  # pointer to the residual
    w_ptr,  # pointer to the weights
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
    row_start = pid * N

    # Pass 1: add residual and compute variance
    var_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    num_steps = tl.cdiv(N, BLOCK_SIZE)

    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(input_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        r = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        x = x + r
        # write back to residual
        tl.store(residual_ptr + row_start + cols, x, mask=mask)
        var_acc += x * x

    var = tl.sum(var_acc) / N
    scale = 1.0
    if tl.constexpr(cdtype == tl.float32) and var == float("inf"):
        scale = _OVERFLOW_SCALE
        scaled_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for step in range(num_steps):
            offsets = step * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < N
            x = tl.load(residual_ptr + row_start + offsets, mask, other=0.0).to(cdtype)
            x = x * scale
            scaled_acc += x * x
        var = tl.sum(scaled_acc) / N
        eps = (eps * scale) * scale
    rrms = 1 / tl.sqrt(var + eps)

    # Pass 2: normalize and write back to input
    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        # Re-read from residual (which now has x+r)
        x = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = ((x * scale) * rrms * w).to(cdtype)
        tl.store(input_ptr + row_start + cols, y, mask=mask)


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

    x = x.contiguous()
    residual = residual.contiguous()
    weight = weight.contiguous()

    with torch_device_fn.device(x.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            fused_add_rms_norm_kernel[M,](
                x, residual, weight, N, 1, N, 1, N, eps, BLOCK_SIZE
            )
        else:
            BLOCK_SIZE = 1024
            fused_add_rms_norm_loop_kernel[M,](x, residual, weight, N, eps, BLOCK_SIZE)
    return x, residual
