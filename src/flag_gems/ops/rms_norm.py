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
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.sum import sum_dim
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.normalization_helpers import (
    dense_norm_operand,
    resolve_norm_operand,
    rms_norm_parameters,
)
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    contiguous_cast,
    copy_to,
    fill_scalar_,
    prepare_out,
)

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit(do_not_specialize=["eps"])
def rms_norm_kernel(
    out_ptr,  # pointer to the output
    INV_RMS,  # pointer to inverse rms
    in_ptr,  # pointer to the input
    w_ptr,  # pointer to the weights
    y_stride_r,
    y_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)
    out_ptr += pid * y_stride_r
    in_ptr += pid * x_stride_r

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    x = tl.load(in_ptr + cols * x_stride_c, mask, other=0.0).to(cdtype)

    var = tl.sum(x * x, axis=0) / N
    rrms = 1 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    # Cast x_normed back to input dtype before multiplying with weight
    # to align with vLLM native: x.to(weight.dtype) * weight
    x_normed = (x * rrms).to(in_ptr.dtype.element_ty)
    y = x_normed * w
    tl.store(out_ptr + cols * y_stride_c, y, mask=mask)
    tl.store(INV_RMS + pid, rrms)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("rms_norm_loop"),
    key=["N"],
)
@triton.jit(do_not_specialize=["eps"])
def rms_norm_loop_kernel(
    out_ptr,
    INV_RMS,
    in_ptr,
    w_ptr,
    N,
    eps,
    TILE_N: tl.constexpr,
    HAS_WEIGHT: tl.constexpr = True,
    ROUND_BEFORE_WEIGHT: tl.constexpr = True,
):
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)

    # Pass 1: compute sum(x^2) in chunks
    acc = tl.zeros((TILE_N,), dtype=cdtype)
    num_steps = tl.cdiv(N, TILE_N)

    for step in range(0, num_steps - 1):
        start_n = step * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        x = tl.load(in_ptr + pid * N + n_offsets).to(cdtype)
        acc += x * x

    # last step with mask
    start_n = (num_steps - 1) * TILE_N
    n_offsets = start_n + tl.arange(0, TILE_N)
    mask = n_offsets < N
    x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(cdtype)
    acc += x * x

    var = tl.sum(acc) / N
    rrms = 1 / tl.sqrt(var + eps)
    tl.store(INV_RMS + pid, rrms)

    # Pass 2: normalize in reverse order (better L2 cache reuse)
    prev_multiple = prev_multiple_of(N, TILE_N)

    # first reverse step with mask
    for start_n in range(0, TILE_N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(
            in_ptr + pid * N + n_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(cdtype)
        y = x * rrms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + n_offsets, mask=mask, other=0.0)
            if ROUND_BEFORE_WEIGHT:
                y = y.to(in_ptr.dtype.element_ty)
            y = y * w
        tl.store(out_ptr + pid * N + n_offsets, y, mask=mask)

    for start_n in range(TILE_N, N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        x = tl.load(
            in_ptr + pid * N + n_offsets,
            eviction_policy="evict_first",
        ).to(cdtype)
        y = x * rrms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + n_offsets)
            if ROUND_BEFORE_WEIGHT:
                y = y.to(in_ptr.dtype.element_ty)
            y = y * w
        tl.store(out_ptr + pid * N + n_offsets, y)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def rms_norm_grad_dx_loop_kernel(
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DX,  # pointer to the output
    W,  # pointer to the weights
    dx_stride_r,
    dx_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr = True,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = tl.program_id(0).to(tl.int64)
    DX += pid * dx_stride_r
    X += pid * x_stride_r
    DY += pid * x_stride_r
    INV_RMS += pid

    inv_rms = tl.load(INV_RMS).to(cdtype)

    # First pass: compute row_sum_stats = sum(x * inv_rms * dy * w)
    row_sum_stats = tl.zeros([BLOCK_SIZE], dtype=cdtype)
    for start_n in range(0, N, BLOCK_SIZE):
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(cdtype)
        dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(cdtype)
        if HAS_WEIGHT:
            w = tl.load(W + cols, mask=mask, other=0.0)
            dy = dy * w
        normalized_buf = x * inv_rms
        row_sum_stats += normalized_buf * dy

    row_sum_stats_scalar = tl.sum(row_sum_stats, axis=0)

    # Second pass: compute and store dx
    for start_n in range(0, N, BLOCK_SIZE):
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(cdtype)
        dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(cdtype)
        if HAS_WEIGHT:
            w = tl.load(W + cols, mask=mask, other=0.0)
            dy = dy * w
        normalized_buf = x * inv_rms
        norm_val = normalized_buf / N
        dx = (dy - norm_val * row_sum_stats_scalar) * inv_rms
        tl.store(DX + cols * dx_stride_c, dx, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def rms_norm_grad_dx_kernel(
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DX,  # pointer to the output
    W,  # pointer to the weights
    dx_stride_r,
    dx_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = tl.program_id(0).to(tl.int64)
    DX += pid * dx_stride_r
    X += pid * x_stride_r
    DY += pid * x_stride_r
    INV_RMS += pid

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(cdtype)
    inv_rms = tl.load(INV_RMS).to(cdtype)
    dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(cdtype)
    w = tl.load(W + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)

    dy = dy * w

    normalized_buf = x * inv_rms
    row_sum_stats = tl.sum(normalized_buf * dy, axis=0)

    norm_val = normalized_buf / N
    dx = (dy - norm_val * row_sum_stats) * inv_rms

    tl.store(DX + cols * dx_stride_c, dx, mask=mask)


@libentry()
@triton.jit
def rms_norm_grad_dw_kernel(
    X,  # pointer to the input
    DY,
    INV_RMS,  # pointer to inverse rms
    DW,  # pointer to the output
    dx_stride_r,
    dx_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    M,  # number of rows in X
    N,  # number of columns in X
    ROW_BLOCK_SIZE: tl.constexpr,
    COL_BLOCK_SIZE: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    row_pid = tl.program_id(0).to(tl.int64)
    col_pid = tl.program_id(1).to(tl.int64)

    row_start = row_pid * ROW_BLOCK_SIZE
    col_start = col_pid * COL_BLOCK_SIZE

    offset = row_start * x_stride_r + col_start * x_stride_c
    X += offset
    DY += offset
    INV_RMS += row_start

    rows = tl.arange(0, ROW_BLOCK_SIZE)
    cols = tl.arange(0, COL_BLOCK_SIZE)

    row_mask = (row_start + rows) < M
    col_mask = (col_start + cols) < N

    x = tl.load(
        X + rows[:, None] * x_stride_r + cols[None, :] * x_stride_c,
        row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(cdtype)
    inv_rms = tl.load(INV_RMS + rows, row_mask, other=0.0).to(cdtype)
    dy = tl.load(
        DY + rows[:, None] * x_stride_r + cols[None, :] * x_stride_c,
        row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(cdtype)

    d_weight = x * dy * inv_rms[:, None]
    # Sum over rows (axis=0) - masked rows are 0 (from other=0.0 in load), so sum is correct
    # The mask ensures invalid rows contribute 0 to the sum
    partial_dweight_sum = tl.sum(d_weight, axis=0)

    tl.store(
        DW + row_pid * N + col_start + cols,
        partial_dweight_sum,
        mask=col_mask,
    )


def get_deterministic_rms_norm_loop_config(configs=None):
    """Select a single deterministic tiling config for ``rms_norm_loop_kernel``.

    Picks deterministically from the backend's supported ``rms_norm_loop``
    configs by minimum ``(TILE_N, num_warps, num_stages)`` so replicated
    workers and restarted processes always execute the same FP32 reduction
    order without rank-local autotuning.
    """
    if configs is None:
        configs = runtime.get_tuned_config("rms_norm_loop")
    if not configs:
        return triton.Config({"TILE_N": 1024}, num_warps=4, num_stages=2)
    return min(
        configs,
        key=lambda cfg: (
            cfg.kwargs.get("TILE_N", 1024),
            getattr(cfg, "num_warps", 4),
            getattr(cfg, "num_stages", 2),
        ),
    )


def _use_deterministic_rms_norm_loop() -> bool:
    if (
        torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: reads a runtime flag
    ):
        return True
    return os.environ.get("FLAGGEMS_RMS_NORM_DETERMINISTIC", "0").lower() in (
        "1",
        "true",
        "on",
    )


rms_norm_loop_deterministic_kernel = libentry()(rms_norm_loop_kernel.jit_function)
_DETERMINISTIC_RMS_NORM_LOOP_CONFIG = get_deterministic_rms_norm_loop_config()
_DETERMINISTIC_RMS_NORM_LOOP_KWARGS = _DETERMINISTIC_RMS_NORM_LOOP_CONFIG.all_kwargs()


def rms_norm_out(result, x, normalized_shape, weight, eps=1e-5):
    y, _ = rms_norm_forward(x, normalized_shape, weight, eps=eps)
    prepare_out(result, x.shape, y.dtype, x.device)
    copy_to(result, y)
    return result


def rms_norm_forward(x, normalized_shape, weight, eps=1e-5):
    logger.debug("GEMS RMS_NORM_FORWARD")
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    x = resolve_norm_operand(x)
    # The single-row kernel can read a pitched 2-D input directly.
    if (
        dim == 1
        and x.ndim == 2
        and x.shape[1] == N
        and N <= 4096
        and x.stride(1) == 1
        and x.stride(0) >= N
        and (M - 1) * x.stride(0) + N <= 2**31
    ):
        input_row_stride = x.stride(0)
    else:
        x = contiguous_cast(x)
        input_row_stride = N
    weight = dense_norm_operand(weight)
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    inv_rms = torch.empty((M,), device=x.device, dtype=accumulation_dtype(x.dtype))
    if M == 0 or N == 0:
        if N == 0:
            fill_scalar_(inv_rms, float("nan"))
        return y, inv_rms

    with torch_device_fn.device(x.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            rms_norm_kernel[M,](
                y, inv_rms, x, weight, N, 1, input_row_stride, 1, N, eps, BLOCK_SIZE
            )
        elif _use_deterministic_rms_norm_loop():
            rms_norm_loop_deterministic_kernel[M,](
                y, inv_rms, x, weight, N, eps, **_DETERMINISTIC_RMS_NORM_LOOP_KWARGS
            )
        else:
            rms_norm_loop_kernel[M,](y, inv_rms, x, weight, N, eps)

    return y, inv_rms


def rms_norm_backward(dy, x, inv_rms, normalized_shape, weight, eps=1e-5):
    logger.debug("GEMS RMS_NORM_BACKWARD")
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    x = dense_norm_operand(x)
    dy = dense_norm_operand(dy)
    weight = dense_norm_operand(weight)
    inv_rms = dense_norm_operand(inv_rms)
    dx = torch.empty_like(x)
    if M == 0 or N == 0:
        return dx, fill_scalar_(torch.empty_like(weight), 0)

    with torch_device_fn.device(x.device):
        if N <= 4096:
            BLOCK_SIZE = triton.next_power_of_2(N)
            rms_norm_grad_dx_kernel[M,](
                x, dy, inv_rms, dx, weight, N, 1, N, 1, N, eps, BLOCK_SIZE
            )
        else:
            BLOCK_SIZE = 1024
            rms_norm_grad_dx_loop_kernel[M,](
                x, dy, inv_rms, dx, weight, N, 1, N, 1, N, eps, BLOCK_SIZE
            )

    ROW_BLOCK_SIZE = 16
    COL_BLOCK_SIZE = 256
    row_block_num = triton.cdiv(M, ROW_BLOCK_SIZE)
    col_block_num = triton.cdiv(N, COL_BLOCK_SIZE)

    partial_buffer = torch.empty(
        (row_block_num, N), dtype=accumulation_dtype(x.dtype), device=x.device
    )

    with torch_device_fn.device(x.device):
        rms_norm_grad_dw_kernel[row_block_num, col_block_num](
            x,
            dy,
            inv_rms,
            partial_buffer,
            N,
            1,
            N,
            1,
            M,
            N,
            ROW_BLOCK_SIZE,
            COL_BLOCK_SIZE,
        )
        dw = contiguous_cast(
            sum_dim(partial_buffer, dim=[0], dtype=accumulation_dtype(x.dtype)),
            weight.dtype,
        ).reshape(weight.shape)

    return dx, dw


class RmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight, eps=1e-5):
        y, inv_rms = rms_norm_forward(x, normalized_shape, weight, eps)
        ctx.save_for_backward(x, inv_rms, weight)
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, inv_rms, weight = ctx.saved_tensors
        normalized_shape = ctx.normalized_shape
        eps = ctx.eps

        dx, dw = rms_norm_backward(dy, x, inv_rms, normalized_shape, weight, eps)
        return dx, None, dw, None


def rms_norm(x, normalized_shape, weight=None, eps=None):
    logger.debug("GEMS RMS_NORM")
    normalized_shape, weight, eps = rms_norm_parameters(
        x, normalized_shape, weight, eps
    )
    return RmsNorm.apply(x, normalized_shape, weight, eps)
