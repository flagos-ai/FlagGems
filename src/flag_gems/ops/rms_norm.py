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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.fast_launcher import int_spec, launch_compiled_kernel

logger = logging.getLogger(__name__)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_RMS_META = {(w, 1): {"num_warps": w, "num_stages": 1} for w in (1, 2, 4, 8)}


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
    EVEN_N: tl.constexpr = False,
    WRITE_INV_RMS: tl.constexpr = True,
):
    """Single-pass per-row RMSNorm kernel with optional `EVEN_N` mask elision and `inv_rms` skip."""
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)
    out_ptr += pid * y_stride_r
    in_ptr += pid * x_stride_r

    cols = tl.arange(0, BLOCK_SIZE)
    if EVEN_N:
        # Unmasked fast path when `N == BLOCK_SIZE` and inner strides are unit.
        x = tl.load(in_ptr + cols * x_stride_c).to(cdtype)
        rrms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(w_ptr + cols)
        y = (x * rrms).to(in_ptr.dtype.element_ty) * w
        tl.store(out_ptr + cols * y_stride_c, y)
    else:
        mask = cols < N
        x = tl.load(in_ptr + cols * x_stride_c, mask, other=0.0).to(cdtype)
        rrms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (x * rrms).to(in_ptr.dtype.element_ty) * w
        tl.store(out_ptr + cols * y_stride_c, y, mask=mask)
    # Skip global `inv_rms` store during inference when backward pass is not needed.
    if WRITE_INV_RMS:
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
):
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    pid = tl.program_id(0).to(tl.int64)

    # Pass 1: compute sum(x^2) in chunks
    acc = tl.zeros((TILE_N,), dtype=tl.float32)
    num_steps = tl.cdiv(N, TILE_N)

    for step in range(0, num_steps - 1):
        start_n = step * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        x = tl.load(in_ptr + pid * N + n_offsets).to(tl.float32)
        acc += x * x

    # last step with mask
    start_n = (num_steps - 1) * TILE_N
    n_offsets = start_n + tl.arange(0, TILE_N)
    mask = n_offsets < N
    x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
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
        w = tl.load(w_ptr + n_offsets, mask=mask, other=0.0)
        # Cast x_normed back to input dtype before multiplying with weight
        x_normed = (x * rrms).to(in_ptr.dtype.element_ty)
        y = x_normed * w
        tl.store(out_ptr + pid * N + n_offsets, y, mask=mask)

    for start_n in range(TILE_N, N, TILE_N):
        n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
        x = tl.load(
            in_ptr + pid * N + n_offsets,
            eviction_policy="evict_first",
        ).to(cdtype)
        w = tl.load(w_ptr + n_offsets)
        # Cast x_normed back to input dtype before multiplying with weight
        x_normed = (x * rrms).to(in_ptr.dtype.element_ty)
        y = x_normed * w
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
):
    pid = tl.program_id(0).to(tl.int64)
    DX += pid * dx_stride_r
    X += pid * x_stride_r
    DY += pid * x_stride_r
    INV_RMS += pid

    inv_rms = tl.load(INV_RMS).to(tl.float32)

    # First pass: compute row_sum_stats = sum(x * inv_rms * dy * w)
    row_sum_stats = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start_n in range(0, N, BLOCK_SIZE):
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0)
        dy = dy * w
        normalized_buf = x * inv_rms
        row_sum_stats += normalized_buf * dy

    row_sum_stats_scalar = tl.sum(row_sum_stats, axis=0)

    # Second pass: compute and store dx
    for start_n in range(0, N, BLOCK_SIZE):
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(tl.float32)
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
    pid = tl.program_id(0).to(tl.int64)
    DX += pid * dx_stride_r
    X += pid * x_stride_r
    DY += pid * x_stride_r
    INV_RMS += pid

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + cols * x_stride_c, mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(INV_RMS).to(tl.float32)
    dy = tl.load(DY + cols * x_stride_c, mask, other=0.0).to(tl.float32)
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
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)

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
    ).to(tl.float32)
    inv_rms = tl.load(INV_RMS + rows, row_mask, other=0.0).to(tl.float32)
    dy = tl.load(
        DY + rows[:, None] * x_stride_r + cols[None, :] * x_stride_c,
        row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    d_weight = x * dy * inv_rms[:, None]
    # Sum over rows (axis=0) - masked rows are 0 (from other=0.0 in load), so sum is correct
    # The mask ensures invalid rows contribute 0 to the sum
    partial_dweight_sum = tl.sum(d_weight, axis=0)

    tl.store(
        DW + row_pid * N + col_start + cols,
        partial_dweight_sum,
        mask=col_mask,
    )


def _run_rms_norm(x, normalized_shape, weight, eps=1e-5, write_inv_rms: bool = True):
    """Execute forward RMSNorm, taking a single-pass C-launched fast path for `N <= 8192`.

    For standard LLM hidden sizes (`N <= 8192`), fits each row inside a single CTA's
    registers (`BLOCK_SIZE = next_power_of_2(N)`), elides load/store predicates when
    `EVEN_N` holds, skips `inv_rms` global memory allocation/writes during inference
    (`write_inv_rms=False`), and dispatches via `launch_compiled_kernel`.
    """
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    if x.stride(-1) != 1 or (M > 1 and not x.is_contiguous()):
        x = x.contiguous()
    x_2d = x.view(M, N) if x.is_contiguous() else x.reshape(M, N)
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    y = torch.empty_like(x_2d)
    # Pass `y` as a dummy pointer when `write_inv_rms=False` (never written under `WRITE_INV_RMS=False`).
    inv_rms = (
        torch.empty((M,), device=x.device, dtype=torch.float32) if write_inv_rms else y
    )
    if M == 0 or N == 0:
        return y.view_as(x), inv_rms

    if N <= 8192 and x.is_cuda:
        block_size = max(64, triton.next_power_of_2(N))
        even_n = (N == block_size) and (x_2d.stride(1) == 1) and (y.stride(1) == 1)
        num_warps = min(max(block_size // 256, 1), 8)
        y_sr, x_sr, eps_f = int(y.stride(0)), int(x_2d.stride(0)), float(eps)
        dev_idx = x.device.index if x.device.index is not None else _GET_DEVICE()
        ptr_mask = (
            y.data_ptr() | inv_rms.data_ptr() | x_2d.data_ptr() | weight.data_ptr()
        )
        spec_key = (
            "rms_norm",
            dev_idx,
            x.dtype,
            int_spec(y_sr),
            int_spec(x_sr),
            int_spec(N),
            block_size,
            even_n,
            write_inv_rms,
            num_warps,
        )
        rt_args = (y, inv_rms, x_2d, weight, y_sr, 1, x_sr, 1, N, eps_f)
        full_args = (*rt_args, block_size, even_n, write_inv_rms)
        if not launch_compiled_kernel(
            spec_key,
            M,
            dev_idx,
            (ptr_mask & 15) == 0,
            rms_norm_kernel,
            rt_args,
            full_args,
            _RMS_META[(num_warps, 1)],
            disallow_when_profiling=True,
        ):
            with torch_device_fn.device(x.device):
                rms_norm_kernel[(M,)](
                    *rt_args,
                    BLOCK_SIZE=block_size,
                    EVEN_N=even_n,
                    WRITE_INV_RMS=write_inv_rms,
                    num_warps=num_warps,
                    num_stages=1,
                )
        return y.view_as(x), inv_rms

    inv_buf = (
        inv_rms
        if write_inv_rms
        else torch.empty((M,), device=x.device, dtype=torch.float32)
    )
    with torch_device_fn.device(x.device):
        rms_norm_loop_kernel[(M,)](y, inv_buf, x_2d.contiguous(), weight, N, float(eps))
    return y.view_as(x), inv_buf


def rms_norm_out(result, x, normalized_shape, weight, eps=1e-5):
    """Compute RMSNorm into `result`, skipping `inv_rms` allocation and writes."""
    y, _ = _run_rms_norm(x, normalized_shape, weight, eps=eps, write_inv_rms=False)
    result.copy_(y)
    return result


def rms_norm_forward(x, normalized_shape, weight, eps=1e-5):
    """Forward RMSNorm returning `(y, inv_rms)` for autograd backward."""
    logger.debug("GEMS RMS_NORM FORWARD")
    return _run_rms_norm(x, normalized_shape, weight, eps=eps, write_inv_rms=True)


def rms_norm_backward(dy, x, inv_rms, normalized_shape, weight, eps=1e-5):
    logger.debug("GEMS RMS_NORM_BACKWARD")
    dim = x.ndim - len(normalized_shape)
    M = math.prod(x.shape[:dim])
    N = math.prod(normalized_shape)

    x = x.contiguous()
    dy = dy.contiguous()
    weight = weight.contiguous()
    dx = torch.empty_like(x)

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
        (row_block_num, N), dtype=torch.float32, device=x.device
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
        dw = (
            torch.sum(partial_buffer, dim=0, dtype=torch.float32)
            .to(x.dtype)
            .reshape(-1)
        )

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


def rms_norm(x, normalized_shape, weight, eps=1e-5):
    """Apply RMSNorm, bypassing autograd and `inv_rms` storage when gradients are not required."""
    if torch.is_grad_enabled() and (
        x.requires_grad or (weight is not None and weight.requires_grad)
    ):
        return RmsNorm.apply(x, normalized_shape, weight, eps)
    return _run_rms_norm(x, normalized_shape, weight, eps=eps, write_inv_rms=False)[0]
