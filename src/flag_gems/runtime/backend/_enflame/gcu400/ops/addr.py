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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["beta", "alpha"])
def addr_kernel(
    input_ptr,
    vec1_ptr,
    vec2_ptr,
    output_ptr,
    beta,
    alpha,
    M,
    N,
    stride_input_m,
    stride_input_n,
    stride_vec1,
    stride_vec2,
    stride_output_m,
    stride_output_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    vec1_ptrs = vec1_ptr + offs_m * stride_vec1
    vec2_ptrs = vec2_ptr + offs_n * stride_vec2

    mask_m = offs_m < M
    mask_n = offs_n < N

    vec1 = tl.load(vec1_ptrs, mask=mask_m, other=0.0).to(tl.float32)
    vec2 = tl.load(vec2_ptrs, mask=mask_n, other=0.0).to(tl.float32)

    input_ptrs = (
        input_ptr + offs_m[:, None] * stride_input_m + offs_n[None, :] * stride_input_n
    )

    mask_2d = mask_m[:, None] & mask_n[None, :]
    input_val = tl.load(input_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    result = beta * input_val + alpha * (vec1[:, None] * vec2[None, :])

    output_ptrs = (
        output_ptr
        + offs_m[:, None] * stride_output_m
        + offs_n[None, :] * stride_output_n
    )
    tl.store(output_ptrs, result, mask=mask_2d)


@libentry()
@triton.jit(do_not_specialize=["beta", "alpha"])
def addr_flat_kernel(
    input_ptr,
    vec1_ptr,
    vec2_ptr,
    output_ptr,
    beta,
    alpha,
    N,
    stride_input_m,
    stride_vec1,
    num_tiles,
    BLOCK: tl.constexpr,
    NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    for tile in range(pid, num_tiles, NPROG):
        base = tile * BLOCK
        row = base // N
        col0 = base - row * N
        offs = tl.arange(0, BLOCK)
        vec1 = tl.load(vec1_ptr + row * stride_vec1).to(tl.float32)
        vec2 = tl.load(vec2_ptr + col0 + offs).to(tl.float32)
        input_val = tl.load(input_ptr + row * stride_input_m + col0 + offs).to(
            tl.float32
        )
        result = beta * input_val + alpha * vec1 * vec2
        tl.store(output_ptr + base + offs, result.to(output_ptr.dtype.element_ty))


_FLAT_BLOCKS = (4096, 2048, 1024, 512, 256, 128, 64, 32)
_NUM_SPS = 48


def _pick_flat_block(N):
    for block in _FLAT_BLOCKS:
        if N % block == 0:
            return block
    return None


def _addr_impl(input, vec1, vec2, beta, alpha):
    M = vec1.shape[0]
    N = vec2.shape[0]
    output_shape = (M, N)

    try:
        input_broadcasted = torch.broadcast_to(input, output_shape)
    except RuntimeError:
        raise ValueError(
            f"addr: input tensor of shape {input.shape} cannot be broadcast to output shape {output_shape}"
        )
    out = torch.empty(output_shape, device=input.device, dtype=input.dtype)

    total = M * N
    if total == 0:
        return out

    if input_broadcasted.stride(1) == 1 and vec2.stride(0) == 1:
        block = _pick_flat_block(N)
        if block is not None:
            tiles = total // block
            if tiles <= _NUM_SPS:
                nprog = tiles
                num_warps = 1
            else:
                nprog = _NUM_SPS
                num_warps = 4
            with torch_device_fn.device(input.device):
                addr_flat_kernel[(nprog,)](
                    input_broadcasted,
                    vec1,
                    vec2,
                    out,
                    beta,
                    alpha,
                    N,
                    input_broadcasted.stride(0),
                    vec1.stride(0),
                    tiles,
                    BLOCK=block,
                    NPROG=nprog,
                    num_warps=num_warps,
                )
            return out

    BLOCK_SIZE_M = 32
    BLOCK_SIZE_N = 32
    grid = (
        triton.cdiv(M, BLOCK_SIZE_M),
        triton.cdiv(N, BLOCK_SIZE_N),
    )
    with torch_device_fn.device(input.device):
        addr_kernel[grid](
            input_broadcasted,
            vec1,
            vec2,
            out,
            beta,
            alpha,
            M,
            N,
            input_broadcasted.stride(0),
            input_broadcasted.stride(1),
            vec1.stride(0),
            vec2.stride(0),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            num_warps=1,
        )
    return out


_BWD_BLOCK_M = 16
_BWD_BLOCK_N = 256
_BWD_ROW_BLOCK_N = 512
_BWD_MAX_GRID = 65535


@libentry()
@triton.jit(
    do_not_specialize=[
        "alpha",
        "beta",
        "M",
        "N",
        "num_col_progs",
        "num_row_progs",
    ]
)
def addr_backward_kernel(
    grad_ptr,
    vec1_ptr,
    vec2_ptr,
    grad_input_ptr,
    grad_vec1_ptr,
    grad_vec2_ptr,
    alpha,
    beta,
    M,
    N,
    num_col_progs,
    num_row_progs,
    stride_gm,
    stride_gn,
    stride_v1,
    stride_v2,
    stride_dim,
    stride_din,
    stride_dv1,
    stride_dv2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_BLOCK_N: tl.constexpr,
    ROW_SINGLE: tl.constexpr,
    ROW_EVEN: tl.constexpr,
    COL_FAST: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < num_col_progs:
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        if COL_FAST:
            offs_m = tl.arange(0, BLOCK_M)
            fast_grad = tl.load(
                grad_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn
            ).to(tl.float32)
            fast_vec1 = tl.load(vec1_ptr + offs_m * stride_v1).to(tl.float32)
            tl.store(
                grad_input_ptr
                + offs_m[:, None] * stride_dim
                + offs_n[None, :] * stride_din,
                fast_grad * beta,
            )
            fast_col = tl.sum(fast_grad * fast_vec1[:, None], axis=0)
            tl.store(grad_vec2_ptr + offs_n * stride_dv2, fast_col * alpha)
        else:
            mask_n = offs_n < N
            acc_col = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                offs_m = m0 + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M
                mask2d = mask_m[:, None] & mask_n[None, :]
                col_grad = tl.load(
                    grad_ptr
                    + offs_m[:, None] * stride_gm
                    + offs_n[None, :] * stride_gn,
                    mask=mask2d,
                    other=0.0,
                ).to(tl.float32)
                col_vec1 = tl.load(
                    vec1_ptr + offs_m * stride_v1, mask=mask_m, other=0.0
                ).to(tl.float32)
                tl.store(
                    grad_input_ptr
                    + offs_m[:, None] * stride_dim
                    + offs_n[None, :] * stride_din,
                    col_grad * beta,
                    mask=mask2d,
                )
                acc_col += tl.sum(col_grad * col_vec1[:, None], axis=0)
            tl.store(grad_vec2_ptr + offs_n * stride_dv2, acc_col * alpha, mask=mask_n)
    else:
        row = pid - num_col_progs
        offs_nr = tl.arange(0, ROW_BLOCK_N)
        row_base = grad_ptr + row * stride_gm
        vec2_base = vec2_ptr
        if ROW_SINGLE:
            if ROW_EVEN:
                r_grad = tl.load(row_base + offs_nr * stride_gn).to(tl.float32)
                r_vec2 = tl.load(vec2_base + offs_nr * stride_v2).to(tl.float32)
            else:
                mask_c = offs_nr < N
                r_grad = tl.load(
                    row_base + offs_nr * stride_gn, mask=mask_c, other=0.0
                ).to(tl.float32)
                r_vec2 = tl.load(
                    vec2_base + offs_nr * stride_v2, mask=mask_c, other=0.0
                ).to(tl.float32)
            tl.store(grad_vec1_ptr + row * stride_dv1, tl.sum(r_grad * r_vec2) * alpha)
        else:
            acc_row = tl.zeros((ROW_BLOCK_N,), dtype=tl.float32)
            for n0 in range(0, N, ROW_BLOCK_N):
                cols = n0 + offs_nr
                mask_c = cols < N
                r_grad = tl.load(
                    row_base + cols * stride_gn, mask=mask_c, other=0.0
                ).to(tl.float32)
                r_vec2 = tl.load(
                    vec2_base + cols * stride_v2, mask=mask_c, other=0.0
                ).to(tl.float32)
                acc_row += r_grad * r_vec2
            tl.store(grad_vec1_ptr + row * stride_dv1, tl.sum(acc_row) * alpha)


def _bwd_block_n(M):
    if M <= 2:
        return 1024
    if M <= 8:
        return 512
    return _BWD_BLOCK_N


def _launch_addr_backward(
    grad_output,
    vec1,
    vec2,
    grad_input,
    grad_vec1,
    grad_vec2,
    alpha,
    beta,
    num_col_progs,
    num_row_progs,
):
    M = grad_output.shape[0]
    N = grad_output.shape[1]
    if N <= 4096:
        row_block_n = max(1, triton.next_power_of_2(N))
        row_single = True
        row_even = N == row_block_n
    else:
        row_block_n = _BWD_ROW_BLOCK_N
        row_single = False
        row_even = False
    block_m = min(64, max(1, triton.next_power_of_2(M)))
    block_n = _bwd_block_n(M)
    col_fast = (M == block_m) and (N % block_n == 0)
    grid = (num_col_progs + num_row_progs,)
    addr_backward_kernel[grid](
        grad_output,
        vec1,
        vec2,
        grad_input,
        grad_vec1,
        grad_vec2,
        alpha,
        beta,
        grad_output.shape[0],
        grad_output.shape[1],
        num_col_progs,
        num_row_progs,
        grad_output.stride(0),
        grad_output.stride(1),
        vec1.stride(0),
        vec2.stride(0),
        grad_input.stride(0),
        grad_input.stride(1),
        grad_vec1.stride(0),
        grad_vec2.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        ROW_BLOCK_N=row_block_n,
        ROW_SINGLE=row_single,
        ROW_EVEN=row_even,
        COL_FAST=col_fast,
        num_warps=2,
    )


def addr_backward(grad_output, vec1, vec2, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 ADDR_BACKWARD")
    M, N = grad_output.shape
    grad_input = torch.empty_like(grad_output)
    grad_vec1 = torch.empty_like(vec1)
    grad_vec2 = torch.empty_like(vec2)
    if M == 0 and N == 0:
        return grad_input, grad_vec1, grad_vec2

    block_n = _bwd_block_n(M)
    total_col_tiles = triton.cdiv(N, block_n) if N > 0 else 0
    if total_col_tiles + M <= _BWD_MAX_GRID:
        with torch_device_fn.device(grad_output.device):
            _launch_addr_backward(
                grad_output,
                vec1,
                vec2,
                grad_input,
                grad_vec1,
                grad_vec2,
                alpha,
                beta,
                total_col_tiles,
                M if N > 0 or M > 0 else 0,
            )
        return grad_input, grad_vec1, grad_vec2

    col_tiles_per_launch = min(total_col_tiles, _BWD_MAX_GRID)
    with torch_device_fn.device(grad_output.device):
        for tile0 in range(0, total_col_tiles, col_tiles_per_launch):
            c0 = tile0 * block_n
            c1 = min(N, c0 + col_tiles_per_launch * block_n)
            _launch_addr_backward(
                grad_output[:, c0:c1],
                vec1,
                vec2[c0:c1],
                grad_input[:, c0:c1],
                grad_vec1,
                grad_vec2[c0:c1],
                alpha,
                beta,
                triton.cdiv(c1 - c0, block_n),
                0,
            )
        for r0 in range(0, M, _BWD_MAX_GRID):
            r1 = min(M, r0 + _BWD_MAX_GRID)
            _launch_addr_backward(
                grad_output[r0:r1, :],
                vec1[r0:r1],
                vec2,
                grad_input[r0:r1, :],
                grad_vec1[r0:r1],
                grad_vec2,
                alpha,
                beta,
                0,
                r1 - r0,
            )
    return grad_input, grad_vec1, grad_vec2


class AddrFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, vec1, vec2, beta, alpha):
        ctx.save_for_backward(vec1, vec2)
        ctx.beta = beta
        ctx.alpha = alpha
        return _addr_impl(input, vec1, vec2, beta, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        vec1, vec2 = ctx.saved_tensors
        # Dense grad keeps empty_like on the contiguous store path; the GCU 2D
        # masked store drops the highest-offset lane for transposed layouts.
        grad_input, grad_vec1, grad_vec2 = addr_backward(
            grad_output.contiguous(), vec1, vec2, beta=ctx.beta, alpha=ctx.alpha
        )
        return grad_input, grad_vec1, grad_vec2, None, None


def addr(input, vec1, vec2, *, beta=1, alpha=1):
    logger.debug("GEMS_ENFLAME_GCU400 ADDR")
    if vec1.dim() != 1 or vec2.dim() != 1:
        raise ValueError("addr: expected 1-D vectors")

    # ATen types alpha/beta as Scalar: a 0-dim tensor argument must behave as a
    # python number. Passing the tensor straight through also trips a Triton
    # 3.5 compile error (fp16 pointer vs fp32 scalar operand).
    if torch.is_tensor(beta) and beta.numel() == 1:
        beta = beta.item()
    if torch.is_tensor(alpha) and alpha.numel() == 1:
        alpha = alpha.item()

    if torch.is_grad_enabled() and (
        input.requires_grad or vec1.requires_grad or vec2.requires_grad
    ):
        return AddrFunction.apply(input, vec1, vec2, beta, alpha)
    return _addr_impl(input, vec1, vec2, beta, alpha)
