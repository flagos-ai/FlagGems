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
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def silu_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    x_silu = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return x_silu * y


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")], num_outputs=2
)
@triton.jit
def silu_and_mul_grad_kernel(x, y, dgrad):
    x_fp32 = x.to(tl.float32)
    sig = 1 / (1 + tl.exp(-x_fp32))
    x_silu = x_fp32 * sig
    d_x_silu = sig * (1 + x_fp32 * (1 - sig))
    dx = d_x_silu * dgrad * y
    dy = dgrad * x_silu
    return dx, dy


@triton.jit(do_not_specialize=["M", "D", "stride_xm", "stride_om"])
def _silu_and_mul_merged_kernel(
    X_ptr,
    O_ptr,
    M,
    D,
    stride_xm,
    stride_om,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    x_row_ptr = X_ptr + row * stride_xm
    o_row_ptr = O_ptr + row * stride_om

    if EVEN_N:
        gate = tl.load(x_row_ptr + cols).to(tl.float32)
        up = tl.load(x_row_ptr + D + cols).to(tl.float32)
        out = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
        tl.store(o_row_ptr + cols, out.to(O_ptr.dtype.element_ty))
    else:
        mask = cols < D
        gate = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_row_ptr + D + cols, mask=mask, other=0.0).to(tl.float32)
        out = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
        tl.store(o_row_ptr + cols, out.to(O_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M", "D", "stride_am", "stride_bm", "stride_om"])
def _silu_and_mul_2d_kernel(
    A_ptr,
    B_ptr,
    O_ptr,
    M,
    D,
    stride_am,
    stride_bm,
    stride_om,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    a_ptrs = A_ptr + row * stride_am + cols
    b_ptrs = B_ptr + row * stride_bm + cols
    o_ptrs = O_ptr + row * stride_om + cols

    if EVEN_N:
        a = tl.load(a_ptrs).to(tl.float32)
        b = tl.load(b_ptrs).to(tl.float32)
        out = tl.fdiv(a, 1.0 + tl.exp(-a)) * b
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty))
    else:
        mask = cols < D
        a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=mask, other=0.0).to(tl.float32)
        out = tl.fdiv(a, 1.0 + tl.exp(-a)) * b
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("flag_gems::_silu_and_mul_merged_op", mutates_args=())
def _silu_and_mul_merged_op(x_2d: torch.Tensor) -> torch.Tensor:
    M, two_d = x_2d.shape
    d = two_d // 2
    out = torch.empty((M, d), device=x_2d.device, dtype=x_2d.dtype)
    if M == 0 or d == 0:
        return out
    block_n = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
    num_warps = 4 if block_n <= 1024 else 8
    grid = (M, triton.cdiv(d, block_n))
    with torch_device_fn.device(x_2d.device):
        _silu_and_mul_merged_kernel[grid](
            x_2d,
            out,
            M,
            d,
            x_2d.stride(0),
            d,
            BLOCK_N=block_n,
            EVEN_N=(d % block_n == 0),
            num_warps=num_warps,
        )
    return out


@_silu_and_mul_merged_op.register_fake
def _(x_2d: torch.Tensor) -> torch.Tensor:
    M, two_d = x_2d.shape
    return x_2d.new_empty((M, two_d // 2))


def silu_and_mul_merged(x: torch.Tensor) -> torch.Tensor:
    """Fast fused SiLU-and-Mul directly on [..., 2*D] tensor without slice views."""
    orig_shape = x.shape
    two_d = orig_shape[-1]
    d = two_d // 2
    out_shape = orig_shape[:-1] + (d,)
    M = x.numel() // two_d if two_d > 0 else 0
    if not torch.compiler.is_compiling() and (M == 0 or d == 0):
        return torch.empty(out_shape, device=x.device, dtype=x.dtype)

    if (
        x.stride(-1) == 1
        and (x.ndim == 2 or x.is_contiguous())
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        x_2d = x if x.ndim == 2 else x.view(M, two_d)
        if torch.compiler.is_compiling() and not torch.is_grad_enabled():
            out = _silu_and_mul_merged_op(x_2d)
            return out if len(out_shape) == 2 else out.view(out_shape)
        out = torch.empty((M, d), device=x.device, dtype=x.dtype)
        block_n = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
        num_warps = 4 if block_n <= 1024 else 8
        grid = (M, triton.cdiv(d, block_n))
        with torch_device_fn.device(x.device):
            _silu_and_mul_merged_kernel[grid](
                x_2d,
                out,
                M,
                d,
                x_2d.stride(0),
                d,
                BLOCK_N=block_n,
                EVEN_N=(d % block_n == 0),
                num_warps=num_warps,
            )
        return out if len(out_shape) == 2 else out.view(out_shape)

    x1, x2 = x[..., :d], x[..., d:]
    return silu_and_mul(x1, x2)


class SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        logger.debug("GEMS SILU_AND_MUL_FORWARD")
        return silu_and_mul_kernel(A, B)

    def backward(ctx, grad_output):
        A, B = ctx.saved_tensors
        logger.debug("GEMS SILU_AND_MUL_BACKWARD")
        grad_A, grad_B = silu_and_mul_grad_kernel(A, B, grad_output)
        return grad_A, grad_B


def silu_and_mul(A, B):
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return SiluAndMul.apply(A, B)

    if (
        A.shape == B.shape
        and A.dtype == B.dtype
        and A.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and A.ndim in (1, 2)
        and A.stride(-1) == 1
        and B.stride(-1) == 1
    ):
        d = A.shape[-1]
        M = A.numel() // d if d > 0 else 0
        if M > 0 and d > 0:
            stride_am = A.stride(0) if A.ndim == 2 else d
            stride_bm = B.stride(0) if B.ndim == 2 else d
            out = torch.empty_like(A, memory_format=torch.contiguous_format)
            block_n = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
            num_warps = 4 if block_n <= 1024 else 8
            grid = (M, triton.cdiv(d, block_n))
            with torch_device_fn.device(A.device):
                _silu_and_mul_2d_kernel[grid](
                    A,
                    B,
                    out,
                    M,
                    d,
                    stride_am,
                    stride_bm,
                    d,
                    BLOCK_N=block_n,
                    EVEN_N=(d % block_n == 0),
                    num_warps=num_warps,
                )
            return out

    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    logger.debug("GEMS SILU_AND_MUL_OUT")
    silu_and_mul_kernel(A, B, out0=out)
    return out
