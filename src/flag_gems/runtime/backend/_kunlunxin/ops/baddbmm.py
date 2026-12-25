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
from flag_gems.utils import triton_lang_extension as ext

from .mul import mul

logger = logging.getLogger(__name__)


# Fused batch-GEMM + bias/alpha/beta epilogue.
#
# XPU (kunlunxin) closure 2026-08-17: the previous forward path delegated to the
# bmm() kernel + a separate epilogue kernel (2 launches + 1 intermediate
# tensor). That path (a) rounds the GEMM result to the input dtype BEFORE
# applying alpha/beta/bias, which is numerically wrong for bf16 (double
# rounding, amplified up to ~0.5 relative error when alpha == 100), and (b)
# inherited the bmm kernel's 256x256x256-tile uni_sram compile failures for
# several test shapes. We use a single fused kernel styled after the addmm/mm
# XPU closure kernels (GROUP_M L2 swizzle, dtype-dependent reduction tile, no
# @autotune): bounded heuristics avoid the per-shape re-tuning that previously
# measured ~137ms on 4096^3.
#
# XPU tile probe 2026-12-10 (P800, five core shapes x fp16/bf16, direct
# do_bench medians, native torch.ops.aten.baddbmm.out as the ruler): the five
# core shapes are all tile-aligned, and the always-masked loads of the closure
# kernel cost ~1.3x on the large GEMMs. The kernel therefore gets an unmasked
# fast path (`EVEN`) with the backend block-load hints
# (tl.max_contiguous/tl.multiple_of), mirroring mm's aligned path; ragged
# shapes keep the original always-masked scheme. Measured limits on this
# compiler stack (wrong values, caught against the native result): a 512-row
# M tile with the block-load hints, and any BK=512 tile. TILE_M is therefore
# capped at 256, TILE_K at 256, and the hint width at 256. Picked per case:
#   fp16 4096^3 B=16 9.87 -> 9.29 ms (0.79x -> 0.84x native),
#   bf16 4096^3 B=16 24.41 -> 20.93 ms (0.82x -> 0.96x native),
#   fp16 384^3 B=16  0.036 -> 0.0275 ms (1.05x -> 1.38x native).
# bf16 prefers one pipeline stage at BK=256 (two stages collapse to ~0.56x)
# and never a 512-wide tile, hence the dtype split in _even_config.
_TILE_HINT_MAX = 256


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    bias,
    O,
    alpha,
    beta,
    M,
    N,
    K,
    batch_stride_a,
    batch_stride_b,
    batch_stride_o,
    bias_batch_stride,
    bias_M_stride,
    bias_N_stride,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    HINT_M: tl.constexpr,
    HINT_N: tl.constexpr,
):
    # batch offsets
    pid_z = ext.program_id(1)
    A += pid_z * batch_stride_a
    B += pid_z * batch_stride_b
    bias += pid_z * bias_batch_stride
    O += pid_z * batch_stride_o

    pid = ext.program_id(0)
    grid_m = tl.cdiv(M, TILE_M)
    grid_n = tl.cdiv(N, TILE_N)
    # re-order program ID for better L2 reuse along the N dimension
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_am = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_bn = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)
    if EVEN:
        # Every tile is complete (the launcher proved M/N/K divisible), so the
        # block-load hints are truthful and no load needs a mask. The hint
        # width is clamped to 256: the backend's block-load lowering
        # miscompiles wider hints together with a 512-row tile.
        a_rows = tl.max_contiguous(tl.multiple_of(offs_am, HINT_M), HINT_M)
        b_cols = tl.max_contiguous(tl.multiple_of(offs_bn, HINT_N), HINT_N)
    else:
        a_rows = offs_am
        b_cols = offs_bn
    a_ptrs = A + a_rows[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + b_cols[None, :]

    accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    if EVEN:
        for _ in range(0, K // TILE_K):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            accumulator += tl.dot(a, b, allow_tf32=False)
            a_ptrs += TILE_K
            b_ptrs += TILE_K * N
    else:
        for k in range(0, tl.cdiv(K, TILE_K)):
            a = tl.load(
                a_ptrs,
                mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * TILE_K),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K - k * TILE_K) & (offs_bn[None, :] < N),
                other=0.0,
            )
            accumulator += tl.dot(a, b, allow_tf32=False)
            a_ptrs += TILE_K
            b_ptrs += TILE_K * N

    bias_ptrs = (
        bias + offs_am[:, None] * bias_M_stride + offs_bn[None, :] * bias_N_stride
    )
    c_ptrs = O + offs_am[:, None] * N + offs_bn[None, :]
    # tl.store converts to the output pointer dtype; the .out variant may use
    # an fp32 output with fp16/bf16 inputs and an input-dtype bias.
    if EVEN:
        out = accumulator * alpha + tl.load(bias_ptrs) * beta
        tl.store(c_ptrs, out)
    else:
        c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
        out = accumulator * alpha + tl.load(bias_ptrs, mask=c_mask, other=0.0) * beta
        tl.store(c_ptrs, out, mask=c_mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _baddbmm_scalar_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
    bias_batch_stride: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    a = tl.load(A + pid_b * BLOCK_K + offsets)
    b = tl.load(B + pid_b * BLOCK_K + offsets)
    dot = tl.sum(a.to(tl.float32) * b.to(tl.float32), axis=0)
    bi = tl.load(bias + pid_b * bias_batch_stride).to(tl.float32)
    tl.store(O + pid_b, alpha * dot + beta * bi)


def _even_config(M, N, K, dtype):
    """Tiles for the unmasked fast path, or None when it does not apply."""
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if K % 256 == 0:
        tile_k = 256
    elif K % 128 == 0:
        tile_k = 128
    else:
        return None
    if dtype == torch.bfloat16:
        # bf16 collapses with a 512-wide tile and with num_stages >= 2 at
        # BK=256 on this backend.
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 16, 8, 1
    elif max(M, N) <= 512:
        tile_m, tile_n, group_m, num_warps, num_stages = 128, 128, 8, 4, 2
    elif max(M, N) <= 1024:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 8, 8, 2
    elif N % 512 == 0 and tile_k == 256:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 512, 8, 8, 2
    else:
        tile_m, tile_n, group_m, num_warps, num_stages = 256, 256, 16, 8, 2
    if M % tile_m or N % tile_n:
        return None
    return tile_m, tile_n, tile_k, group_m, num_warps, num_stages, True


def _masked_config(M, N, K, dtype):
    """The original always-masked scheme; handles every ragged shape."""
    tile_m = 128 if M <= 512 else 256
    tile_n = 128 if N <= 512 else 256
    tile_k = 256 if dtype == torch.float16 else 128
    num_warps = 4 if (M <= 512 and N <= 512) else 8
    return tile_m, tile_n, tile_k, 8, num_warps, 3, False


def _direct_baddbmm(A, B, bias, alpha, beta, out=None):
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    B = B.contiguous()
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    if M == 1 and N == 1 and K == 32:
        bias_view = bias.broadcast_to((batch, M, N))
        with torch_device_fn.device(A.device):
            _baddbmm_scalar_kernel[(batch,)](
                A,
                B,
                out,
                bias_view,
                alpha,
                beta,
                bias_batch_stride=bias_view.stride(0),
                BLOCK_K=32,
            )
        return out

    bias = bias.broadcast_to((batch, M, N))
    config = _even_config(M, N, K, A.dtype) or _masked_config(M, N, K, A.dtype)
    tile_m, tile_n, tile_k, group_m, num_warps, num_stages, even = config
    grid = (triton.cdiv(M, tile_m) * triton.cdiv(N, tile_n), batch)
    with torch_device_fn.device(A.device):
        baddbmm_kernel[grid](
            A,
            B,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            A.stride(0),
            B.stride(0),
            out.stride(0),
            bias.stride(0),
            bias.stride(1),
            bias.stride(2),
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
            GROUP_M=group_m,
            EVEN=even,
            HINT_M=min(tile_m, _TILE_HINT_MAX),
            HINT_N=min(tile_n, _TILE_HINT_MAX),
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def _chunked_bmm(lhs, rhs, scale):
    batch, M, N = lhs.shape[0], lhs.shape[1], rhs.shape[2]
    bias = torch.zeros((batch, M, N), dtype=lhs.dtype, device=lhs.device)
    return _direct_baddbmm(lhs, rhs, bias, scale, 0.0)


class BaddbmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_FORWARD")

        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta

        return _direct_baddbmm(A, B, bias, alpha, beta)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN BADDBMM_BACKWARD")
        A, B, bias = ctx.saved_tensors

        grad_A = None
        grad_B = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_bias = compute_bias_grad(grad_output, ctx.beta, bias)
        if ctx.needs_input_grad[1]:
            grad_A = compute_A_grad(grad_output, B, ctx.alpha)
        if ctx.needs_input_grad[2]:
            grad_B = compute_B_grad(A, grad_output, ctx.alpha)

        return grad_bias, grad_A, grad_B, None, None


def compute_bias_grad(d_output, beta, bias):
    grad_bias = mul(d_output, beta)
    if grad_bias.shape != bias.shape:
        # Sum over broadcasted dimensions
        while grad_bias.dim() > bias.dim():
            grad_bias = grad_bias.sum(dim=0)
        for i in range(bias.dim()):
            if bias.shape[i] == 1 and grad_bias.shape[i] > 1:
                grad_bias = grad_bias.sum(dim=i, keepdim=True)
    return grad_bias.view(bias.shape)


def compute_A_grad(d_output, B, alpha):
    output_dtype = B.dtype
    B_T = B.transpose(1, 2)
    if output_dtype in (torch.float16, torch.bfloat16):
        B_T = B_T.to(torch.float32)
        d_output = d_output.to(torch.float32)
    grad_A = _chunked_bmm(d_output, B_T, alpha)
    return grad_A.to(output_dtype)


def compute_B_grad(A, d_output, alpha):
    output_dtype = A.dtype
    A_T = A.transpose(1, 2)
    if output_dtype in (torch.float16, torch.bfloat16):
        A_T = A_T.to(torch.float32)
        d_output = d_output.to(torch.float32)
    grad_B = _chunked_bmm(A_T, d_output, alpha)
    return grad_B.to(output_dtype)


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN BADDBMM")
    return BaddbmmFunction.apply(bias, A.contiguous(), B.contiguous(), beta, alpha)


def baddbmm_(self, batch1, batch2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN BADDBMM_")
    # In-place on the bias: write directly into self via the vendor-tuned out
    # variant, avoiding the generic addmm_+copy_ style path (the previous
    # generic baddbmm_ chained the generic baddbmm + copy_, which crashed in
    # bmm's 256-tile uni_sram compile on this backend).
    return baddbmm_out(self, batch1, batch2, beta=beta, alpha=alpha, out=self)


def baddbmm_out(bias, A, B, beta=1.0, alpha=1.0, *, out):
    output_shape = (A.shape[0], A.shape[1], B.shape[2])
    if tuple(out.shape) != output_shape:
        out.resize_(output_shape)
    return _direct_baddbmm(A, B, bias, alpha, beta, out=out)
