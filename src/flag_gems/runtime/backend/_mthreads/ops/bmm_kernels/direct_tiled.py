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

"""Workspace-free direct-tiled BMM kernels for exact FlagGems shapes.

The small-M split-K experiments are deliberately absent: they need a
workspace and remained slower than the native implementation.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from ..gemm_common import bmm_gemv_nn, bmm_gemv_nt, strided_gemm_kernel

DIRECT_BM1_BN1_BK32_PATH = "direct_b4_m1_n1_k32_bm1_bn1_bk32"
DIRECT_NN_BM32_BN128_BK32_FP32_K71_PATH = (
    "direct_nn_b4_m495_n5333_k71_bm32_bn128_3xbk32_fp32_tf32x3"
)
DIRECT_NT_BM64_BN128_BK64_FP32_K71_PATH = (
    "direct_nt_b4_m495_n5333_k71_bm64_bn128_bk64_tail16_fp32_tf32x3"
)
DIRECT_NN_BM32_BN128_BK32_F16_K71_PATH = (
    "direct_nn_b4_m495_n5333_k71_bm32_bn128_3xbk32_f16_ieee"
)
DIRECT_NT_BM64_BN128_BK64_F16_K71_PATH = (
    "direct_nt_b4_m495_n5333_k71_bm64_bn128_bk64_tail16_f16_ieee"
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _direct_config(batch, m, n, k, transposed_b):
    """Select a fixed tile from the problem dimensions and input layout."""

    if not 1 <= batch <= 8 or min(m, n, k) <= 0:
        return None
    if m <= 2 and n <= 64 and 1024 <= k <= 4096:
        if transposed_b:
            block_k, warps = (2048, 4) if m == 1 else (4096, 8)
            return ("nt_gemv", 1, 1, min(triton.next_power_of_2(k), block_k), warps)
        block_n, block_k = (4, 4096) if m == 1 else (2, 2048)
        return ("row_gemv", 1, block_n, min(triton.next_power_of_2(k), block_k), 8)

    # Independent row reductions provide enough CTAs when N is too narrow
    # to fill a matrix-multiply tile and K is much longer than M.
    if 16 <= m <= 128 and n <= 4 and 8192 <= k <= 16384:
        return ("row_gemv", 1, 4 if transposed_b else 2, 2048, 8)

    if 64 <= m <= 256 and 64 <= n <= 256 and k <= 64:
        return ("tiled", 64, 64, 64, 4)
    if 1024 <= m <= 16384 and n == 1 and 1024 <= k <= 4096:
        return ("tiled", 64, 16, 64, 4)
    if 32 < m <= 96 and 128 <= n <= 512 and 1024 <= k <= 4096 and transposed_b:
        # The direct kernel keeps the physically contiguous K dimension and
        # masks ragged tails without first copying the NT view.
        return ("tiled", 32, 64, 64, 4)
    if 128 <= m <= 512 and 128 <= n <= 512 and 1024 <= k <= 4096:
        tiles = batch * triton.cdiv(m, 64) * triton.cdiv(n, 128)
        # Use the regular vendor path when an NN launch lacks two waves on
        # the S5000. NT also avoids the cost of materializing the weight.
        if transposed_b or tiles >= 2 * 60:
            return ("tiled", 64, 128, 64, 8)
    return None


@triton.jit
def _bmm_bm1_bn1_bk32_direct_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_ab,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_ob,
):
    """One scalar FP32 reduction per batch item."""

    pid_b = tl.program_id(0)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + pid_b * stride_ab + offs_k * stride_ak).to(tl.float32)
    b = tl.load(b_ptr + pid_b * stride_bb + offs_k * stride_bk).to(tl.float32)
    tl.store(out_ptr + pid_b * stride_ob, tl.sum(a * b, axis=0))


@triton.jit
def _bmm_bm32_bn128_bk32_k71_nn_direct_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact-shape NN kernel for (4, 495, 71) @ (4, 71, 5333).

    Keeping the dimensions and strides compile-time visible is important on
    the current MThreads backend.  Clamping the input edge tiles also removes
    the hot-path M/N load masks; the store mask discards the overlapped prefix
    of a clamped edge tile.
    """

    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    logical_m0 = pid_m * BLOCK_M
    logical_n0 = pid_n * BLOCK_N
    m0 = tl.minimum(logical_m0, 495 - BLOCK_M)
    n0 = tl.minimum(logical_n0, 5333 - BLOCK_N)
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)

    offs_k0 = tl.arange(0, 32)
    a0 = tl.load(a_ptr + pid_b * (495 * 71) + offs_m[:, None] * 71 + offs_k0[None, :])
    b0 = tl.load(
        b_ptr + pid_b * (71 * 5333) + offs_k0[:, None] * 5333 + offs_n[None, :]
    )
    accumulator = tl.dot(a0, b0, input_precision=INPUT_PRECISION)

    offs_k1 = 32 + tl.arange(0, 32)
    a1 = tl.load(a_ptr + pid_b * (495 * 71) + offs_m[:, None] * 71 + offs_k1[None, :])
    b1 = tl.load(
        b_ptr + pid_b * (71 * 5333) + offs_k1[:, None] * 5333 + offs_n[None, :]
    )
    accumulator = tl.dot(a1, b1, acc=accumulator, input_precision=INPUT_PRECISION)

    offs_k2 = 64 + tl.arange(0, 32)
    a2 = tl.load(
        a_ptr + pid_b * (495 * 71) + offs_m[:, None] * 71 + offs_k2[None, :],
        mask=offs_k2[None, :] < 71,
        other=0.0,
    )
    b2 = tl.load(
        b_ptr + pid_b * (71 * 5333) + offs_k2[:, None] * 5333 + offs_n[None, :],
        mask=offs_k2[:, None] < 71,
        other=0.0,
    )
    accumulator = tl.dot(a2, b2, acc=accumulator, input_precision=INPUT_PRECISION)
    tl.store(
        out_ptr + pid_b * (495 * 5333) + offs_m[:, None] * 5333 + offs_n[None, :],
        accumulator,
        mask=(offs_m[:, None] >= logical_m0) & (offs_n[None, :] >= logical_n0),
    )


@triton.jit
def _bmm_bm64_bn128_bk64_k71_nt_direct_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    INPUT_PRECISION: tl.constexpr,
):
    """Exact-shape kernel for the upstream transpose-view B layout."""

    block_m: tl.constexpr = 64
    block_n: tl.constexpr = 128
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    logical_m0 = pid_m * block_m
    logical_n0 = pid_n * block_n
    m0 = tl.minimum(logical_m0, 495 - block_m)
    n0 = tl.minimum(logical_n0, 5333 - block_n)
    offs_m = m0 + tl.arange(0, block_m)
    offs_n = n0 + tl.arange(0, block_n)

    offs_k0 = tl.arange(0, 64)
    a0 = tl.load(a_ptr + pid_b * (495 * 71) + offs_m[:, None] * 71 + offs_k0[None, :])
    # The logical (K, N) view has stride (1, 71).
    b0 = tl.load(b_ptr + pid_b * (71 * 5333) + offs_k0[:, None] + offs_n[None, :] * 71)
    accumulator = tl.dot(a0, b0, input_precision=INPUT_PRECISION)

    offs_k1 = 64 + tl.arange(0, 16)
    a1 = tl.load(
        a_ptr + pid_b * (495 * 71) + offs_m[:, None] * 71 + offs_k1[None, :],
        mask=offs_k1[None, :] < 71,
        other=0.0,
    )
    b1 = tl.load(
        b_ptr + pid_b * (71 * 5333) + offs_k1[:, None] + offs_n[None, :] * 71,
        mask=offs_k1[:, None] < 71,
        other=0.0,
    )
    accumulator = tl.dot(a1, b1, acc=accumulator, input_precision=INPUT_PRECISION)
    tl.store(
        out_ptr + pid_b * (495 * 5333) + offs_m[:, None] * 5333 + offs_n[None, :],
        accumulator,
        mask=(offs_m[:, None] >= logical_m0) & (offs_n[None, :] >= logical_n0),
    )


def _is_upstream_transpose_view(b: torch.Tensor) -> bool:
    return (
        b.ndim == 3
        and b.shape[1] > 1
        and b.shape[2] > 1
        and b.stride(1) == 1
        and b.stride(2) == b.shape[1]
        and b.stride(0) == b.shape[1] * b.shape[2]
    )


def _common_inputs_eligible(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.ndim == 3
        and b.ndim == 3
        and a.shape[0] == b.shape[0] == 4
        and a.shape[2] == b.shape[1]
        and a.dtype == b.dtype
        and a.dtype in _SUPPORTED_DTYPES
        and a.is_contiguous()
        and a.device == b.device
        and a.device.type == "musa"
    )


def dispatch_path(
    a: torch.Tensor, b: torch.Tensor
) -> Optional[str | tuple[str, int, int, int, int]]:
    """Return a regional configuration or a legacy direct path if supported."""

    if (
        a.ndim == 3
        and b.ndim == 3
        and a.shape[0] == b.shape[0]
        and a.shape[2] == b.shape[1]
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.is_contiguous()
        and a.device == b.device
        and a.device.type == "musa"
    ):
        transposed_b = _is_upstream_transpose_view(b)
        if b.is_contiguous() or transposed_b:
            config = _direct_config(
                a.shape[0], a.shape[1], b.shape[2], a.shape[2], transposed_b
            )
            if config is not None:
                return config
    if not _common_inputs_eligible(a, b):
        return None
    shape = (a.shape[0], a.shape[1], b.shape[2], a.shape[2])
    if shape == (4, 1, 1, 32) and b.is_contiguous():
        return DIRECT_BM1_BN1_BK32_PATH
    if shape != (4, 495, 5333, 71):
        return None
    if b.is_contiguous():
        if a.dtype in (torch.float16, torch.bfloat16):
            return DIRECT_NN_BM32_BN128_BK32_F16_K71_PATH
        return DIRECT_NN_BM32_BN128_BK32_FP32_K71_PATH
    if _is_upstream_transpose_view(b):
        if a.dtype in (torch.float16, torch.bfloat16):
            return DIRECT_NT_BM64_BN128_BK64_F16_K71_PATH
        return DIRECT_NT_BM64_BN128_BK64_FP32_K71_PATH
    return None


def output_eligible(
    out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> bool:
    return (
        tuple(out.shape) == (a.shape[0], a.shape[1], b.shape[2])
        and out.dtype == a.dtype
        and out.is_contiguous()
        and out.device == a.device
        and not torch._C._overlaps(out, a)
        and not torch._C._overlaps(out, b)
    )


def launch(
    path: str | tuple[str, int, int, int, int],
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    batch = a.shape[0]
    if isinstance(path, tuple):
        m, n, k = a.shape[1], b.shape[2], a.shape[2]
        algorithm, block_m, block_n, block_k, num_warps = path
        columns = triton.cdiv(n, block_n)
        if algorithm == "tiled":
            strided_gemm_kernel[(columns, triton.cdiv(m, block_m), batch)](
                a,
                b,
                out,
                out,
                1.0,
                0.0,
                *a.stride(),
                *b.stride(),
                0,
                0,
                0,
                *out.stride(),
                M=m,
                N=n,
                K=k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                FUSE_BIAS=False,
                BETA_ZERO=True,
                LINEAR_GRID=False,
                num_warps=num_warps,
                num_stages=1,
                enable_backend_opt=True,
            )
            return
        if algorithm == "nt_gemv":
            kernel = bmm_gemv_nt
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), batch)
        else:
            kernel = bmm_gemv_nn
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), m, batch)
        kernel[grid](
            a,
            b,
            out,
            out,
            1.0,
            0.0,
            *a.stride(),
            *b.stride(),
            0,
            0,
            0,
            *out.stride(),
            M=m,
            N=n,
            K=k,
            BATCH=batch,
            LOGICAL_M=m,
            DEFAULT_BLOCK_N=block_n,
            DEFAULT_BLOCK_K=block_k,
            DEFAULT_WARPS=num_warps,
            FUSE_BIAS=False,
            BETA_ZERO=True,
        )
        return
    if path == DIRECT_BM1_BN1_BK32_PATH:
        _bmm_bm1_bn1_bk32_direct_kernel[(batch,)](
            a,
            b,
            out,
            a.stride(0),
            a.stride(2),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            num_warps=1,
            num_stages=1,
        )
        return
    if path == DIRECT_NN_BM32_BN128_BK32_F16_K71_PATH:
        _bmm_bm32_bn128_bk32_k71_nn_direct_kernel[(42, 16, 4)](
            a,
            b,
            out,
            INPUT_PRECISION="ieee",
            BLOCK_M=32,
            BLOCK_N=128,
            num_warps=4,
            num_stages=1,
            enable_backend_opt=True,
        )
        return
    if path == DIRECT_NN_BM32_BN128_BK32_FP32_K71_PATH:
        _bmm_bm32_bn128_bk32_k71_nn_direct_kernel[(42, 16, 4)](
            a,
            b,
            out,
            INPUT_PRECISION="tf32x3",
            BLOCK_M=32,
            BLOCK_N=128,
            num_warps=4,
            num_stages=1,
            enable_backend_opt=True,
        )
        return
    if path == DIRECT_NT_BM64_BN128_BK64_F16_K71_PATH:
        _bmm_bm64_bn128_bk64_k71_nt_direct_kernel[(42, 8, 4)](
            a,
            b,
            out,
            INPUT_PRECISION="ieee",
            num_warps=8,
            num_stages=1,
            enable_backend_opt=True,
        )
        return
    if path == DIRECT_NT_BM64_BN128_BK64_FP32_K71_PATH:
        _bmm_bm64_bn128_bk64_k71_nt_direct_kernel[(42, 8, 4)](
            a,
            b,
            out,
            INPUT_PRECISION="tf32x3",
            num_warps=16,
            num_stages=1,
            enable_backend_opt=True,
        )
        return
    raise ValueError(f"unknown specialized BMM path: {path}")
