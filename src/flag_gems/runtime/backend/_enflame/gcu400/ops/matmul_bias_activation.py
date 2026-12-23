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
"""GCU400 implementation of the fused ``matmul + bias + ReLU`` operator.

The kernel walks the output tile space with a persistent grid capped at one
full GCU400 wave (48 programs), swizzled in column groups for operand reuse.
When every dimension divides the tile it runs the mask-free block_ptr path
(DTE-friendly); otherwise it falls back to a masked raw-pointer path whose
tile is capped at 128x128x128, where the masked epilogue and dot lowering stay
exact on this backend.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import broadcastable_to, libentry

logger = logging.getLogger(__name__)

# One full GCU400 wave (4 DIEs x 6 SIPs x 2 programs), matching the sibling
# persistent GEMM kernels.
_GRID_CAP = 48


@libentry()
@triton.jit
def matmul_bias_activation_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_K2: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
):
    num_programs = tl.num_programs(0)
    grid_m = tl.cdiv(M, BLOCK_SIZE_M)
    grid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_tiles = grid_m * grid_n
    for tile_id in tl.range(tl.program_id(0), num_tiles, num_programs):
        width = GROUP_M * grid_n
        group_id = tile_id // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (tile_id % group_size)
        pid_n = (tile_id % width) // group_size

        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if EVEN:
            a0 = tl.make_block_ptr(
                base=a_ptr,
                shape=(M, K),
                strides=(stride_am, stride_ak),
                offsets=(pid_m * BLOCK_SIZE_M, 0),
                block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
                order=(1, 0),
            )
            b0 = tl.make_block_ptr(
                base=b_ptr,
                shape=(K, N),
                strides=(stride_bk, stride_bn),
                offsets=(0, pid_n * BLOCK_SIZE_N),
                block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N),
                order=(1, 0),
            )
            if BLOCK_SIZE_K2 > 0:
                a1 = tl.make_block_ptr(
                    base=a_ptr,
                    shape=(M, K),
                    strides=(stride_am, stride_ak),
                    offsets=(pid_m * BLOCK_SIZE_M, BLOCK_SIZE_K),
                    block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K2),
                    order=(1, 0),
                )
                b1 = tl.make_block_ptr(
                    base=b_ptr,
                    shape=(K, N),
                    strides=(stride_bk, stride_bn),
                    offsets=(BLOCK_SIZE_K, pid_n * BLOCK_SIZE_N),
                    block_shape=(BLOCK_SIZE_K2, BLOCK_SIZE_N),
                    order=(1, 0),
                )
                accumulator = tl.dot(
                    tl.load(a0), tl.load(b0), allow_tf32=False
                ) + tl.dot(tl.load(a1), tl.load(b1), allow_tf32=False)
            else:
                for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                    a = tl.load(a0)
                    b = tl.load(b0)
                    accumulator += tl.dot(a, b, allow_tf32=False)
                    a0 = tl.advance(a0, (0, BLOCK_SIZE_K))
                    b0 = tl.advance(b0, (BLOCK_SIZE_K, 0))
        else:
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )
            for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                k_remaining = K - k * BLOCK_SIZE_K
                a = tl.load(
                    a_ptrs,
                    mask=(offs_am[:, None] < M) & (offs_k[None, :] < k_remaining),
                    other=0.0,
                )
                b = tl.load(
                    b_ptrs,
                    mask=(offs_k[:, None] < k_remaining) & (offs_bn[None, :] < N),
                    other=0.0,
                )
                accumulator += tl.dot(a, b, allow_tf32=False)
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk

        c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
        if EVEN:
            bias = tl.load(bias_ptr + offs_bn * stride_bias)
        else:
            bias = tl.load(
                bias_ptr + offs_bn * stride_bias, mask=offs_bn < N, other=0.0
            )
        accumulator = accumulator + bias[None, :]
        # ReLU via the synthesized-zero form: a rank-0 constant second operand is a
        # separate lowering that differs on NaN/-Inf, while this shape is identical
        # for every finite input.
        accumulator = tl.maximum(accumulator, accumulator * 0.0)

        c = accumulator.to(c_ptr.dtype.element_ty)
        if EVEN:
            tl.store(c_ptrs, c)
        else:
            tl.store(c_ptrs, c, mask=(offs_am[:, None] < M) & (offs_bn[None, :] < N))


_CONFIG_CACHE = {}


def _masked_tile(M, N, K):
    """Tile for the masked fallback, capped at 128x128x128 for exact lowering."""
    small_side = min(M, N)
    if small_side <= 16:
        block_size_m = block_size_n = 16
    elif small_side <= 32:
        block_size_m = block_size_n = 32
    elif small_side <= 64:
        block_size_m = block_size_n = 64
    else:
        block_size_m = block_size_n = 128
    block_size_k = 16
    limit = min(max(int(K), 1), 128)
    while block_size_k * 2 <= limit:
        block_size_k *= 2
    return block_size_m, block_size_n, block_size_k, 2, 2, 16, 0


def _split_k_tiles(K):
    """Return (BLOCK_K, BLOCK_K2, ok) for the small-band mask-free path."""
    if K in (128, 256, 512):
        return K, 0, True
    if 256 < K <= 512:
        tail = K - 256
        if tail >= 16 and (tail & (tail - 1)) == 0:
            return 256, tail, True
    if K > 512 and K % 128 == 0:
        return 128, 0, True
    return 128, 0, False


def _select_config(M, N, K, dtype):
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, GROUP_M, K2)."""
    key = (M, N, K, dtype)
    config = _CONFIG_CACHE.get(key)
    if config is not None:
        return config
    small_side = min(M, N)
    big_side = max(M, N)
    if small_side > 64 and dtype == torch.float32:
        if big_side <= 512:
            block_k, block_k2, k_ok = _split_k_tiles(K)
            if k_ok and M % 64 == 0 and N % 128 == 0:
                config = (64, 128, block_k, 2, 2, 16, block_k2)
            else:
                config = _masked_tile(M, N, K)
        elif big_side <= 1024:
            if M % 256 == 0 and N % 128 == 0 and K % 128 == 0:
                config = (256, 128, 128, 2, 3, 16, 0)
            else:
                config = _masked_tile(M, N, K)
        elif M % 256 == 0 and N % 128 == 0 and K % 256 == 0:
            config = (256, 128, 256, 2, 2, 12, 0)
        else:
            config = _masked_tile(M, N, K)
    elif small_side > 64 and dtype != torch.float32:
        if big_side > 1024:
            if M % 128 == 0 and N % 256 == 0 and K % 512 == 0:
                config = (
                    128,
                    256,
                    512,
                    2,
                    2,
                    12 if big_side >= 4096 else 16,
                    0,
                )
            else:
                config = _masked_tile(M, N, K)
        elif big_side > 512:
            if M % 128 == 0 and N % 256 == 0 and K % 256 == 0:
                config = (128, 256, 256, 2, 3, 16, 0)
            else:
                config = _masked_tile(M, N, K)
        elif M % 64 == 0 and N % 128 == 0:
            block_k, block_k2, k_ok = _split_k_tiles(K)
            if k_ok:
                config = (64, 128, block_k, 2, 2, 16, block_k2)
            else:
                config = _masked_tile(M, N, K)
        else:
            config = _masked_tile(M, N, K)
    elif small_side <= 16:
        config = (16, 16, 32, 2, 1, 16, 0)
    elif small_side <= 32:
        config = (32, 32, 32, 2, 1, 16, 0)
    elif small_side <= 64:
        config = (64, 64, 32, 2, 1, 16, 0)
    else:
        config = (128, 128, 32, 2, 1, 16, 0)
    _CONFIG_CACHE[key] = config
    return config


def matmul_bias_activation(input, weight, bias):
    """Fused matmul + bias + ReLU activation.

    Args:
        input: Input tensor of shape (M, K)
        weight: Weight matrix of shape (K, N)
        bias: Bias vector of shape (N,) or (1, N)

    Returns:
        Output tensor of shape (M, N) with ReLU activation applied
    """
    assert input.shape[1] == weight.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (input.shape[0], weight.shape[1])
    ), "Incompatible input shape"
    M, K = input.shape
    _, N = weight.shape

    logger.debug("GEMS_ENFLAME_GCU400 MATMUL_BIAS_ACTIVATION")
    if input.stride(1) != 1:
        input = input.contiguous()
    if weight.stride(1) != 1:
        weight = weight.contiguous()
    if bias.dim() > 1:
        bias = bias.reshape(-1)
    out = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if M == 0 or N == 0 or K == 0:
        return out

    (
        block_size_m,
        block_size_n,
        block_size_k,
        num_warps,
        num_stages,
        group_m,
        block_size_k2,
    ) = _select_config(M, N, K, input.dtype)
    if block_size_k2 > 0:
        k_ok = K == block_size_k + block_size_k2
    else:
        k_ok = K % block_size_k == 0
    even = (
        M % block_size_m == 0
        and N % block_size_n == 0
        and k_ok
        and input.stride(0) > 0
        and weight.stride(0) > 0
    )
    num_tiles = triton.cdiv(M, block_size_m) * triton.cdiv(N, block_size_n)
    grid = (min(num_tiles, _GRID_CAP),)
    matmul_bias_activation_kernel[grid](
        input,
        weight,
        bias,
        out,
        M,
        N,
        K,
        input.stride(0),
        input.stride(1),
        weight.stride(0),
        weight.stride(1),
        bias.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        BLOCK_SIZE_K2=block_size_k2,
        GROUP_M=group_m,
        EVEN=even,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
