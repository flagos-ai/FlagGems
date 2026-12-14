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

The operator semantics are identical to the common source; only the tile is
retuned for this backend. ``BLOCK_M``/``BLOCK_N`` shrink with the smaller
matrix side so skinny problems do not pad most of the tile away, while square
problems use a 128x128 tile with ``num_warps=2``.

``BLOCK_K`` is pinned at 32 for every dtype. Wider K tiles, or a 128x256 M/N
tile, trigger a dot-pipeline defect on this backend that silently corrupts
whole warp-slice row ranges of the output (intermittently, and more often as
the workload grows); the 32-wide tile is the only width stable across the
measured shape/dtype matrix. The ``K % BLOCK_K`` mask still zero-fills the
tail of a reduction that is not a multiple of 32.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import broadcastable_to, libentry

logger = logging.getLogger(__name__)


@triton.jit
def _matmul_bias_activation_tile(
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
    pid_m,
    pid_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """One BLOCK_SIZE_M x BLOCK_SIZE_N output tile of the fused GEMM."""
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N),
            other=0.0,
        )
        accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    bias = tl.load(bias_ptr + offs_bn * stride_bias, mask=offs_bn < N, other=0.0)
    accumulator = accumulator + bias[None, :]

    # ReLU via the synthesized-zero form: a rank-0 constant second operand is a
    # separate lowering that differs on NaN/-Inf, while this shape is identical
    # for every finite input.
    accumulator = tl.maximum(accumulator, accumulator * 0.0)

    tl.store(c_ptrs, accumulator.to(bias.dtype), mask=c_mask)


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
    FLAT: tl.constexpr,
):
    # Default two-axis launch: tile (program_id(0), program_id(1)).
    #
    # FLAT covers the shapes the two-axis grid cannot express. The backend caps
    # grid.y (and grid.z) at 255, so the launch dies with "OutOfResources:
    # grid.y" as soon as ceil(N / BLOCK_SIZE_N) exceeds 255 -- e.g. M=1, N=4096
    # picks the 16-wide tile and asks for 256 programs on y. In that case the
    # tile list is flattened onto grid.x, with a stride loop for the tile counts
    # that also exceed the 65535 cap of grid.x.
    if FLAT:
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_tiles = tl.cdiv(M, BLOCK_SIZE_M) * num_pid_n
        for tile_id in tl.range(tl.program_id(0), num_tiles, tl.num_programs(0)):
            _matmul_bias_activation_tile(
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
                tile_id // num_pid_n,
                tile_id % num_pid_n,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
            )
    else:
        _matmul_bias_activation_tile(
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
            tl.program_id(0),
            tl.program_id(1),
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
        )


# K tile width. 32 is the only width whose dot stays numerically stable on this
# backend; see the module docstring for the corruption that wider tiles hit.
_BLOCK_K = 32

# Launch limits of this backend (CU_DEVICE_MAX_GRID_SIZE / hardware cap on the
# non-leading axes); the tile grid is flattened whenever it would exceed them.
_GRID_X_LIMIT = 65535
_GRID_YZ_LIMIT = 255


def _config(M, N, K, dtype):
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for a shape.

    M/N tiles shrink with the smaller matrix side so skinny problems keep most
    of the tile useful; K is pinned to a stable single-stage 32-wide tile.
    """
    small_side = min(M, N)
    if small_side <= 16:
        block_size_m = block_size_n = 16
    elif small_side <= 32:
        block_size_m = block_size_n = 32
    elif small_side <= 64:
        block_size_m = block_size_n = 64
    else:
        block_size_m = block_size_n = 128
    return block_size_m, block_size_n, _BLOCK_K, 2, 1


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
    if input.stride(0) > 1 and input.stride(1) > 1:
        input = input.contiguous()
    if weight.stride(0) > 1 and weight.stride(1) > 1:
        weight = weight.contiguous()
    if bias.dim() > 1:
        bias = bias.reshape(-1)
    out = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if M == 0 or N == 0 or K == 0:
        return out

    block_size_m, block_size_n, block_size_k, num_warps, num_stages = _config(
        M, N, K, input.dtype
    )
    grid_m = triton.cdiv(M, block_size_m)
    grid_n = triton.cdiv(N, block_size_n)
    # Keep the two-axis launch (and its measured latency) whenever the hardware
    # limits allow it; only the overflowing shapes take the flattened path.
    if grid_m <= _GRID_X_LIMIT and grid_n <= _GRID_YZ_LIMIT:
        grid = (grid_m, grid_n)
        flat = False
    else:
        num_tiles = grid_m * grid_n
        grid = (min(num_tiles, _GRID_X_LIMIT),)
        flat = True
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
        FLAT=flat,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
