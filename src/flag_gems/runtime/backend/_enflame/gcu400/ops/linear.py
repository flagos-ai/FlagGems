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

_GRID_CAP = 48
_DSM_BUDGET_BYTES = 917504
_MIN_PROGRAMS_PER_TILE = 24
_WS_MIN_WORK = 1 << 31


def _pow2_ceil(value):
    return 1 << max(0, int(value) - 1).bit_length()


def _clamp_tile(dim, tile, floor=64):
    # Unmasked GCU400 tiles silently miscompute for BLOCK_M in {16, 32} with BLOCK_N >= 256.
    if dim >= tile:
        return tile
    return max(floor, min(tile, _pow2_ceil(dim)))


def _fit_num_stages(
    block_m, block_n, block_k, elem_bytes, num_stages, limit=_DSM_BUDGET_BYTES
):
    while num_stages > 1:
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * num_stages
        if staged <= limit:
            break
        num_stages -= 1
    return num_stages


def _fit_num_stages_with_acc(
    block_m, block_n, block_k, elem_bytes, num_stages, max_stages=4
):
    acc_bytes = block_m * block_n * 4
    for stages in range(min(max_stages, num_stages), 0, -1):
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * stages
        if acc_bytes + staged <= _DSM_BUDGET_BYTES:
            return stages
    return 1


_TILE_LADDER_16BIT = (
    (256, 256, 256, 4),
    (256, 128, 256, 2),
    (128, 256, 256, 2),
    (128, 256, 512, 2),
    (256, 128, 512, 2),
    (128, 128, 128, 2),
)

_SAFE_FALLBACK_CONFIG = (64, 64, 64, 4, 2)


def _masked_safe_tiles(
    block_m, block_n, block_k, num_warps, num_stages, M, N, K, elem_bytes
):
    # GCU400 corrupts masked epilogue tiles wider than 128 on M/N or deeper than 128 on K.
    block_m = min(block_m, 128)
    block_n = min(block_n, 128)
    block_k = min(block_k, 128)
    num_stages = _fit_num_stages(block_m, block_n, block_k, elem_bytes, num_stages)
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even


def _select_config(M, N, K, dtype):
    num_stages = 3
    if K < 128:
        block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 2
    elif M <= 512 and N <= 512 and K <= 512:
        block_m, block_n, block_k, num_warps, num_stages = 64, 128, 128, 1, 2
    elif dtype == torch.float32:
        if M % 256 == 0 and N % 256 == 0 and K % 128 == 0:
            block_m, block_n, block_k, num_warps, num_stages = 256, 256, 128, 4, 2
        else:
            block_m, block_n, block_k, num_warps = 128, 256, 128, 2
    else:
        chosen = None
        for cand_m, cand_n, cand_k, cand_warps in _TILE_LADDER_16BIT:
            block_m = _clamp_tile(M, cand_m)
            block_n = _clamp_tile(N, cand_n)
            block_k = _clamp_tile(K, cand_k, floor=16)
            if M % block_m or N % block_n or K % block_k:
                continue
            num_warps = cand_warps
            chosen = (block_m, block_n, block_k, num_warps)
            programs = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
            if programs >= _MIN_PROGRAMS_PER_TILE:
                break
        if chosen is not None:
            block_m, block_n, block_k, num_warps = chosen
            num_stages = _fit_num_stages_with_acc(
                block_m, block_n, block_k, 2, num_stages
            )
            return block_m, block_n, block_k, num_warps, num_stages, True
        block_m, block_n, block_k, num_warps = 128, 128, 128, 2

    block_m = _clamp_tile(M, block_m)
    block_n = _clamp_tile(N, block_n)
    block_k = _clamp_tile(K, block_k, floor=16)
    if block_n > 256 and block_m < 128:
        block_n = 256
    elem_bytes = 4 if dtype == torch.float32 else 2
    num_stages = _fit_num_stages(block_m, block_n, block_k, elem_bytes, num_stages)
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    if not even:
        return _masked_safe_tiles(
            block_m, block_n, block_k, num_warps, num_stages, M, N, K, elem_bytes
        )
    return block_m, block_n, block_k, num_warps, num_stages, even


@libentry()
@triton.jit
def linear_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    M,
    N,
    K,
    stride_im,
    stride_ik,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_bn,
    BIAS: tl.constexpr,
    EVEN: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tiles = tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N)
    for tile_id in tl.range(
        pid, total_tiles, tl.num_programs(0), warp_specialize=WARP_SPECIALIZE
    ):
        grid_m = tl.cdiv(M, BLOCK_SIZE_M)
        grid_n = tl.cdiv(N, BLOCK_SIZE_N)
        width = GROUP_M * grid_n
        group_id = tile_id // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (tile_id % group_size)
        pid_n = (tile_id % width) // group_size

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if EVEN:
            a_bp = tl.make_block_ptr(
                base=input_ptr,
                shape=(M, K),
                strides=(stride_im, stride_ik),
                offsets=(pid_m * BLOCK_SIZE_M, 0),
                block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
                order=(1, 0),
            )
            b_bp = tl.make_block_ptr(
                base=weight_ptr,
                shape=(K, N),
                strides=(stride_wk, stride_wn),
                offsets=(0, pid_n * BLOCK_SIZE_N),
                block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N),
                order=(1, 0),
            )
            for _ in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
                a = tl.load(a_bp)
                b = tl.load(b_bp)
                accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_SIZE_K))
                b_bp = tl.advance(b_bp, (BLOCK_SIZE_K, 0))
        else:
            offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            input_ptrs = input_ptr + (
                offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik
            )
            weight_ptrs = weight_ptr + (
                offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
            )
            for _ in range(0, K // BLOCK_SIZE_K):
                if EVEN_M:
                    a = tl.load(input_ptrs)
                else:
                    a = tl.load(input_ptrs, mask=(offs_m < M)[:, None], other=0.0)
                if EVEN_N:
                    b = tl.load(weight_ptrs)
                else:
                    b = tl.load(weight_ptrs, mask=(offs_n < N)[None, :], other=0.0)
                accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                input_ptrs += BLOCK_SIZE_K * stride_ik
                weight_ptrs += BLOCK_SIZE_K * stride_wk
            if not EVEN_K:
                k_remaining = K % BLOCK_SIZE_K
                a = tl.load(
                    input_ptrs,
                    mask=(offs_m < M)[:, None] & (offs_k < k_remaining)[None, :],
                    other=0.0,
                )
                b = tl.load(
                    weight_ptrs,
                    mask=(offs_k < k_remaining)[:, None] & (offs_n < N)[None, :],
                    other=0.0,
                )
                accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        output_ptrs = output_ptr + (
            offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        )
        if BIAS:
            if EVEN:
                if WARP_SPECIALIZE:
                    bias_bp = tl.make_block_ptr(
                        base=bias_ptr,
                        shape=(1, N),
                        strides=(N, stride_bn),
                        offsets=(0, pid_n * BLOCK_SIZE_N),
                        block_shape=(1, BLOCK_SIZE_N),
                        order=(1, 0),
                    )
                    bias = tl.load(bias_bp, boundary_check=(1,), padding_option="zero")
                else:
                    bias = tl.load(bias_ptr + offs_n * stride_bn)
            else:
                if EVEN_N:
                    bias = tl.load(bias_ptr + offs_n * stride_bn)
                else:
                    bias = tl.load(
                        bias_ptr + offs_n * stride_bn, mask=offs_n < N, other=0.0
                    )
            accumulator = accumulator + bias
        output = accumulator.to(output_ptr.dtype.element_ty)
        if EVEN_M and EVEN_N:
            tl.store(output_ptrs, output)
        else:
            mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
            tl.store(output_ptrs, output, mask=mask)


def linear(input, weight, bias=None):
    """
    Applies a linear transformation to the incoming data: y = xA^T + b

    Args:
        input: Input tensor of shape (*, in_features) where * means any number of
               additional dimensions, including none.
        weight: Weight tensor of shape (out_features, in_features)
        bias: Bias tensor of shape (out_features), optional

    Returns:
        Output tensor of shape (*, out_features)
    """
    logger.debug("GEMS_ENFLAME_GCU400 LINEAR")

    single_1d = input.dim() == 1
    if single_1d:
        input = input.unsqueeze(0)

    # Flatten batch dimensions: (*, in_features) -> (batch, in_features)
    batch_dims = input.shape[:-1]
    M = 1
    for dim in batch_dims:
        M *= dim
    K = input.shape[-1]  # in_features
    N = weight.shape[0]  # out_features

    input_flat = input.reshape(M, K)
    if (
        input_flat.stride(0) == 0
        or input_flat.stride(1) == 0
        or (input_flat.stride(0) > 1 and input_flat.stride(1) > 1)
    ):
        input_flat = input_flat.contiguous()

    weight_mat = weight
    if (
        weight_mat.stride(0) == 0
        or weight_mat.stride(1) == 0
        or (weight_mat.stride(0) > 1 and weight_mat.stride(1) > 1)
    ):
        weight_mat = weight_mat.contiguous()
    if bias is not None and bias.stride(0) == 0:
        bias = bias.contiguous()

    output = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if M == 0 or N == 0:
        output = output.view(*batch_dims, N)
        return output.squeeze(0) if single_1d else output
    if K == 0:
        if bias is not None:
            output = bias.view(1, N).expand(M, N).contiguous()
        output = output.view(*batch_dims, N)
        return output.squeeze(0) if single_1d else output

    block_m, block_n, block_k, num_warps, num_stages, even = _select_config(
        M, N, K, input.dtype
    )
    warp_specialize = (
        even
        and block_k >= 128
        and (
            (
                input.dtype in (torch.float16, torch.bfloat16)
                and M * N * K >= _WS_MIN_WORK
            )
            or (input.dtype == torch.float32 and block_m == 256 and block_n == 256)
        )
    )
    group_m = 4
    total_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    grid = (min(total_tiles, 24 if warp_specialize else _GRID_CAP),)

    with torch_device_fn.device(input.device):
        try:
            linear_kernel[grid](
                input_flat,
                weight_mat,
                bias if bias is not None else weight_mat,
                output,
                M,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                weight_mat.stride(0),
                weight_mat.stride(1),
                output.stride(0),
                output.stride(1),
                bias.stride(0) if bias is not None else 0,
                BIAS=bias is not None,
                EVEN=even,
                EVEN_M=(M % block_m == 0),
                EVEN_N=(N % block_n == 0),
                EVEN_K=(K % block_k == 0),
                GROUP_M=group_m,
                WARP_SPECIALIZE=warp_specialize,
                BLOCK_SIZE_M=block_m,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=block_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        except triton.runtime.errors.OutOfResources:
            block_m, block_n, block_k, num_warps, num_stages = _SAFE_FALLBACK_CONFIG
            block_m = _clamp_tile(M, block_m)
            block_n = _clamp_tile(N, block_n)
            block_k = _clamp_tile(K, block_k, floor=16)
            even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
            total_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
            grid = (min(total_tiles, _GRID_CAP),)
            linear_kernel[grid](
                input_flat,
                weight_mat,
                bias if bias is not None else weight_mat,
                output,
                M,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                weight_mat.stride(0),
                weight_mat.stride(1),
                output.stride(0),
                output.stride(1),
                bias.stride(0) if bias is not None else 0,
                BIAS=bias is not None,
                EVEN=even,
                EVEN_M=(M % block_m == 0),
                EVEN_N=(N % block_n == 0),
                EVEN_K=(K % block_k == 0),
                GROUP_M=group_m,
                WARP_SPECIALIZE=False,
                BLOCK_SIZE_M=block_m,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=block_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    output = output.view(*batch_dims, N)
    if single_1d:
        output = output.squeeze(0)
    return output
