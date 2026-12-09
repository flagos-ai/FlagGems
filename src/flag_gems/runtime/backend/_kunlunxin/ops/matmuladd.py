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

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry
from flag_gems.utils import triton_lang_extension as tle

from .add import add
from .clone import clone
from .mm import mm

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "K",
        "stride_am",
        "stride_ak",
        "stride_bk",
        "stride_bn",
        "stride_cm",
        "stride_cn",
        "stride_bias_m",
        "stride_bias_n",
    ]
)
def matmuladd_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias_m,
    stride_bias_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tle.program_id(0)
    pid_n = tle.program_id(1)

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

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    bias_ptrs = (
        bias_ptr + stride_bias_m * offs_cm[:, None] + stride_bias_n * offs_cn[None, :]
    )
    bias_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)

    accumulator = accumulator + bias

    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, accumulator, mask=bias_mask)


@libentry()
@triton.jit
def add_bias_strided_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_bias_m: tl.constexpr,
    stride_bias_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tle.program_id(0)
    pid_n = tle.program_id(1)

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

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    bias_ptrs = (
        bias_ptr + stride_bias_m * offs_cm[:, None] + stride_bias_n * offs_cn[None, :]
    )
    bias_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)

    accumulator = accumulator + bias

    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, accumulator, mask=bias_mask)


def _matmuladd(input, other, bias, out=None):
    assert input.shape[1] == other.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (input.shape[0], other.shape[1])
    ), "Incompatible input shape"
    M, K = input.shape
    _, N = other.shape
    if out is not None:
        assert out.shape == (M, N), "Incompatible output shape"
    if K == 0:
        # matmul over an empty reduction is zero, leaving just the bias.
        if out is None:
            out = torch.empty((M, N), device=input.device, dtype=input.dtype)
        if out.numel() != 0:
            copy_(out, bias.broadcast_to((M, N)))
        return out

    bias = bias.broadcast_to((M, N))

    # Large regular GEMMs use the vendor mm kernel plus a broadcast add.
    large_regular = (
        M >= 2048
        and N >= 2048
        and K >= 64
        and M % 64 == 0
        and N % 64 == 0
        and K % 64 == 0
        and input.is_contiguous()
        and other.is_contiguous()
        and bias.dtype == input.dtype
    )
    if large_regular:
        res = add(mm(input, other), bias)
        if out is None:
            return res
        copy_(out, res)
        return out

    if not input.is_contiguous():
        input = clone(input, memory_format=torch.contiguous_format)
    if not other.is_contiguous():
        other = clone(other, memory_format=torch.contiguous_format)
    if out is None:
        out = torch.empty((M, N), device=input.device, dtype=input.dtype)

    # Tile sizes for the tiled kernel; BLOCK_N <= 256.
    if M <= 512 and N <= 512:
        _bm = _bn = _bk = 128
        _warps = 4
    elif M <= 1024 and N <= 1024:
        _bm, _bn = 128, 256
        _bk = 128
        _warps = 8
    else:
        _bm = 256 if M > 512 else 128
        _bn = 256 if N > 512 else 128
        _bk = 128
        _warps = 8

    grid = (triton.cdiv(M, _bm), triton.cdiv(N, _bn))
    with torch_device_fn.device(input.device):
        row_bias = bias.stride(0) == 0 or M == 1
        kernel = matmuladd_kernel if row_bias else add_bias_strided_kernel
        kernel[grid](
            input,
            other,
            out,
            bias,
            M,
            N,
            K,
            input.stride(0),
            input.stride(1),
            other.stride(0),
            other.stride(1),
            out.stride(0),
            out.stride(1),
            bias.stride(0),
            bias.stride(1),
            BLOCK_SIZE_M=_bm,
            BLOCK_SIZE_N=_bn,
            BLOCK_SIZE_K=_bk,
            num_warps=_warps,
            num_stages=3,
        )
    return out


def matmuladd(input, other, bias):
    """
    Matrix multiplication with addition: output = matmul(input, other) + bias
    """
    logger.debug("GEMS_KUNLUNXIN MATMULADD")
    return _matmuladd(input, other, bias)
