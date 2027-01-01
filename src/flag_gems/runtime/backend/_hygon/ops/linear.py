# Copyright 2026, The FlagOS Contributors.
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
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.reduction_helpers import contiguous_cast, copy_to, fill_scalar_

logger = logging.getLogger(__name__)

# Linear.cpp changed its nD addmm selection in PyTorch 2.10. Bias broadcasting
# follows that selection (2D addmm or the unflattened matmul result).
_LINEAR_BIAS_FUSION_V2 = tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 10)
_LINEAR_FORCE_FLATTEN = os.environ.get("TORCH_LINEAR_FLATTEN_3D") == "1"

# Element guard below the int32 address limit, keeping block padding headroom.
_INT32_SAFE_ELEMENTS = 1 << 30


@triton.jit
def _aligned_group(left, right, acc):
    # SM90 aligns each group before normalizing the product significands.
    ea = tl.abs(left).to(tl.int32, bitcast=True) >> 23
    eb = tl.abs(right).to(tl.int32, bitcast=True) >> 23
    ec = tl.abs(acc).to(tl.int32, bitcast=True) >> 23
    products = left[:, None, :] * right[None, :, :]
    ep = ea[:, None, :] + eb[None, :, :] - 127
    exponent = tl.maximum(ec, tl.max(tl.where(products == 0.0, 0, ep), 2))
    # Retain two guard bits and truncate the group result toward zero.
    unit = ((tl.maximum(26, tl.minimum(exponent, 254)) - 25) << 23).to(
        tl.float32, bitcast=True
    )
    scale = 1.0 / unit
    total = tl.sum((products * scale[:, :, None]).to(tl.int32), 2)
    total += (acc * scale).to(tl.int32)
    rounded = total.to(tl.float32)
    overshoot = tl.abs(rounded.to(tl.int32)) > tl.abs(total)
    bits = rounded.to(tl.int32, bitcast=True) - overshoot.to(tl.int32)
    result = bits.to(tl.float32, bitcast=True) * unit
    ordinary = acc + tl.sum(products, 2)
    return tl.where(
        (exponent >= 26) & (exponent < 254) & (tl.abs(ordinary) < float("inf")),
        result,
        ordinary,
    )


@triton.jit
def _replay_linear_kernel(
    X,
    W,
    Bias,
    Y,
    M,
    N,
    K,
    stride_im,
    stride_ik,
    stride_bm,
    stride_bn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (tl.program_id(1) * 4 + tl.arange(0, 4)).to(tl.int64)
    acc = tl.zeros((BLOCK_M, 4), tl.float32)
    for group in range(0, tl.cdiv(K, 16)):
        kk = group * 16 + tl.arange(0, 16)
        a = tl.load(
            X + rows[:, None] * stride_im + kk[None, :] * stride_ik,
            (rows[:, None] < M) & (kk[None, :] < K),
            0.0,
        ).to(tl.float32)
        b = tl.load(
            W + cols[:, None] * K + kk[None, :],
            (cols[:, None] < N) & (kk[None, :] < K),
            0.0,
        ).to(tl.float32)
        acc = _aligned_group(a, b, acc)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if HAS_BIAS:
        acc += tl.load(
            Bias + rows[:, None] * stride_bm + cols[None, :] * stride_bn, mask, 0.0
        ).to(tl.float32)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("linear"),
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    warmup=5,
    rep=10,
)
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
    stride_bm,
    stride_bn,
    # MODE selects bias layout and index width to keep the kernel signature small:
    # 0 no bias/int32, 1 1D bias/int32, 2 row bias/int32,
    # 3 no bias/int64, 4 1D bias/int64, 5 row bias/int64.
    MODE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """
    Linear kernel: y = x @ W^T + b
    - input: (M, K) where M is batch size (flattened), K is in_features
    - weight: (N, K) where N is out_features
    - bias: (N,) or broadcast (M, N) optional
    - output: (M, N)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    if MODE >= 3:
        offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    else:
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    input_ptrs = input_ptr + (offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik)

    weight_ptrs = weight_ptr + (
        offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    )

    acc_dtype: tl.constexpr = (
        tl.float64 if input_ptr.dtype.element_ty == tl.float64 else tl.float32
    )
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

    input_mask_m = offs_m < M
    weight_mask_n = offs_n < N

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        mask_k = offs_k < (K - k * BLOCK_SIZE_K)

        a = tl.load(input_ptrs, mask=input_mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(
            weight_ptrs, mask=mask_k[:, None] & weight_mask_n[None, :], other=0.0
        )

        accumulator += tl.dot(a, b, allow_tf32=False)

        input_ptrs += BLOCK_SIZE_K * stride_ik
        weight_ptrs += BLOCK_SIZE_K * stride_wk

    output_ptrs = output_ptr + (
        offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )
    output_mask = input_mask_m[:, None] & weight_mask_n[None, :]

    if MODE == 2 or MODE == 5:
        bias_ptrs = bias_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn
        bias = tl.load(bias_ptrs, mask=output_mask, other=0.0)
        accumulator = accumulator + bias
    elif MODE == 1 or MODE == 4:
        bias = tl.load(bias_ptr + offs_n, mask=weight_mask_n, other=0.0)
        accumulator = accumulator + bias

    output = accumulator.to(output_ptr.dtype.element_ty)
    tl.store(output_ptrs, output, mask=output_mask)


def _validate_linear_inputs(input, weight, bias):
    """Check the shared linear host contract before shape arithmetic or launch."""
    if input.ndim < 1 or weight.ndim != 2:
        raise RuntimeError("linear expects an input of rank >= 1 and a matrix weight")
    if input.dtype != weight.dtype or input.device != weight.device:
        raise RuntimeError(
            "linear input and weight must have the same dtype and device"
        )
    if bias is not None and (bias.dtype != input.dtype or bias.device != input.device):
        raise RuntimeError("linear bias must have the input dtype and device")
    K = input.shape[-1]
    if weight.shape[1] != K:
        raise RuntimeError(f"weight {tuple(weight.shape)} is not an (N, {K}) matrix")
    N = weight.shape[0]
    return K, N


def _linear_bias_shape(bias, input, N):
    """Broadcast target selected by native linear for this input and bias."""
    if bias.ndim <= 1:
        return (N,)
    if _LINEAR_BIAS_FUSION_V2:
        flat_bias = bias.is_contiguous() and sum(size != 1 for size in bias.shape) == 1
        flatten = flat_bias and (input.is_contiguous() or _LINEAR_FORCE_FLATTEN)
    else:
        flatten = input.ndim == 3 and (input.is_contiguous() or _LINEAR_FORCE_FLATTEN)
    if flatten:
        return (math.prod(input.shape[:-1]), N)
    return (*input.shape[:-1], N)


def _prepare_linear_bias(bias, input, N):
    if bias is None:
        return None
    # Common path: a contiguous 1D bias is already in the layout the kernel's
    # fast path expects; avoid expand() on every call.
    if bias.ndim == 1 and bias.shape[0] == N and bias.is_contiguous():
        return bias
    # Validate broadcast metadata before any kernel or output write. Keep row
    # strides when flattening is already representable as a two-dimensional view.
    expanded = bias.expand(_linear_bias_shape(bias, input, N))
    if expanded.ndim <= 2:
        # The kernel's 1D fast path assumes a unit stride; materialize strided
        # or expanded vectors so normal contiguous bias adds no work.
        if expanded.ndim == 1 and not expanded.is_contiguous():
            return contiguous_cast(expanded)
        return expanded
    return contiguous_cast(expanded).view(math.prod(expanded.shape[:-1]), N)


def _strided_needs_int64(M, N, K, input_flat, bias, bias_row_stride, bias_stride):
    max_offset = 0
    if not input_flat.is_contiguous():
        max_offset = max(
            max_offset,
            (M - 1) * abs(input_flat.stride(0)) + (K - 1) * abs(input_flat.stride(1)),
        )
    if bias is not None and not bias.is_contiguous():
        max_offset = max(
            max_offset,
            (M - 1) * abs(bias_row_stride) + (N - 1) * abs(bias_stride),
        )
    return max_offset >= 2**31 - 1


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
    logger.debug("GEMS_HYGON LINEAR")

    if (
        input.ndim < 1
        or weight.ndim != 2
        or input.dtype != weight.dtype
        or input.device != weight.device
        or weight.shape[1] != input.shape[-1]
        or (
            bias is not None
            and (bias.dtype != input.dtype or bias.device != input.device)
        )
    ):
        K, N = _validate_linear_inputs(input, weight, bias)
    else:
        K = input.shape[-1]
        N = weight.shape[0]

    if bias is not None and not (
        bias.ndim == 1 and bias.shape[0] == N and bias.is_contiguous()
    ):
        bias = _prepare_linear_bias(bias, input, N)

    if input.dim() == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    M = math.prod(batch_dims)
    if input.ndim > 2 and not input.is_contiguous():
        input = contiguous_cast(input)
    input_flat = input.view(M, K)
    if M == 0 or N == 0 or K == 0:
        output = torch.empty((*batch_dims, N), device=input.device, dtype=input.dtype)
        if output.numel():
            if bias is None:
                fill_scalar_(output, 0)
            else:
                copy_to(output.view(M, N), bias.expand((M, N)))
        return output.squeeze(0) if single_1d else output

    if not weight.is_contiguous():
        weight = contiguous_cast(weight)
    stride_wn, stride_wk = weight.stride(0), weight.stride(1)

    if bias is not None:
        if bias.ndim == 1:
            bias_row = False
            bias_row_stride = 0
            bias_stride = 1
        else:
            bias_row_stride = bias.stride(0)
            bias_stride = bias.stride(1)
            bias_row = not (bias_row_stride == 0 and bias_stride == 1)
    else:
        bias_row = False
        bias_row_stride = 0
        bias_stride = 0

    output = torch.empty((M, N), device=input.device, dtype=input.dtype)
    if (
        input.dtype == torch.bfloat16
        and os.environ.get("FLAGGEMS_HYGON_BF16_LINEAR_SM90") == "1"
    ):
        with torch_device_fn.device(input.device):
            _replay_linear_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 4))](
                input_flat,
                weight,
                bias if bias is not None else weight,
                output,
                M,
                N,
                K,
                input_flat.stride(0),
                input_flat.stride(1),
                bias_row_stride,
                bias_stride,
                HAS_BIAS=bias is not None,
                BLOCK_M=32,
                enable_fp_fusion=False,
            )
        output = output.view(*batch_dims, N)
        return output.squeeze(0) if single_1d else output

    use_int64 = (
        M * K >= _INT32_SAFE_ELEMENTS
        or N * K >= _INT32_SAFE_ELEMENTS
        or M * N >= _INT32_SAFE_ELEMENTS
    )
    if not use_int64 and (
        not input_flat.is_contiguous()
        or (bias is not None and not bias.is_contiguous())
    ):
        use_int64 = _strided_needs_int64(
            M, N, K, input_flat, bias, bias_row_stride, bias_stride
        )
    if use_int64:
        mode = 3 if bias is None else (5 if bias_row else 4)
    else:
        mode = 0 if bias is None else (2 if bias_row else 1)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    with torch_device_fn.device(input.device):
        linear_kernel[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,  # Pass dummy ptr if no bias
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            stride_wn,
            stride_wk,
            output.stride(0),
            output.stride(1),
            bias_row_stride,
            bias_stride,
            MODE=mode,
        )

    output = output.view(*batch_dims, N)

    if single_1d:
        output = output.squeeze(0)

    return output
