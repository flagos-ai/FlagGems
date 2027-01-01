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
import contextlib
import copy
import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    from triton.knobs import autotuning as _autotuning_knobs
except ImportError:  # older triton / flagtree builds without knobs
    _autotuning_knobs = None

from flag_gems import runtime
from flag_gems.ops.linear import _bias_row_stride, _bias_stride, _prepare_linear_bias
from flag_gems.ops.linear import linear as default_linear
from flag_gems.ops.linear_primitives import linear_program_ids
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.reduction_helpers import contiguous_cast

from .mv import mv

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _disable_aabs_for_small_dims(M, N, K):
    """Temporarily disable FlagTree AABS when a dimension is smaller than a tile.

    AABS shrinks a tl.load-driven BLOCK to next_power_of_2(shape), down to 1,
    whenever the shape is smaller than the block. For M/N/K below 16 it lowers
    the tiles feeding tl.dot below the tensor-core minimum, and the MetaX
    backend then fails to compile the kernel (assertion "tn and tk not meet
    conditon" in MACAMmaEncodingAttr::composeSharedLayoutForOperand). Keep the
    configured block sizes for such shapes.
    """
    if min(M, N, K) >= 16 or not hasattr(_autotuning_knobs, "adjust_block_size"):
        yield
        return
    previous = _autotuning_knobs.adjust_block_size
    _autotuning_knobs.adjust_block_size = False
    try:
        yield
    finally:
        _autotuning_knobs.adjust_block_size = previous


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
    # Bias is present or not
    BIAS: tl.constexpr,
    ROW_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    ORDER: tl.constexpr = 0,
    GROUP_M: tl.constexpr = 1,
    FULL_N_TILES: tl.constexpr = 0,
):
    """
    Linear kernel: y = x @ W^T + b
    - input: (M, K) where M is batch size (flattened), K is in_features
    - weight: (N, K) where N is out_features
    - bias: optional vector or broadcast view of shape (M, N)
    - output: (M, N)
    """
    pid_m, pid_n = linear_program_ids(M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, ORDER, GROUP_M)

    if FULL_N_TILES:
        # Visit each N tile once, varying the starting column across M tiles.
        tl.static_assert((FULL_N_TILES & (FULL_N_TILES - 1)) == 0)
        pid_n = pid_n ^ (pid_m & (FULL_N_TILES - 1))

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    input_ptrs = input_ptr + (offs_m[:, None] * stride_im + offs_k[None, :] * stride_ik)

    weight_ptrs = weight_ptr + (
        offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if FULL_N_TILES:
            a = tl.load(input_ptrs)
            b = tl.load(weight_ptrs)
            accumulator = tl.dot(a, b, accumulator, allow_tf32=False)
        else:
            mask_k = offs_k < (K - k * BLOCK_SIZE_K)
            input_mask = mask_m[:, None] & mask_k[None, :]
            a = tl.load(input_ptrs, mask=input_mask, other=0.0)
            weight_mask = mask_k[:, None] & mask_n[None, :]
            b = tl.load(weight_ptrs, mask=weight_mask, other=0.0)
            accumulator += tl.dot(a, b, allow_tf32=False)

        # Move to next block
        input_ptrs += BLOCK_SIZE_K * stride_ik
        weight_ptrs += BLOCK_SIZE_K * stride_wk

    # Compute output offset
    output_ptrs = output_ptr + (
        offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    )

    output_mask = mask_m[:, None] & mask_n[None, :]

    # Add bias if present
    if BIAS:
        if ROW_BIAS:
            bias_ptrs = (
                bias_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn
            )
            bias = tl.load(bias_ptrs, mask=output_mask, other=0.0)
        else:
            bias_ptrs = bias_ptr + offs_n * stride_bn
            bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)
        accumulator = accumulator + bias

    # Store result
    output = accumulator.to(output_ptr.dtype.element_ty)
    if FULL_N_TILES:
        tl.store(output_ptrs, output)
    else:
        tl.store(output_ptrs, output, mask=output_mask)


# The aligned 128-cube async MMA tile matches the MetaX MM fast path.
_PREFILL_ORDER = dict(
    BLOCK_SIZE_M=128,
    BLOCK_SIZE_N=128,
    BLOCK_SIZE_K=128,
    num_warps=4,
    num_stages=4,
    pipeline="cpasync",
)
_ordered_linear_kernel = linear_kernel.jit_function


@lru_cache(maxsize=1)
def _small_fp32_entry():
    """Use an independent tuner without modifying the default candidate list."""
    configs = copy.deepcopy(
        runtime.get_tuned_config("linear")
        + runtime.get_tuned_config("linear_small_fp32")
    )
    return libentry()(
        libtuner(
            configs=configs,
            key=["M", "N", "K"],
            strategy=["align32", "align32", "align32"],
            warmup=5,
            rep=10,
        )(linear_kernel.jit_function)
    )


def _use_small_fp32_entry(input, weight, bias, rows):
    # This is a measured shape/dtype region, not a model-name selection.
    return (
        0 < rows <= 1024
        and input.device.type == "cuda"
        and input.device == weight.device
        and input.dtype == weight.dtype == torch.float32
        and (
            bias is None or (bias.device == input.device and bias.dtype == input.dtype)
        )
        and input.is_contiguous()
        and weight.is_contiguous()
        and tuple(weight.shape)
        in {(3072, 1024), (1024, 1024), (4096, 1024), (1024, 4096)}
        and not (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    )


@lru_cache(maxsize=1)
def _small_bf16_entry():
    """Tune BF16 small-M Linear against a short list of narrow-N tiles only."""
    configs = copy.deepcopy(runtime.get_tuned_config("linear_small_bf16"))
    return libentry()(
        libtuner(
            configs=configs,
            key=["M", "N", "K"],
            strategy=["align32", "align32", "align32"],
            warmup=5,
            rep=10,
        )(linear_kernel.jit_function)
    )


def _use_small_bf16_entry(input, weight, bias, rows):
    # Measured BF16 decode region; the default pool has no BLOCK_SIZE_N < 64.
    return (
        0 < rows <= 16
        and input.device.type == "cuda"
        and input.device == weight.device
        and input.dtype == weight.dtype == torch.bfloat16
        and (
            bias is None or (bias.device == input.device and bias.dtype == input.dtype)
        )
        and input.is_contiguous()
        and weight.is_contiguous()
        and not (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
    )


def linear(input, weight, bias=None):
    """
    Applies a linear transformation to the incoming data: y = xA^T + b

    Args:
        input: Input tensor of shape (*, in_features) where * means any number of
               additional dimensions, including none.
        weight: Weight tensor of shape (out_features, in_features)
        bias: Optional bias broadcastable to the output

    Returns:
        Output tensor of shape (*, out_features)
    """
    logger.debug("GEMS_METAX LINEAR")

    if input.ndim < 1 or weight.ndim != 2:
        raise RuntimeError("linear expects an input of rank >= 1 and a matrix weight")
    if input.dtype != weight.dtype or input.device != weight.device:
        raise RuntimeError(
            "linear input and weight must have the same dtype and device"
        )
    if bias is not None and (bias.device != input.device or bias.dtype != input.dtype):
        raise RuntimeError("linear bias must have the input dtype and device")
    if weight.shape[1] != input.shape[-1]:
        raise RuntimeError(
            f"weight {tuple(weight.shape)} is not an (N, {input.shape[-1]}) matrix"
        )
    if not input.numel() or not weight.numel():
        return default_linear(input, weight, bias)

    # Bias broadcasting depends on the original input rank and layout.
    bias = _prepare_linear_bias(bias, input, weight.shape[0])
    row_stride = _bias_row_stride(bias)
    if input.dim() == 1:
        # Single 1D input: treat as (1, in_features)
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    # Flatten batch dimensions: (*, in_features) -> (batch, in_features)
    batch_dims = input.shape[:-1]
    M = 1
    for dim in batch_dims:
        M *= dim
    K = input.shape[-1]  # in_features
    N = weight.shape[0]  # out_features

    # Flatten input: (*, K) -> (M, K)
    input_flat = (contiguous_cast(input) if input.ndim > 2 else input).view(M, K)

    original_weight = weight
    # Accept ordinary Parameter subclasses through the same public ATen API.
    # Keep the original Parameter and its loader metadata on the owning layer.
    if isinstance(weight, torch.nn.Parameter):
        weight = weight.as_subclass(torch.Tensor)
    # Ensure weight is contiguous and properly shaped
    weight = weight.contiguous()

    # Allocate output
    output = torch.empty((M, N), device=input.device, dtype=input.dtype)

    if (
        K == 6144
        and bias is None
        and input.dtype == torch.bfloat16
        and not (input.requires_grad or original_weight.requires_grad)
        and input.is_contiguous()
        and original_weight.is_contiguous()
    ):
        if M == 1 and N in (384, 768):
            # Reuse the row-wise FP32 accumulator and reduce once across K.
            mv(weight, input_flat[0], out=output[0])
            return output[0] if single_1d else output.view(*batch_dims, N)
        # Full tiles and vector-aligned loads are required by the async pipeline.
        if (
            M == 8192
            and N == 1024
            and not (input.data_ptr() % 16 or weight.data_ptr() % 16)
        ):
            with torch_device_fn.device(input.device):
                _ordered_linear_kernel[(M // 128 * (N // 128),)](
                    input_flat,
                    weight,
                    weight,
                    output,
                    M,
                    N,
                    K,
                    *input_flat.stride(),
                    *weight.stride(),
                    *output.stride(),
                    0,
                    0,
                    BIAS=False,
                    ROW_BIAS=False,
                    ORDER=1,
                    FULL_N_TILES=N // _PREFILL_ORDER["BLOCK_SIZE_N"],
                    **_PREFILL_ORDER,
                )
            return output.view(*batch_dims, N)

    # Unqualified shapes/dtypes/bias/training keep the existing native path.
    entry = linear_kernel
    if not single_1d:
        if input.dtype == torch.float32 and _use_small_fp32_entry(
            input, original_weight, bias, M
        ):
            entry = _small_fp32_entry()
        elif input.dtype == torch.bfloat16 and _use_small_bf16_entry(
            input, original_weight, bias, M
        ):
            entry = _small_bf16_entry()
    # Launch kernel
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    with torch_device_fn.device(input.device), _disable_aabs_for_small_dims(M, N, K):
        entry[grid](
            input_flat,
            weight,
            bias if bias is not None else weight,  # Pass dummy ptr if no bias
            output,
            M,
            N,
            K,
            input_flat.stride(0),
            input_flat.stride(1),
            weight.stride(0),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            row_stride,
            _bias_stride(bias),
            BIAS=bias is not None,
            ROW_BIAS=row_stride != 0,
        )

    # Reshape output: (M, N) -> (*, N)
    output = output.view(*batch_dims, N)

    # If original input was 1D, squeeze the batch dim
    if single_1d:
        output = output.squeeze(0)

    return output
