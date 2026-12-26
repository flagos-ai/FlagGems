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

import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

_ONE_PASS_HEURISTICS = runtime.get_heuristic_config("post_layer_norm_residual")


@triton.jit
def _prev_multiple_of(a, b):
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit(do_not_specialize=["eps"])
def post_layer_norm_residual_one_pass_kernel(
    input_ptr,
    residual_ptr,
    output_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    rstd_ptr,
    M,
    N,
    eps,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    SAVE_STATS: tl.constexpr,
):
    pid = ext.program_id(0)
    row_offsets = pid * TILE_M + tl.arange(0, TILE_M)
    row_mask = row_offsets < M
    col_offsets = tl.arange(0, TILE_N)[None, :]
    col_mask = col_offsets < N
    mask = row_mask[:, None] & col_mask
    offsets = row_offsets[:, None] * N + col_offsets

    input = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(input / N, axis=1)
    centered = tl.where(mask, input - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / N
    is_inf = variance == float("inf")
    row_scale = tl.where(is_inf, tl.max(tl.abs(centered), axis=1), 1.0)
    row_scale_safe = tl.where(row_scale > 0.0, row_scale, 1.0)
    c_scaled = tl.where(is_inf[:, None], centered / row_scale_safe[:, None], centered)
    var_eff = tl.where(is_inf, tl.sum(c_scaled * c_scaled, axis=1) / N, variance)
    rstd_eff = tl.math.rsqrt(var_eff + tl.where(is_inf, 0.0, eps))
    rstd = tl.where(is_inf, rstd_eff / row_scale_safe, rstd_eff)

    if SAVE_STATS:
        stats_offsets = row_offsets[:, None]
        stats_mask = row_mask[:, None]
        tl.store(mean_ptr + stats_offsets, mean[:, None], mask=stats_mask)
        tl.store(rstd_ptr + stats_offsets, rstd[:, None], mask=stats_mask)

    weight = tl.load(weight_ptr + col_offsets, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + col_offsets, mask=col_mask, other=0.0)
    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    output = c_scaled * rstd_eff[:, None] * weight + bias + residual
    tl.store(output_ptr + offsets, output, mask=mask)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("layer_norm_loop"),
    key=["M", "N"],
)
@triton.jit(do_not_specialize=["eps"])
def post_layer_norm_residual_loop_kernel(
    input_ptr,
    residual_ptr,
    output_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    rstd_ptr,
    M,
    N,
    eps,
    SAVE_STATS: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid = ext.program_id(0)

    partial_mean = tl.zeros((TILE_N,), dtype=tl.float32)
    partial_m2 = tl.zeros((TILE_N,), dtype=tl.float32)
    count = tl.zeros((TILE_N,), dtype=tl.int32)
    num_steps = tl.cdiv(N, TILE_N)
    for step in range(0, num_steps - 1):
        col_offsets = step * TILE_N + tl.arange(0, TILE_N)
        input = tl.load(input_ptr + pid * N + col_offsets).to(tl.float32)
        new_mean = partial_mean + (input - partial_mean) / (step + 1)
        partial_m2 += (input - new_mean) * (input - partial_mean)
        partial_mean = new_mean
        count += 1

    for step in range(num_steps - 1, num_steps):
        col_offsets = step * TILE_N + tl.arange(0, TILE_N)
        mask = col_offsets < N
        input = tl.load(input_ptr + pid * N + col_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        new_mean = tl.where(
            mask, partial_mean + (input - partial_mean) / (step + 1), partial_mean
        )
        partial_m2 = tl.where(
            mask,
            partial_m2 + (input - new_mean) * (input - partial_mean),
            partial_m2,
        )
        partial_mean = new_mean
        count += mask.to(tl.int32)

    mean = tl.sum(partial_mean * (count / N))
    variance = (
        tl.sum(partial_m2 + count * (partial_mean - mean) * (partial_mean - mean)) / N
    )
    row_scale = 1.0
    rstd_eff = 0.0
    if variance == float("inf"):
        row_scale = 0.0
        for step in range(0, num_steps):
            col_offsets = step * TILE_N + tl.arange(0, TILE_N)
            mask = col_offsets < N
            inp = tl.load(input_ptr + pid * N + col_offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            diff = tl.where(mask, tl.abs(inp - mean), 0.0)
            row_scale = tl.maximum(row_scale, tl.max(diff, axis=0))
        acc_scaled = tl.zeros((TILE_N,), dtype=tl.float32)
        for step in range(0, num_steps):
            col_offsets = step * TILE_N + tl.arange(0, TILE_N)
            mask = col_offsets < N
            inp = tl.load(input_ptr + pid * N + col_offsets, mask=mask, other=0.0).to(
                tl.float32
            )
            c = tl.where(mask, (inp - mean) / row_scale, 0.0)
            acc_scaled += c * c
        rstd_eff = tl.math.rsqrt(tl.sum(acc_scaled) / N)
        rstd = rstd_eff / row_scale
    else:
        rstd = tl.math.rsqrt(variance + eps)
    if SAVE_STATS:
        tl.store(mean_ptr + pid, mean)
        tl.store(rstd_ptr + pid, rstd)

    previous_multiple = _prev_multiple_of(N, TILE_N)
    for start_n in range(0, TILE_N, TILE_N):
        col_offsets = previous_multiple - start_n + tl.arange(0, TILE_N)
        mask = col_offsets < N
        input = tl.load(
            input_ptr + pid * N + col_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        residual = tl.load(
            residual_ptr + pid * N + col_offsets,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        weight = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + col_offsets, mask=mask, other=0.0)
        if variance == float("inf"):
            normed = ((input - mean) / row_scale) * rstd_eff
        else:
            normed = (input - mean) * rstd
        output = weight * normed + bias + residual
        tl.store(output_ptr + pid * N + col_offsets, output, mask=mask)

    for start_n in range(TILE_N, N, TILE_N):
        col_offsets = previous_multiple - start_n + tl.arange(0, TILE_N)
        input = tl.load(
            input_ptr + pid * N + col_offsets, eviction_policy="evict_first"
        ).to(tl.float32)
        residual = tl.load(
            residual_ptr + pid * N + col_offsets, eviction_policy="evict_first"
        ).to(tl.float32)
        weight = tl.load(weight_ptr + col_offsets)
        bias = tl.load(bias_ptr + col_offsets)
        if variance == float("inf"):
            normed = ((input - mean) / row_scale) * rstd_eff
        else:
            normed = (input - mean) * rstd
        output = weight * normed + bias + residual
        tl.store(output_ptr + pid * N + col_offsets, output)


def _normalize_shape(normalized_shape):
    if isinstance(normalized_shape, int):
        return (normalized_shape,)
    try:
        return tuple(normalized_shape)
    except TypeError as error:
        raise TypeError("normalized_shape must be an int or a sequence") from error


def _validate_inputs(input, residual, normalized_shape, weight, bias):
    if not isinstance(input, torch.Tensor) or not isinstance(residual, torch.Tensor):
        raise TypeError("input and residual must be tensors")
    if input.shape != residual.shape:
        raise ValueError("input and residual must have the same shape")
    if input.dtype != residual.dtype:
        raise ValueError("input and residual must have the same dtype")
    if input.device != residual.device:
        raise ValueError("input and residual must be on the same device")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("input dtype must be float16, bfloat16, or float32")
    if not normalized_shape or any(size <= 0 for size in normalized_shape):
        raise ValueError("normalized_shape must contain positive dimensions")
    if len(normalized_shape) > input.ndim:
        raise ValueError("normalized_shape must be a suffix of input.shape")
    if tuple(input.shape[-len(normalized_shape) :]) != normalized_shape:
        raise ValueError("normalized_shape must match the trailing input dimensions")

    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor or None")
        if tuple(tensor.shape) != normalized_shape:
            raise ValueError(f"{name} shape must match normalized_shape")
        if tensor.dtype != input.dtype:
            raise ValueError(f"{name} must have the same dtype as input")
        if tensor.device != input.device:
            raise ValueError(f"{name} must be on the same device as input")


def _post_layer_norm_residual_forward(
    input, residual, normalized_shape, weight, bias, eps, save_stats
):
    N = math.prod(normalized_shape)
    M = input.numel() // N
    output = torch.empty_like(input)

    if save_stats:
        # Backward reductions consume FP32 statistics for every normalized row.
        mean = torch.empty(M, dtype=torch.float32, device=input.device)
        rstd = torch.empty_like(mean)
    else:
        # The constexpr guard removes the stores; a valid tensor avoids two
        # otherwise unnecessary allocations on the inference path.
        mean = output
        rstd = output

    with torch_device_fn.device(input.device):
        if N <= 4096:
            heuristic_args = {"M": M, "N": N}
            tile_m = _ONE_PASS_HEURISTICS["TILE_M"](heuristic_args)
            tile_n = _ONE_PASS_HEURISTICS["TILE_N"](heuristic_args)
            grid = (triton.cdiv(M, tile_m), 1, 1)
            post_layer_norm_residual_one_pass_kernel[grid](
                input,
                residual,
                output,
                weight,
                bias,
                mean,
                rstd,
                M,
                N,
                eps,
                TILE_M=tile_m,
                TILE_N=tile_n,
                SAVE_STATS=save_stats,
            )
        else:
            post_layer_norm_residual_loop_kernel[(M, 1, 1)](
                input,
                residual,
                output,
                weight,
                bias,
                mean,
                rstd,
                M,
                N,
                eps,
                SAVE_STATS=save_stats,
            )

    return output, mean, rstd, M, N


class PostLayerNormResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, residual, normalized_shape, weight, bias, eps):
        # A residual-only gradient does not need LayerNorm statistics.
        needs_layer_norm_grad = (
            input.requires_grad
            or (weight is not None and weight.requires_grad)
            or (bias is not None and bias.requires_grad)
        )
        output, mean, rstd, M, N = _post_layer_norm_residual_forward(
            input,
            residual,
            normalized_shape,
            weight,
            bias,
            eps,
            save_stats=needs_layer_norm_grad,
        )

        if needs_layer_norm_grad:
            weight_saved = input.new_empty(0) if weight is None else weight
            bias_saved = input.new_empty(0) if bias is None else bias
            ctx.save_for_backward(input, weight_saved, bias_saved, mean, rstd)
            ctx.has_weight = weight is not None
            ctx.has_bias = bias is not None
            ctx.input_shape = input.shape
            ctx.normalized_shape = normalized_shape
            ctx.M = M
            ctx.N = N
        return output

    @staticmethod
    def backward(ctx, grad_output):
        need_input, need_residual, _, need_weight, need_bias, _ = ctx.needs_input_grad
        output_mask = [need_input, need_weight, need_bias]
        if not any(output_mask):
            return None, grad_output if need_residual else None, None, None, None, None

        input, weight_saved, bias_saved, mean, rstd = ctx.saved_tensors
        weight = weight_saved if ctx.has_weight else None
        bias = bias_saved if ctx.has_bias else None

        # Flatten the normalized suffix to match the public LayerNorm backward API.
        input_2d = input.reshape(ctx.M, ctx.N)
        grad_2d = grad_output.contiguous().reshape(ctx.M, ctx.N)
        weight_1d = None if weight is None else weight.reshape(ctx.N)
        bias_1d = None if bias is None else bias.reshape(ctx.N)

        # Resolve the public function at runtime so vendor rebinds remain active.
        from flag_gems import layer_norm_backward

        grad_input, grad_weight, grad_bias = layer_norm_backward(
            grad_2d,
            input_2d,
            (ctx.N,),
            mean,
            rstd,
            weight_1d,
            bias_1d,
            output_mask,
        )

        if grad_input is not None:
            grad_input = grad_input.reshape(ctx.input_shape)
        if grad_weight is not None:
            grad_weight = grad_weight.reshape(ctx.normalized_shape)
        if grad_bias is not None:
            grad_bias = grad_bias.reshape(ctx.normalized_shape)
        # The residual branch is an identity, so it needs no additional kernel.
        grad_residual = grad_output if need_residual else None
        return grad_input, grad_residual, None, grad_weight, grad_bias, None


def post_layer_norm_residual(
    input, residual, normalized_shape, weight=None, bias=None, eps=1e-5
):
    """Compute ``LayerNorm(input) + residual`` in one fused operator.

    This ordering follows the GraphCast processor update in Google DeepMind's
    reference implementation and its PyTorch counterpart in NVIDIA PhysicsNeMo:
    https://github.com/google-deepmind/weathernext/blob/7077d40a36db6541e3ed72ccaed1c0d202fa6014/graphcast/deep_typed_graph_net.py#L212-L248
    https://github.com/google-deepmind/weathernext/blob/7077d40a36db6541e3ed72ccaed1c0d202fa6014/graphcast/deep_typed_graph_net.py#L373-L394
    https://github.com/NVIDIA/physicsnemo/blob/65ec388929884436051203bca9dfb912eabd4c18/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L120-L171
    https://github.com/NVIDIA/physicsnemo/blob/65ec388929884436051203bca9dfb912eabd4c18/physicsnemo/nn/module/gnn_layers/mesh_node_block.py#L70-L91
    """
    normalized_shape = _normalize_shape(normalized_shape)
    _validate_inputs(input, residual, normalized_shape, weight, bias)

    # Keep bias outside LayerNorm on the fallback path because some vendor
    # implementations require weight whenever bias is provided.
    if (
        input.numel() == 0
        or weight is None
        or bias is None
        or not input.is_contiguous()
        or not residual.is_contiguous()
    ):
        output = torch.layer_norm(input, normalized_shape, weight, None, eps)
        if bias is not None:
            output = output + bias
        return output + residual

    weight = weight.contiguous()
    bias = bias.contiguous()

    needs_autograd = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (input, residual, weight, bias)
    )
    if not needs_autograd:
        output, _, _, _, _ = _post_layer_norm_residual_forward(
            input,
            residual,
            normalized_shape,
            weight,
            bias,
            eps,
            save_stats=False,
        )
        return output

    return PostLayerNormResidual.apply(
        input, residual, normalized_shape, weight, bias, eps
    )
