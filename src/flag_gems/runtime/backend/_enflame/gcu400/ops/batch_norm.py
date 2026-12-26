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
from torch import Tensor

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)
rsqrt = tl_extra_shim.rsqrt


def make_3d_for_bn(input: Tensor) -> Tensor:
    """
    Converts the input to a 3D view for batch normalization.

    Args:
        input: Input to render 3D.

    Returns:
        Input's 3D view.
    """
    if input.ndim == 2:
        input = input.unsqueeze(-1)

    elif input.ndim >= 4:
        input = input.flatten(2, -1)

    return input


# NOTE: This part of the kernel code is copied and modified
# from the https://github.com/BobMcDear/attorch codebase.


# gcu400: a tile with a 1-wide axis crashes the compiler (make_gcuir dies on
# the tensor<16x1> IR before emitting a diagnostic), and the generic heuristic
# returns BLOCK_N = 1 whenever spatial_dim == 1 (e.g. a (N, C) input).  Keep
# both tile axes at least 2 wide here.
def _gcu400_batch_norm_heur_block_m(args):
    return min(2048, triton.next_power_of_2(args["batch_dim"]))


def _gcu400_batch_norm_heur_block_n(args):
    block_m = _gcu400_batch_norm_heur_block_m(args)
    block_n = triton.next_power_of_2(args["spatial_dim"])
    return max(2, min(block_n, max(1, 2**14 // block_m)))


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("batch_norm"),
    key=["batch_dim", "spatial_dim"],
    restore_value=["running_mean_pointer", "running_var_pointer"],
)
@triton.heuristics(
    {
        "BLOCK_M": _gcu400_batch_norm_heur_block_m,
        "BLOCK_N": _gcu400_batch_norm_heur_block_n,
    }
)
@triton.jit
def batch_norm_forward_kernel(
    input_pointer,
    weight_pointer,
    bias_pointer,
    mean_pointer,
    inv_std_pointer,
    output_pointer,
    running_mean_pointer,
    running_var_pointer,
    batch_dim,
    spatial_dim,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    output_batch_stride,
    output_feat_stride,
    output_spatial_stride,
    momentum,
    eps,
    is_train: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)

    # traning mode default track_running_stat
    if is_train:
        mean = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        var = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        cnt = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

        m_num_steps = tl.cdiv(batch_dim, BLOCK_M)
        n_num_steps = tl.cdiv(spatial_dim, BLOCK_N)
        last_spatial_offset = (n_num_steps - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        in_tail = (last_spatial_offset >= spatial_dim)[None, :]

        for m_step in range(0, m_num_steps):
            for n_step in range(0, n_num_steps):
                spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
                spatial_mask = spatial_offset < spatial_dim

                batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
                batch_mask = batch_offset < batch_dim

                curr_input_pointer = (
                    input_pointer
                    + input_feat_stride * feat_pid
                    + input_batch_stride * batch_offset[:, None]
                    + input_spatial_stride * spatial_offset[None, :]
                )

                mask = batch_mask[:, None] & spatial_mask[None, :]
                curr_input = tl.load(curr_input_pointer, mask=mask).to(tl.float32)

                # A lane of the spatial tail is skipped in the last spatial tile of
                # every batch tile, so it has seen one sample less per batch tile.
                delta = curr_input - mean
                step = m_step * n_num_steps + n_step + 1
                step = tl.where(in_tail, step - m_step, step)
                new_mean = tl.where(mask, mean + delta / step, mean)
                new_var = tl.where(
                    mask, var + (curr_input - new_mean) * (curr_input - mean), var
                )
                cnt += mask.to(tl.int32)
                mean = new_mean
                var = new_var

        final_mean = tl.sum(mean * cnt) / (batch_dim * spatial_dim)
        var = tl.sum(var + cnt * (mean - final_mean) * (mean - final_mean)) / (
            batch_dim * spatial_dim
        )
        inv_std = rsqrt(var + eps)
        mean = final_mean

        tl.store(feat_pid + mean_pointer, mean)
        tl.store(feat_pid + inv_std_pointer, inv_std)

        running_mean_pointer += feat_pid
        running_var_pointer += feat_pid

        running_mean = tl.load(running_mean_pointer)
        running_var = tl.load(running_var_pointer)

        n = batch_dim * spatial_dim
        tl.store(running_mean_pointer, (1 - momentum) * running_mean + momentum * mean)
        tl.store(
            running_var_pointer,
            (1 - momentum) * running_var + momentum * var * n / (n - 1),
        )

    else:
        mean = tl.load(feat_pid + running_mean_pointer)
        inv_std = rsqrt(tl.load(feat_pid + running_var_pointer) + eps)

    if weight_pointer:
        weight = tl.load(feat_pid + weight_pointer).to(tl.float32)
    else:
        weight = 1.0
    if bias_pointer:
        bias = tl.load(feat_pid + bias_pointer).to(tl.float32)
    else:
        bias = 0.0

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_output_pointer = (
                output_pointer
                + output_feat_stride * feat_pid
                + output_batch_stride * batch_offset[:, None]
                + output_spatial_stride * spatial_offset[None, :]
            )

            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(tl.float32)
            output = weight * (curr_input - mean) * inv_std + bias

            tl.store(
                curr_output_pointer,
                output,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("batch_norm"),
    key=["batch_dim", "spatial_dim"],
)
@triton.heuristics(runtime.get_heuristic_config("batch_norm"))
@triton.jit
def batch_norm_backward_kernel(
    output_grad_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    input_grad_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    spatial_dim,
    output_grad_batch_stride,
    output_grad_feat_stride,
    output_grad_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    input_grad_batch_stride,
    input_grad_feat_stride,
    input_grad_spatial_stride,
    mean_stride,
    inv_std_stride,
    weight_stride,
    input_grad_mask: tl.constexpr,
    weight_grad_mask: tl.constexpr,
    bias_grad_mask: tl.constexpr,
    compute_inv_std: tl.constexpr,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)

    mean = tl.load(mean_pointer + feat_pid * mean_stride).to(tl.float32)
    if compute_inv_std:
        inv_std = rsqrt(
            tl.load(inv_std_pointer + feat_pid * inv_std_stride).to(tl.float32) + eps
        )
    else:
        inv_std = tl.load(inv_std_pointer + feat_pid * inv_std_stride).to(tl.float32)

    term1 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    term2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_output_grad_pointer = (
                output_grad_pointer
                + output_grad_feat_stride * feat_pid
                + output_grad_batch_stride * batch_offset[:, None]
                + output_grad_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )

            mask = batch_mask[:, None] & spatial_mask[None, :]
            curr_input = tl.load(curr_input_pointer, mask=mask).to(tl.float32)

            curr_pre_lin = (curr_input - mean) * inv_std
            curr_output_grad = tl.load(curr_output_grad_pointer, mask=mask).to(
                tl.float32
            )

            term1 += curr_pre_lin * curr_output_grad
            term2 += curr_output_grad

    term1 = tl.sum(term1)
    term2 = tl.sum(term2)

    if weight_grad_mask:
        tl.store(feat_pid + weight_grad_pointer, term1)
    if bias_grad_mask:
        tl.store(feat_pid + bias_grad_pointer, term2)

    if not input_grad_mask:
        return

    if weight_pointer:
        weight = tl.load(weight_pointer + feat_pid * weight_stride).to(tl.float32)
    else:
        weight = 1.0

    count = batch_dim * spatial_dim

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_output_grad_pointer = (
                output_grad_pointer
                + output_grad_feat_stride * feat_pid
                + output_grad_batch_stride * batch_offset[:, None]
                + output_grad_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_input_grad_pointer = (
                input_grad_pointer
                + input_grad_feat_stride * feat_pid
                + input_grad_batch_stride * batch_offset[:, None]
                + input_grad_spatial_stride * spatial_offset[None, :]
            )

            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(tl.float32)
            curr_pre_lin = (curr_input - mean) * inv_std
            curr_output_grad = tl.load(
                curr_output_grad_pointer,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            ).to(tl.float32)
            curr_input_grad = (
                inv_std
                * weight
                * (curr_output_grad - (term1 * curr_pre_lin + term2) / count)
            )
            tl.store(
                curr_input_grad_pointer,
                curr_input_grad,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


# Parallel two-pass forward for training: with few features the one-program-per-
# feature grid leaves most of the 48 GCU400 SIPs idle, so the per-feature
# reduction is split across programs and normalisation runs as a second pass
# (Triton has no device-wide barrier to fuse both passes into one kernel).
_BN_PARALLEL_MIN_WORK = 1 << 17
_BN_PARALLEL_MAX_FEAT = 24
_BN_PARALLEL_MAX_SPLITS = 16
_BN_PARALLEL_BLOCK_N = 4096


@libentry()
@triton.jit
def batch_norm_parallel_stats_kernel(
    input_pointer,
    part_mean_pointer,
    part_m2_pointer,
    batch_dim,
    spatial_dim,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    feat_pid = pid // NUM_SPLITS
    split_id = pid % NUM_SPLITS
    row_base = input_pointer + feat_pid * input_feat_stride

    rows = tl.where(
        split_id < batch_dim,
        (batch_dim - split_id + NUM_SPLITS - 1) // NUM_SPLITS,
        0,
    )
    count = rows * spatial_dim
    denom = tl.where(count > 0, count.to(tl.float32), 1.0)

    # First pass: per-split mean.
    acc_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(0, tl.cdiv(batch_dim, NUM_SPLITS)):
        batch_id = split_id + i * NUM_SPLITS
        row_ptr = row_base + batch_id * input_batch_stride
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            offsets = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = (offsets < spatial_dim) & (batch_id < batch_dim)
            x = tl.load(
                row_ptr + offsets * input_spatial_stride, mask=mask, other=0.0
            ).to(tl.float32)
            acc_sum += x
    split_mean = tl.sum(acc_sum) / denom

    # Second pass: per-split sum of squared deviations from the split mean.
    # Centering before squaring avoids the catastrophic cancellation of the
    # E[x^2] - mean^2 form when the values have a large common offset.
    acc_var = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in range(0, tl.cdiv(batch_dim, NUM_SPLITS)):
        batch_id = split_id + i * NUM_SPLITS
        row_ptr = row_base + batch_id * input_batch_stride
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            offsets = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = (offsets < spatial_dim) & (batch_id < batch_dim)
            x = tl.load(
                row_ptr + offsets * input_spatial_stride, mask=mask, other=0.0
            ).to(tl.float32)
            diff = tl.where(mask, x - split_mean, 0.0)
            acc_var += diff * diff

    tl.store(part_mean_pointer + feat_pid * NUM_SPLITS + split_id, split_mean)
    tl.store(part_m2_pointer + feat_pid * NUM_SPLITS + split_id, tl.sum(acc_var))


@libentry()
@triton.jit
def batch_norm_parallel_norm_kernel(
    input_pointer,
    weight_pointer,
    bias_pointer,
    mean_pointer,
    inv_std_pointer,
    output_pointer,
    running_mean_pointer,
    running_var_pointer,
    part_mean_pointer,
    part_m2_pointer,
    batch_dim,
    spatial_dim,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    output_batch_stride,
    output_feat_stride,
    output_spatial_stride,
    momentum,
    eps,
    NUM_SPLITS: tl.constexpr,
    SPLIT_POW2: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    feat_pid = pid // NUM_SPLITS
    split_id = pid % NUM_SPLITS

    split_offsets = tl.arange(0, SPLIT_POW2)
    split_mask = split_offsets < NUM_SPLITS
    part_mean = tl.load(
        part_mean_pointer + feat_pid * NUM_SPLITS + split_offsets,
        mask=split_mask,
        other=0.0,
    )
    part_m2 = tl.load(
        part_m2_pointer + feat_pid * NUM_SPLITS + split_offsets,
        mask=split_mask,
        other=0.0,
    )
    rows = tl.where(
        split_mask & (split_offsets < batch_dim),
        (batch_dim - split_offsets + NUM_SPLITS - 1) // NUM_SPLITS,
        0,
    )
    split_count = (rows * spatial_dim).to(tl.float32)
    count = batch_dim * spatial_dim
    total = tl.sum(split_count)
    mean = tl.sum(part_mean * split_count) / total
    delta = part_mean - mean
    m2 = tl.sum(part_m2) + tl.sum(split_count * delta * delta)
    var = tl.maximum(m2 / total, 0.0)
    inv_std = rsqrt(var + eps)

    if split_id == 0:
        tl.store(mean_pointer + feat_pid, mean)
        tl.store(inv_std_pointer + feat_pid, inv_std)
        running_mean = tl.load(running_mean_pointer + feat_pid)
        running_var = tl.load(running_var_pointer + feat_pid)
        tl.store(
            running_mean_pointer + feat_pid,
            (1 - momentum) * running_mean + momentum * mean,
        )
        tl.store(
            running_var_pointer + feat_pid,
            (1 - momentum) * running_var + momentum * var * count / (count - 1),
        )

    if weight_pointer:
        weight = tl.load(weight_pointer + feat_pid).to(tl.float32)
    else:
        weight = 1.0
    if bias_pointer:
        bias = tl.load(bias_pointer + feat_pid).to(tl.float32)
    else:
        bias = 0.0

    in_row_base = input_pointer + feat_pid * input_feat_stride
    out_row_base = output_pointer + feat_pid * output_feat_stride
    for i in range(0, tl.cdiv(batch_dim, NUM_SPLITS)):
        batch_id = split_id + i * NUM_SPLITS
        in_row_ptr = in_row_base + batch_id * input_batch_stride
        out_row_ptr = out_row_base + batch_id * output_batch_stride
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            offsets = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = (offsets < spatial_dim) & (batch_id < batch_dim)
            x = tl.load(
                in_row_ptr + offsets * input_spatial_stride, mask=mask, other=0.0
            ).to(tl.float32)
            out = weight * (x - mean) * inv_std + bias
            tl.store(out_row_ptr + offsets * output_spatial_stride, out, mask=mask)


def use_parallel_bn(batch_dim, feat_dim, spatial_dim, training):
    return (
        training
        and feat_dim <= _BN_PARALLEL_MAX_FEAT
        and batch_dim * spatial_dim >= _BN_PARALLEL_MIN_WORK
    )


def batch_norm_parallel_forward(
    input_3d,
    weight,
    bias,
    mean,
    inv_std,
    output,
    running_mean,
    running_var,
    batch_dim,
    feat_dim,
    spatial_dim,
    momentum,
    eps,
):
    num_splits = min(_BN_PARALLEL_MAX_SPLITS, 48 // feat_dim)
    split_pow2 = triton.next_power_of_2(num_splits)
    block_n = max(2, min(_BN_PARALLEL_BLOCK_N, triton.next_power_of_2(spatial_dim)))
    device = input_3d.device
    part_mean = torch.empty(feat_dim * num_splits, dtype=torch.float32, device=device)
    part_m2 = torch.empty(feat_dim * num_splits, dtype=torch.float32, device=device)
    grid = (feat_dim * num_splits,)
    with torch_device_fn.device(device):
        batch_norm_parallel_stats_kernel[grid](
            input_3d,
            part_mean,
            part_m2,
            batch_dim,
            spatial_dim,
            *input_3d.stride(),
            NUM_SPLITS=num_splits,
            BLOCK_N=block_n,
            num_warps=2,
        )
        batch_norm_parallel_norm_kernel[grid](
            input_3d,
            weight,
            bias,
            mean,
            inv_std,
            output,
            running_mean,
            running_var,
            part_mean,
            part_m2,
            batch_dim,
            spatial_dim,
            *input_3d.stride(),
            *output.stride(),
            momentum,
            eps,
            NUM_SPLITS=num_splits,
            SPLIT_POW2=split_pow2,
            BLOCK_N=block_n,
            num_warps=2,
        )


def batch_norm(
    input: Tensor,
    weight=None,
    bias=None,
    running_mean=None,  # self.running_mean if not self.training or self.track_running_state else None
    running_var=None,
    training=False,  # (self.running_mean is None) and (self.running_var is None)
    momentum=0.1,
    eps=1e-05,
):
    logger.debug("GEMS_ENFLAME_GCU400 BATCH_NORM")

    input_3d = make_3d_for_bn(input)

    batch_dim, feat_dim, spatial_dim = input_3d.shape
    output = torch.empty_like(input_3d)

    mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
    inv_std = torch.empty(feat_dim, device=input.device, dtype=input.dtype)

    if (running_mean is None) != (running_var is None):
        raise ValueError(
            "running_mean and running_var must either both be None or neither be None"
        )

    if running_mean is None:
        if training:
            # Training overwrites the running estimates, so the initial contents are
            # irrelevant and can be left uninitialised, avoiding two extra launches.
            running_mean = torch.empty(feat_dim, dtype=input.dtype, device=input.device)
            running_var = torch.empty(feat_dim, dtype=input.dtype, device=input.device)
        else:
            running_mean = torch.zeros(feat_dim, dtype=input.dtype, device=input.device)
            running_var = torch.ones(feat_dim, dtype=input.dtype, device=input.device)

    if use_parallel_bn(batch_dim, feat_dim, spatial_dim, training):
        batch_norm_parallel_forward(
            input_3d,
            weight,
            bias,
            mean,
            inv_std,
            output,
            running_mean,
            running_var,
            batch_dim,
            feat_dim,
            spatial_dim,
            momentum,
            eps,
        )
    else:
        # Launches 1D grid where each program operates over one feature.
        with torch_device_fn.device(input.device):
            batch_norm_forward_kernel[(feat_dim,)](
                input_3d,
                weight,
                bias,
                mean,
                inv_std,
                output,
                running_mean,
                running_var,
                batch_dim,
                spatial_dim,
                *input_3d.stride(),
                *output.stride(),
                momentum,
                eps,
                is_train=training,
            )

    return output.view_as(input), mean, inv_std


def batch_norm_backward(
    grad_out,
    input,
    weight=None,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_invstd=None,
    train=False,
    eps=1e-05,
    output_mask=None,
    weight_dtype=None,
    bias_dtype=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 BATCHNORM_BACKWARD")
    if output_mask is None:
        output_mask = (True, True, True)
    gw_dtype = weight_dtype if weight_dtype is not None else input.dtype
    gb_dtype = bias_dtype if bias_dtype is not None else input.dtype
    input_3d = make_3d_for_bn(input)
    output_grad_3d = make_3d_for_bn(grad_out)

    batch_dim, feat_dim, spatial_dim = input_3d.shape

    if batch_dim == 0 or spatial_dim == 0:
        # The gcu400 tile heuristic derives BLOCK_M from batch_dim, so an empty
        # batch would yield a zero-width tile; return the reductions directly.
        input_grad = (
            torch.empty(input_3d.shape, dtype=input.dtype, device=input.device)
            if output_mask[0]
            else None
        )
        return (
            None if input_grad is None else input_grad.view_as(input),
            (
                torch.zeros((feat_dim,), dtype=gw_dtype, device=input.device)
                if output_mask[1]
                else None
            ),
            (
                torch.zeros((feat_dim,), dtype=gb_dtype, device=input.device)
                if output_mask[2]
                else None
            ),
        )

    if not train:
        # ATen's inference-mode backward normalises with the running estimates;
        # the saved batch statistics only matter when no running pair is given.
        if running_mean is not None and running_var is not None:
            mean_source = running_mean
            inv_std_source = running_var
            saved_inv_std = False
        else:
            use_saved_invstd = save_invstd is not None and save_invstd.numel() != 0
            mean_source = save_mean if save_mean is not None else None
            inv_std_source = save_invstd if use_saved_invstd else None
            saved_inv_std = use_saved_invstd
        if mean_source is None or inv_std_source is None:
            raise RuntimeError(
                "batch_norm_backward with train=False requires either saved "
                "statistics or both running_mean and running_var"
            )
        return _batch_norm_backward_eval(
            input,
            input_3d,
            output_grad_3d,
            weight,
            mean_source,
            inv_std_source,
            saved_inv_std,
            output_mask,
            eps,
            weight_dtype=gw_dtype,
            bias_dtype=gb_dtype,
        )

    input_grad = (
        torch.empty(input_3d.shape, dtype=input.dtype, device=input.device)
        if output_mask[0]
        else None
    )
    weight_grad = (
        torch.empty((feat_dim,), dtype=gw_dtype, device=input.device)
        if output_mask[1]
        else None
    )
    bias_grad = (
        torch.empty((feat_dim,), dtype=gb_dtype, device=input.device)
        if output_mask[2]
        else None
    )

    # Prefer the saved batch statistics; fall back to the running estimates when
    # none were recorded, in which case the inverse std is derived from the
    # variance inside the kernel.
    if (
        save_mean is not None
        and save_mean.numel() != 0
        and save_invstd is not None
        and save_invstd.numel() != 0
    ):
        mean_t = save_mean
        invstd_t = save_invstd
        compute_inv_std = False
    else:
        mean_t = running_mean
        invstd_t = running_var
        compute_inv_std = True

    # Branches masked out by a constexpr still need a valid pointer, so reuse a
    # live allocation instead of passing None.
    dummy = input_3d
    kernel_mean = mean_t if mean_t is not None else dummy
    kernel_invstd = invstd_t if invstd_t is not None else dummy
    fallback = input_grad if output_mask[0] else output_grad_3d
    weight_grad_out = weight_grad if output_mask[1] else fallback
    bias_grad_out = bias_grad if output_mask[2] else fallback

    with torch_device_fn.device(input.device):
        batch_norm_backward_kernel[(feat_dim,)](
            output_grad_3d,
            input_3d,
            kernel_mean,
            kernel_invstd,
            weight,
            fallback,
            weight_grad_out,
            bias_grad_out,
            batch_dim,
            spatial_dim,
            *output_grad_3d.stride(),
            *input_3d.stride(),
            *fallback.stride(),
            kernel_mean.stride(0),
            kernel_invstd.stride(0),
            weight.stride(0) if weight is not None else 1,
            bool(output_mask[0]),
            bool(output_mask[1]),
            bool(output_mask[2]),
            compute_inv_std,
            eps,
        )

    # Pads output with None because a gradient is necessary for
    # all input arguments.
    return (
        None if input_grad is None else input_grad.view_as(input),
        weight_grad,
        bias_grad,
    )


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("batch_norm"),
    key=["batch_dim", "spatial_dim"],
)
@triton.heuristics(runtime.get_heuristic_config("batch_norm"))
@triton.jit
def batch_norm_backward_eval_kernel(
    output_grad_pointer,
    input_pointer,
    mean_pointer,
    var_pointer,
    weight_pointer,
    input_grad_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    spatial_dim,
    output_grad_batch_stride,
    output_grad_feat_stride,
    output_grad_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    input_grad_batch_stride,
    input_grad_feat_stride,
    input_grad_spatial_stride,
    mean_stride,
    var_stride,
    weight_stride,
    eps,
    input_grad_mask: tl.constexpr,
    weight_grad_mask: tl.constexpr,
    bias_grad_mask: tl.constexpr,
    SAVED_INV_STD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Inference-mode (train=False) backward of batch normalization.

    The normalisation statistics are the running estimates, so

        inv_std     = rsqrt(var + eps)
        grad_input  = grad_output * weight * inv_std
        grad_weight = sum_{B,S} grad_output * (input - mean) * inv_std
        grad_bias   = sum_{B,S} grad_output

    Everything is accumulated in float32 in one pass over the feature channel,
    which keeps the kernel free of the float64 partial scratch the generic
    implementation allocates for wide inputs.
    """
    feat_pid = tl.program_id(axis=0)

    mean = tl.load(mean_pointer + feat_pid * mean_stride).to(tl.float32)
    var_or_inv_std = tl.load(var_pointer + feat_pid * var_stride).to(tl.float32)
    if SAVED_INV_STD:
        inv_std = var_or_inv_std
    else:
        inv_std = rsqrt(var_or_inv_std + eps)

    if weight_pointer:
        weight = tl.load(weight_pointer + feat_pid * weight_stride).to(tl.float32)
    else:
        weight = 1.0

    term1 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    term2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            mask = batch_mask[:, None] & spatial_mask[None, :]

            curr_output_grad = tl.load(
                output_grad_pointer
                + output_grad_feat_stride * feat_pid
                + output_grad_batch_stride * batch_offset[:, None]
                + output_grad_spatial_stride * spatial_offset[None, :],
                mask=mask,
            ).to(tl.float32)
            curr_input = tl.load(
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :],
                mask=mask,
            ).to(tl.float32)

            curr_pre_lin = (curr_input - mean) * inv_std
            term1 += curr_pre_lin * curr_output_grad
            term2 += curr_output_grad

            if input_grad_mask:
                tl.store(
                    input_grad_pointer
                    + input_grad_feat_stride * feat_pid
                    + input_grad_batch_stride * batch_offset[:, None]
                    + input_grad_spatial_stride * spatial_offset[None, :],
                    curr_output_grad * inv_std * weight,
                    mask=mask,
                )

    if weight_grad_mask:
        tl.store(feat_pid + weight_grad_pointer, tl.sum(term1))
    if bias_grad_mask:
        tl.store(feat_pid + bias_grad_pointer, tl.sum(term2))


def _batch_norm_backward_eval(
    input: Tensor,
    input_3d: Tensor,
    output_grad_3d: Tensor,
    weight,
    mean,
    var,
    saved_inv_std,
    output_mask,
    eps,
    weight_dtype=None,
    bias_dtype=None,
):
    """Triton backward of the inference-mode (train=False) batch normalization.

    ``mean`` and ``var`` are the running estimates. ``saved_inv_std`` says whether
    ``var`` already holds ``1/sqrt(var + eps)`` (a saved inverse standard
    deviation) instead of a variance. All gradients are accumulated in float32,
    so wide inputs do not need a float64 partial buffer.
    """
    logger.debug("GEMS_ENFLAME_GCU400 BATCHNORM_BACKWARD_EVAL")

    n_batch, n_chan, spatial = input_3d.shape
    dt = input.dtype
    gw_dtype = weight_dtype if weight_dtype is not None else dt
    gb_dtype = bias_dtype if bias_dtype is not None else dt
    device = input.device
    has_w = weight is not None
    need_gi = bool(output_mask[0])
    # ATen derives both parameter gradients from grad_output and the normalized
    # input, so they exist even when weight is None (the kernel then uses 1).
    need_gw = bool(output_mask[1])
    need_gb = bool(output_mask[2])

    grad_input = (
        torch.empty(input_3d.shape, dtype=dt, device=device) if need_gi else None
    )
    if n_batch == 0 or spatial == 0:
        return (
            None if grad_input is None else grad_input.view_as(input),
            torch.zeros((n_chan,), dtype=gw_dtype, device=device) if need_gw else None,
            torch.zeros((n_chan,), dtype=gb_dtype, device=device) if need_gb else None,
        )

    grad_weight = (
        torch.empty((n_chan,), dtype=gw_dtype, device=device) if need_gw else None
    )
    grad_bias = (
        torch.empty((n_chan,), dtype=gb_dtype, device=device) if need_gb else None
    )

    # The kernel always loads a mean/var pair; fall back to the input storage
    # when the caller passes no running statistics (the values are then never
    # used for a meaningful normalisation, matching the ATen train=False path).
    mean = input if mean is None else mean
    var = input if var is None else var

    # Pointers for the branches that a constexpr masks out still have to be
    # valid, so reuse a live allocation instead of passing None.
    fallback = grad_input if need_gi else output_grad_3d
    w_out = grad_weight if need_gw else fallback
    b_out = grad_bias if need_gb else fallback

    with torch_device_fn.device(device):
        batch_norm_backward_eval_kernel[(n_chan,)](
            output_grad_3d,
            input_3d,
            mean,
            var,
            weight,
            fallback,
            w_out,
            b_out,
            n_batch,
            spatial,
            *output_grad_3d.stride(),
            *input_3d.stride(),
            *fallback.stride(),
            mean.stride(0),
            var.stride(0),
            weight.stride(0) if has_w else 1,
            eps,
            need_gi,
            need_gw,
            need_gb,
            saved_inv_std,
        )

    return (
        None if grad_input is None else grad_input.view_as(input),
        grad_weight,
        grad_bias,
    )
