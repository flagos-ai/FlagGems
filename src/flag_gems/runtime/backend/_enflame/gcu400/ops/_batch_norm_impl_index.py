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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from .batch_norm import batch_norm_parallel_forward, use_parallel_bn

logger = logging.getLogger(__name__)
rsqrt = tl_extra_shim.rsqrt


def _gcu400_bn_block_m(args):
    return min(2048, triton.next_power_of_2(args["batch_dim"]))


def _gcu400_bn_block_n(args):
    # With spatial_dim=1 the generic heuristic gives BLOCK_N=1, and (BLOCK_M, 1) degenerates into a
    # ttg.slice layout that triggers an LLVM assertion on the following arith.cmpi in the GCU400 compiler.
    # The lower bound of 8 keeps a real 2D tile while BLOCK_M * BLOCK_N stays <= 16384.
    block_m = _gcu400_bn_block_m(args)
    block_n = triton.next_power_of_2(args["spatial_dim"])
    return max(
        _GCU400_BN_MIN_BLOCK_N,
        min(block_n, max(_GCU400_BN_MIN_BLOCK_N, 2**14 // block_m)),
    )


# Lower bound for BLOCK_N. 8 is the best trade-off between "avoiding the slice-layout compiler assertion"
# and "tile element count / register pressure" after alternating A/B tests; kept as a constant for batch sweeps.
_GCU400_BN_MIN_BLOCK_N = 8


_GCU400_BN_HEURISTICS = {
    "BLOCK_M": _gcu400_bn_block_m,
    "BLOCK_N": _gcu400_bn_block_n,
}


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


@libentry()
@triton.autotune(
    # On GCU400 autotune crashes in make_gcuir when do_bench compiles multiple configs;
    # a single fixed config avoids the tuner defect. 14 alternating A/B rounds show num_warps=1
    # gives a median total latency of 0.2133 ms over 6 cases, ~22% faster than num_warps=4 (0.2725 ms).
    configs=[triton.Config({}, num_warps=1, num_stages=2)],
    key=["batch_dim", "spatial_dim"],
    restore_value=["running_mean_pointer", "running_var_pointer"],
)
@triton.heuristics(_GCU400_BN_HEURISTICS)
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


def batch_norm_impl_index(
    input: Tensor,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    training=False,
    momentum=0.1,
    eps=1e-05,
    cudnn_enabled=True,
):
    """Batch normalization matching aten::_batch_norm_impl_index.

    Returns (output, save_mean, save_invstd, reserve, impl_index). The reserve
    tensor is empty and impl_index is 0 since this fallback path does not use
    cuDNN or MIOpen.
    """
    logger.debug("GEMS_ENFLAME_GCU400 _BATCH_NORM_IMPL_INDEX")

    input_3d = make_3d_for_bn(input)

    batch_dim, feat_dim, spatial_dim = input_3d.shape
    output = torch.empty_like(input_3d)

    mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
    inv_std = torch.empty(feat_dim, device=input.device, dtype=input.dtype)

    if running_mean is None:
        if training:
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

    # PyTorch's save_var is in fact inv_std = 1/sqrt(var + eps), not the variance.
    save_var = inv_std

    reserve = torch.empty((0,), dtype=torch.uint8, device=input.device)
    impl_index = 0

    return (
        output.view_as(input),
        mean,
        save_var,
        reserve,
        impl_index,
    )
