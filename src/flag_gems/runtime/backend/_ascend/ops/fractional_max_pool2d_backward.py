# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["total", "input_area", "output_area"])
def _scatter_gradient(
    grad, indices, result, total, input_area, output_area, block: tl.constexpr
):
    # A bounded flat grid also handles more planes than the launch limit.
    # Overlapping windows can select the same position in a plane.
    for pid in range(tl.program_id(0), tl.cdiv(total, block), tl.num_programs(0)):
        offsets = pid.to(tl.int64) * block + tl.arange(0, block)
        valid = offsets < total
        index = tl.load(indices + offsets, valid, other=-1)
        values = tl.load(grad + offsets, valid, other=0).to(tl.float32)
        base = offsets // output_area * input_area
        tl.atomic_add(
            result + base + index,
            values,
            mask=valid & (index >= 0) & (index < input_area),
        )


@libentry()
@triton.jit(do_not_specialize=["planes", "input_area", "output_area"])
def _reduce_planes(
    grad,
    indices,
    result,
    planes,
    input_area,
    output_area,
    group: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    # For small planes, matching indices in UB avoids scattered atomic stores
    # and produces the zeros for unselected inputs in the same contiguous write.
    for pid in range(tl.program_id(0), tl.cdiv(planes, group), tl.num_programs(0)):
        plane = pid * group + tl.arange(0, group)
        src = tl.arange(0, block_out)
        dst = tl.arange(0, block_in)
        offsets = plane[:, None] * output_area + src[None, :]
        valid = (plane[:, None] < planes) & (src[None, :] < output_area)
        index = tl.load(indices + offsets, valid, other=-1).to(tl.int32)
        values = tl.load(grad + offsets, valid, other=0).to(tl.float32)
        selected = index[:, None, :] == dst[None, :, None]
        reduced = tl.sum(tl.where(selected, values[:, None, :], 0.0), axis=2)
        out = plane[:, None] * input_area + dst[None, :]
        mask = (plane[:, None] < planes) & (dst[None, :] < input_area)
        tl.store(result + out, reduced, mask)


def fractional_max_pool2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    kernel_size,
    output_size,
    indices: torch.Tensor,
):
    """Accumulate gradients at the per-plane indices saved by the forward pass."""
    logger.debug("GEMS_ASCEND FRACTIONAL_MAX_POOL2D_BACKWARD")
    size = (
        (output_size, output_size)
        if isinstance(output_size, int)
        else tuple(output_size)
    )
    if (
        grad_output.shape != (*input.shape[:-2], *size)
        or indices.shape != grad_output.shape
    ):
        raise ValueError("fractional_max_pool2d_backward has inconsistent shapes")
    total = grad_output.numel()
    if not total:
        return torch.zeros_like(input)
    input_area = input.shape[-2] * input.shape[-1]
    output_area = size[0] * size[1]
    block_in = triton.next_power_of_2(input_area)
    block_out = triton.next_power_of_2(output_area)
    # Limit the broadcast mask to 4096 entries and bound work per input.
    group = 4096 // (block_in * block_out)
    with torch_device_fn.device(input.device):
        limit = get_codegen_config().max_grid_size[0]
        grad = grad_output.contiguous()
        saved = indices.contiguous()
        if group and block_out <= 64 and input.numel() < 1 << 31:
            planes = total // output_area
            result = torch.empty(input.shape, device=input.device, dtype=grad.dtype)
            programs = min(triton.cdiv(planes, group), limit)
            _reduce_planes[(programs,)](
                grad,
                saved,
                result,
                planes,
                input_area,
                output_area,
                group,
                block_in,
                block_out,
                multibuffer=False,
            )
            return result
        result = torch.zeros(input.shape, device=input.device, dtype=torch.float32)
        block = 1024
        programs = min(triton.cdiv(total, block), limit)
        _scatter_gradient[(programs,)](
            grad, saved, result, total, input_area, output_area, block
        )
        return result.to(grad.dtype)
