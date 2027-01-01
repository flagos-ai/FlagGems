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

from flag_gems import runtime
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.limits import get_dtype_min

logger = logging.getLogger(__name__)

# Cap the launch grid at the backend's program budget (on Ascend the vector
# core count); both kernels grid-stride over their 2D tile grid so large
# shapes stay under the coreDim limit.
_MAX_GRID = get_codegen_config().max_grid_size[0]


def max_pool2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        # PyTorch-compatible adjustment for ceil_mode
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1

    return output_size


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 16, "BLOCK_W": 16}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_H": 32, "BLOCK_W": 16}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_H": 16, "BLOCK_W": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_H": 32, "BLOCK_W": 32}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_H": 8, "BLOCK_W": 8}, num_stages=5, num_warps=2),
        triton.Config({"BLOCK_H": 16, "BLOCK_W": 8}, num_stages=5, num_warps=2),
        triton.Config({"BLOCK_H": 8, "BLOCK_W": 16}, num_stages=5, num_warps=2),
        triton.Config({"BLOCK_H": 64, "BLOCK_W": 16}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_H": 16, "BLOCK_W": 64}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_H": 32, "BLOCK_W": 64}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_H": 64, "BLOCK_W": 32}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_H": 64, "BLOCK_W": 64}, num_stages=2, num_warps=8),
    ],
    key=["out_h", "out_w", "kernel_h", "kernel_w", "stride_h", "stride_w"],
)
@triton.jit
def max_pool2d_forward_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    # Input tensor strides
    in_stride_n,
    in_stride_c,
    in_stride_h,
    in_stride_w,
    # Input/Output shapes
    in_c,
    in_h,
    in_w,
    out_h,
    out_w,
    num_nc,
    # Pooling parameters
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    # Meta-parameters for tiling
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_hw_blocks = num_h_blocks * num_w_blocks
    total_blocks = num_nc * num_hw_blocks
    dtype = input_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    for block in range(tl.program_id(0), total_blocks, tl.num_programs(0)):
        pid_nc = block // num_hw_blocks
        pid_hw = block % num_hw_blocks
        h_block_idx = pid_hw // num_w_blocks
        w_block_idx = pid_hw % num_w_blocks
        n_idx = pid_nc // in_c
        c_idx = pid_nc % in_c

        h_out_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
        w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)

        max_val_acc = tl.full((BLOCK_H, BLOCK_W), min_val, dtype=dtype)
        max_idx_acc = tl.full((BLOCK_H, BLOCK_W), -1, dtype=tl.int32)

        input_base_ptr = input_ptr + n_idx * in_stride_n + c_idx * in_stride_c

        for kh in tl.static_range(0, kernel_h):
            for kw in tl.static_range(0, kernel_w):
                h_in = h_out_offsets[:, None] * stride_h - padding_h + kh * dilation_h
                w_in = w_out_offsets[None, :] * stride_w - padding_w + kw * dilation_w
                in_mask = (h_in >= 0) & (h_in < in_h) & (w_in >= 0) & (w_in < in_w)
                input_offset = h_in * in_stride_h + w_in * in_stride_w
                current_val = tl.load(
                    input_base_ptr + input_offset, mask=in_mask, other=min_val
                )
                current_idx = h_in * in_w + w_in

                # ATen keeps the first equal maximum (including min_val) and the last NaN.
                is_new_max = (
                    (current_val > max_val_acc)
                    | (current_val != current_val)
                    | (max_idx_acc < 0)
                ) & in_mask
                max_val_acc = tl.where(is_new_max, current_val, max_val_acc)
                max_idx_acc = tl.where(is_new_max, current_idx, max_idx_acc)

        out_base_ptr = output_ptr + pid_nc * out_h * out_w
        indices_base_ptr = indices_ptr + pid_nc * out_h * out_w
        output_block_ptr = (
            out_base_ptr + h_out_offsets[:, None] * out_w + w_out_offsets[None, :]
        )
        indices_block_ptr = (
            indices_base_ptr + h_out_offsets[:, None] * out_w + w_out_offsets[None, :]
        )

        out_mask = (h_out_offsets[:, None] < out_h) & (w_out_offsets[None, :] < out_w)
        tl.store(output_block_ptr, max_val_acc, mask=out_mask)
        tl.store(indices_block_ptr, max_idx_acc.to(tl.int64), mask=out_mask)


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_IN_H": 16, "BLOCK_IN_W": 16}, num_warps=4),
        triton.Config({"BLOCK_IN_H": 32, "BLOCK_IN_W": 8}, num_warps=4),
        triton.Config({"BLOCK_IN_H": 8, "BLOCK_IN_W": 32}, num_warps=4),
        triton.Config({"BLOCK_IN_H": 32, "BLOCK_IN_W": 32}, num_warps=8),
        triton.Config({"BLOCK_IN_H": 16, "BLOCK_IN_W": 64}, num_warps=8),
        triton.Config({"BLOCK_IN_H": 64, "BLOCK_IN_W": 16}, num_warps=8),
    ],
    key=["in_h", "in_w", "kernel_h", "kernel_w", "stride_h", "stride_w"],
)
@triton.jit
def max_pool2d_backward_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    # Shape info
    in_h,
    in_w,
    out_h,
    out_w,
    # Strides for grad_output/indices
    out_stride_nc,
    out_stride_h,
    out_stride_w,
    # Pooling parameters
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    num_nc,
    # Tiling parameters
    BLOCK_IN_H: tl.constexpr,
    BLOCK_IN_W: tl.constexpr,
):
    num_w_blocks = tl.cdiv(in_w, BLOCK_IN_W)
    num_h_blocks = tl.cdiv(in_h, BLOCK_IN_H)
    num_hw_blocks = num_h_blocks * num_w_blocks
    total_blocks = num_nc * num_hw_blocks
    for block in range(tl.program_id(0), total_blocks, tl.num_programs(0)):
        nc_idx = block // num_hw_blocks
        pid_hw = block % num_hw_blocks
        h_block_idx = pid_hw // num_w_blocks
        w_block_idx = pid_hw % num_w_blocks

        h_in_offsets = h_block_idx * BLOCK_IN_H + tl.arange(0, BLOCK_IN_H)
        w_in_offsets = w_block_idx * BLOCK_IN_W + tl.arange(0, BLOCK_IN_W)

        current_input_flat_idx = h_in_offsets[:, None] * in_w + w_in_offsets[None, :]
        grad_acc = tl.zeros((BLOCK_IN_H, BLOCK_IN_W), dtype=tl.float32)

        indices_base_ptr = indices_ptr + nc_idx * out_stride_nc
        grad_output_base_ptr = grad_output_ptr + nc_idx * out_stride_nc

        for kh in tl.static_range(0, kernel_h):
            for kw in tl.static_range(0, kernel_w):
                numerator_h = h_in_offsets[:, None] + padding_h - kh * dilation_h
                numerator_w = w_in_offsets[None, :] + padding_w - kw * dilation_w

                valid_map_mask = (numerator_h % stride_h == 0) & (
                    numerator_w % stride_w == 0
                )
                h_out = numerator_h // stride_h
                w_out = numerator_w // stride_w
                out_bounds_mask = (
                    (h_out >= 0) & (h_out < out_h) & (w_out >= 0) & (w_out < out_w)
                )
                load_mask = valid_map_mask & out_bounds_mask

                safe_h_out = tl.where(load_mask, h_out, 0)
                safe_w_out = tl.where(load_mask, w_out, 0)
                out_offsets = safe_h_out * out_stride_h + safe_w_out

                indices_block = tl.load(
                    indices_base_ptr + out_offsets, mask=load_mask, other=-1
                )
                match_mask = indices_block == current_input_flat_idx

                grad_block = tl.load(
                    grad_output_base_ptr + out_offsets, mask=match_mask, other=0.0
                )
                grad_acc += grad_block

        grad_input_base_ptr = grad_input_ptr + nc_idx * in_h * in_w
        grad_input_offsets = h_in_offsets[:, None] * in_w + w_in_offsets[None, :]
        store_mask = (h_in_offsets[:, None] < in_h) & (w_in_offsets[None, :] < in_w)
        tl.store(grad_input_base_ptr + grad_input_offsets, grad_acc, mask=store_mask)


@libentry()
@triton.jit
def max_pool2d_backward_scatter_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    out_hw,
    in_hw,
    total,
    BLOCK: tl.constexpr,
):
    """Scatter-add grad_output to the argmax positions of grad_input.

    Each output element contributes to exactly one input position given by
    ``indices`` (a per-plane flat index). ``grad_input`` is fp32, so repeated
    winner positions accumulate exactly across windows. Indexed gathers on
    Ascend are far slower than this atomic scatter, so the backward pass emits
    the forward indices directly instead of re-deriving them per input site.
    """
    cols = tl.arange(0, BLOCK)
    num_tiles = tl.cdiv(total, BLOCK)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile * BLOCK + cols
        mask = offs < total
        nc = (offs // out_hw).to(tl.int64)
        idx = tl.load(indices_ptr + offs, mask=mask, other=0)
        grad = tl.load(grad_output_ptr + offs, mask=mask, other=0.0)
        # Out-of-range indices (e.g. negative values used by other callers)
        # are masked out before they can form an invalid address.
        valid = mask & (idx >= 0) & (idx < in_hw)
        in_offsets = nc * in_hw + tl.where(valid, idx, 0)
        tl.atomic_add(
            grad_input_ptr + in_offsets,
            grad.to(tl.float32),
            mask=valid,
        )


def _parse_pool_params(kernel_size, stride, padding, dilation):
    def _parse_param(param, name, default=None):
        if param is None:
            return default
        if isinstance(param, int):
            return param, param
        if isinstance(param, (list, tuple)) and len(param) == 2:
            return param
        raise ValueError(f"Invalid {name}: {param}")

    kernel_h, kernel_w = _parse_param(kernel_size, "kernel_size")
    stride_h, stride_w = _parse_param(stride, "stride", default=(kernel_h, kernel_w))
    padding_h, padding_w = _parse_param(padding, "padding", default=(0, 0))
    dilation_h, dilation_w = _parse_param(dilation, "dilation", default=(1, 1))

    if stride_h <= 0 or stride_w <= 0:
        raise ValueError(
            f"stride must be positive, but got stride=({stride_h}, {stride_w})"
        )
    if padding_h < 0 or padding_w < 0:
        raise ValueError(
            f"padding must be non-negative, but got padding=({padding_h}, {padding_w})"
        )
    if dilation_h <= 0 or dilation_w <= 0:
        raise ValueError(
            f"dilation must be positive, but got dilation=({dilation_h}, {dilation_w})"
        )

    return (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    )


def max_pool2d_with_indices(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    logger.debug("GEMS MAX_POOL2D_WITH_INDICES")
    input = input.contiguous()

    params = _parse_pool_params(kernel_size, stride, padding, dilation)
    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = params

    in_n, in_c, in_h, in_w = input.shape
    out_h = max_pool2d_output_size(
        in_h, kernel_h, stride_h, padding_h, dilation_h, ceil_mode
    )
    out_w = max_pool2d_output_size(
        in_w, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
    )

    output = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=input.dtype
    )
    indices = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=torch.int64
    )

    if output.numel() == 0:
        return output, indices

    grid = lambda meta: (
        min(
            in_n
            * in_c
            * triton.cdiv(out_h, meta["BLOCK_H"])
            * triton.cdiv(out_w, meta["BLOCK_W"]),
            _MAX_GRID,
        ),
    )

    max_pool2d_forward_kernel[grid](
        input,
        output,
        indices,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        in_c,
        in_h,
        in_w,
        out_h,
        out_w,
        in_n * in_c,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    )

    return output, indices


def max_pool2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    indices: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
):
    logger.debug("GEMS MAX_POOL2D_BACKWARD")
    grad_output = grad_output.contiguous()
    indices = indices.contiguous()

    params = _parse_pool_params(kernel_size, stride, padding, dilation)
    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = params

    in_n, in_c, in_h, in_w = input.shape
    out_h, out_w = grad_output.shape[2], grad_output.shape[3]

    grad_input = torch.zeros_like(input, dtype=torch.float32)

    if grad_input.numel() == 0:
        return grad_input.to(grad_output.dtype)

    if runtime.device.vendor_name == "ascend" and grad_output.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        total = grad_output.numel()
        BLOCK = 1024 if grad_output.element_size() <= 2 else 2048
        grid = (min(triton.cdiv(total, BLOCK), _MAX_GRID),)
        max_pool2d_backward_scatter_kernel[grid](
            grad_output,
            indices,
            grad_input,
            out_h * out_w,
            in_h * in_w,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return grad_input.to(grad_output.dtype)

    grid = lambda meta: (
        min(
            in_n
            * in_c
            * triton.cdiv(in_h, meta["BLOCK_IN_H"])
            * triton.cdiv(in_w, meta["BLOCK_IN_W"]),
            _MAX_GRID,
        ),
    )

    out_stride_nc = out_h * out_w
    out_stride_h = out_w
    out_stride_w = 1

    max_pool2d_backward_kernel[grid](
        grad_output,
        indices,
        grad_input,
        in_h,
        in_w,
        out_h,
        out_w,
        out_stride_nc,
        out_stride_h,
        out_stride_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        in_n * in_c,
    )

    return grad_input.to(grad_output.dtype)


def max_pool2d_with_indices_backward(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode: bool,
    indices: torch.Tensor,
):
    """Wrapper matching the aten::max_pool2d_with_indices_backward schema."""
    logger.debug("GEMS MAX_POOL2D_WITH_INDICES_BACKWARD")
    return max_pool2d_backward(
        grad_output, self, indices, kernel_size, stride, padding, dilation, ceil_mode
    )
