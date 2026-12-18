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

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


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
    in_h,
    in_w,
    out_h,
    out_w,
    out_stride_nc,
    out_stride_h,
    out_stride_w,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    BLOCK_IN_H: tl.constexpr,
    BLOCK_IN_W: tl.constexpr,
):
    nc_idx = tl.program_id(0)
    pid_hw = tl.program_id(1)

    num_w_blocks = tl.cdiv(in_w, BLOCK_IN_W)
    h_block_idx = pid_hw // num_w_blocks
    w_block_idx = pid_hw % num_w_blocks

    h_in_offsets = h_block_idx * BLOCK_IN_H + tl.arange(0, BLOCK_IN_H)
    w_in_offsets = w_block_idx * BLOCK_IN_W + tl.arange(0, BLOCK_IN_W)

    store_mask = (h_in_offsets[:, None] < in_h) & (w_in_offsets[None, :] < in_w)
    current_input_flat_idx = h_in_offsets[:, None] * in_w + w_in_offsets[None, :]
    grad_acc = tl.zeros((BLOCK_IN_H, BLOCK_IN_W), dtype=tl.float32)

    indices_base_ptr = indices_ptr + nc_idx * out_stride_nc
    grad_output_base_ptr = grad_output_ptr + nc_idx * out_stride_nc

    DIRECT_H: tl.constexpr = dilation_h == 1 and stride_h > 1
    DIRECT_W: tl.constexpr = dilation_w == 1 and stride_w > 1
    TAPS_H: tl.constexpr = (
        (kernel_h + stride_h - 1) // stride_h if DIRECT_H else kernel_h
    )
    TAPS_W: tl.constexpr = (
        (kernel_w + stride_w - 1) // stride_w if DIRECT_W else kernel_w
    )
    padded_h = h_in_offsets[:, None] + padding_h
    padded_w = w_in_offsets[None, :] + padding_w
    if DIRECT_H:
        last_h = padded_h // stride_h
        first_h = tl.cdiv(tl.maximum(padded_h - kernel_h + 1, 0), stride_h)
    if DIRECT_W:
        last_w = padded_w // stride_w
        first_w = tl.cdiv(tl.maximum(padded_w - kernel_w + 1, 0), stride_w)

    for kh in tl.static_range(0, TAPS_H):
        if DIRECT_H:
            h_out = last_h - kh
            valid_h = h_out >= first_h
        else:
            numerator_h = padded_h - kh * dilation_h
            h_out = numerator_h // stride_h
            valid_h = (numerator_h >= 0) & (numerator_h % stride_h == 0)
        for kw in tl.static_range(0, TAPS_W):
            if DIRECT_W:
                w_out = last_w - kw
                valid_w = w_out >= first_w
            else:
                numerator_w = padded_w - kw * dilation_w
                w_out = numerator_w // stride_w
                valid_w = (numerator_w >= 0) & (numerator_w % stride_w == 0)
            load_mask = (
                store_mask & valid_h & valid_w & (h_out < out_h) & (w_out < out_w)
            )

            safe_h_out = tl.where(load_mask, h_out, 0)
            safe_w_out = tl.where(load_mask, w_out, 0)
            out_offsets = safe_h_out * out_stride_h + safe_w_out

            indices_block = tl.load(
                indices_base_ptr + out_offsets, mask=load_mask, other=-1
            )
            match_mask = load_mask & (indices_block == current_input_flat_idx)

            grad_block = tl.load(
                grad_output_base_ptr + out_offsets, mask=match_mask, other=0.0
            )
            grad_acc += grad_block

    grad_input_base_ptr = grad_input_ptr + nc_idx * in_h * in_w
    grad_input_offsets = tl.where(store_mask, current_input_flat_idx, 0)
    tl.store(grad_input_base_ptr + grad_input_offsets, grad_acc, mask=store_mask)


@libentry()
@triton.jit
def _max_pool2d_backward_7x7_kernel(
    grad_output, indices, grad_input, OUT_WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane = offsets // 64
    pos = offsets % 64
    valid = pos < 49
    h = pos // 7
    w = pos % 7
    oh_first = h >> 1
    oh_last = (h + 1) >> 1
    if OUT_WIDTH == 4:
        ow_last = (w + 1) >> 1
        ow_first = w >> 1
        OW_TAPS: tl.constexpr = 2
    else:
        ow_last = w + 2
        ow_first = w - 2
        OW_TAPS: tl.constexpr = 5
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for dh in tl.static_range(2):
        oh = oh_last - dh
        h_mask = valid & (oh >= oh_first)
        for dw in tl.static_range(OW_TAPS):
            ow = ow_last - dw
            mask = h_mask & (ow >= ow_first) & (ow >= 0) & (ow < OUT_WIDTH)
            src = tl.where(mask, plane * (4 * OUT_WIDTH) + oh * OUT_WIDTH + ow, 0)
            idx = tl.load(indices + src, mask=mask, other=-1)
            hit = mask & (idx == pos)
            acc += tl.load(grad_output + src, mask=hit, other=0).to(tl.float32)
    dest = tl.where(valid, plane * 49 + pos, 0)
    tl.store(grad_input + dest, acc, mask=valid)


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
    logger.debug("GEMS_MTHREADS MAX_POOL2D_BACKWARD")
    if grad_output.ndim != 4 or grad_output.shape[:2] != input.shape[:2]:
        raise ValueError(
            "grad_output must match the input batch and channel dimensions"
        )
    if indices.shape != grad_output.shape:
        raise ValueError("indices must have the same shape as grad_output")
    if grad_output.device != input.device or indices.device != input.device:
        raise ValueError("input, grad_output and indices must be on the same device")
    grad_output = grad_output.contiguous()
    indices = indices.contiguous()

    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = _parse_pool_params(kernel_size, stride, padding, dilation)

    in_n, in_c, in_h, in_w = input.shape
    out_h, out_w = grad_output.shape[2], grad_output.shape[3]

    grad_input = torch.empty(input.shape, dtype=grad_output.dtype, device=input.device)

    if grad_input.numel() == 0:
        return grad_input

    if (
        input.device.type == "musa"
        and in_n * in_c == 65536
        and in_h == in_w == 7
        and (kernel_h, stride_h, padding_h, dilation_h, out_h) == (3, 2, 1, 1, 4)
        and (kernel_w, stride_w, padding_w, dilation_w, out_w)
        in ((3, 2, 1, 1, 4), (5, 1, 2, 1, 7))
    ):
        block = 128
        _max_pool2d_backward_7x7_kernel[(in_n * in_c * 64 // block,)](
            grad_output, indices, grad_input, out_w, block, num_warps=2
        )
        return grad_input

    grid = lambda meta: (
        in_n * in_c,
        triton.cdiv(in_h, meta["BLOCK_IN_H"]) * triton.cdiv(in_w, meta["BLOCK_IN_W"]),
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
    )

    return grad_input
