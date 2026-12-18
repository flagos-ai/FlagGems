# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

from .uniform import uniform_

logger = logging.getLogger(__name__)

_MAX_STAGED_PLANE = 256
_MAX_STAGED_ROW = 256
_STAGED_TILE_SIZE = 4096
_DIRECT_BLOCK_SIZE = 256


@triton.jit
def _sample_round(value, dtype: tl.constexpr):
    # ATen rounds each operation in the sample dtype. Explicit mantissa
    # rounding keeps scalar cast pairs from disappearing in the compiler.
    x = value.to(tl.float32)
    if dtype == tl.float32:
        return x
    else:
        shift: tl.constexpr = 13 if dtype == tl.float16 else 16
        bits = x.to(tl.int32, bitcast=True)
        bias = (1 << (shift - 1)) - 1 + ((bits >> shift) & 1)
        return ((bits + bias) & (-1 << shift)).to(tl.float32, bitcast=True)


@triton.jit
def _window_start(
    position,
    sample,
    length,
    window,
    output_size,
):
    # Both branches must have the window's broadcast shape.
    position, sample = tl.broadcast(position, sample)
    dtype: tl.constexpr = (
        sample.dtype
        if sample.dtype == tl.float16 or sample.dtype == tl.bfloat16
        else tl.float32
    )
    sample = sample.to(tl.float32)
    if output_size == 1:
        result = tl.zeros(position.shape, tl.int32) + length - window
    else:
        if dtype == tl.float32:
            alpha = (length - window) / (output_size - 1)
            shifted = position.to(tl.float32) + sample
        else:
            numerator = _sample_round((length - window).to(tl.int32), dtype)
            denominator = _sample_round((output_size - 1).to(tl.int32), dtype)
            alpha = _sample_round(numerator / denominator, dtype)
            shifted = _sample_round(_sample_round(position, dtype) + sample, dtype)

        start = _sample_round(shifted * alpha, dtype).to(tl.int32)
        origin = _sample_round(sample * alpha, dtype).to(tl.int32)
        result = tl.where(position == output_size - 1, length - window, start - origin)
    return result


@libentry()
@triton.jit(
    do_not_specialize=[
        "total",
        "channels",
        "height",
        "width",
        "out_h",
        "out_w",
        "sample_stride_n",
        "sample_stride_c",
        "sample_stride_axis",
        "stride_n",
        "stride_c",
        "stride_h",
        "stride_w",
        "kernel_h",
        "kernel_w",
    ]
)
def _fractional_max_pool2d_kernel(
    inp,
    samples,
    output,
    indices,
    total,
    channels,
    height,
    width,
    out_h,
    out_w,
    kernel_h,
    kernel_w,
    stride_n,
    stride_c,
    stride_h,
    stride_w,
    sample_stride_n,
    sample_stride_c,
    sample_stride_axis,
    return_indices: tl.constexpr,
    wide_offsets: tl.constexpr,
    block: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(total, block), tl.num_programs(0)):
        index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
        offset = pid.to(index_dtype) * block + tl.arange(0, block)
        valid = offset < total
        plane = offset // (out_h * out_w)
        y = (offset // out_w) % out_h
        x = offset % out_w
        n = plane // channels
        c = plane % channels

        sample_base = samples + n * sample_stride_n + c * sample_stride_c
        sample_w = tl.load(sample_base, valid, other=0)
        sample_h = tl.load(sample_base + sample_stride_axis, valid, other=0)
        start_y = _window_start(y, sample_h, height, kernel_h, out_h)
        start_x = _window_start(x, sample_w, width, kernel_w, out_w)
        start_y = start_y.to(index_dtype)
        start_x = start_x.to(index_dtype)
        valid &= (
            (start_y >= 0)
            & (start_y <= height - kernel_h)
            & (start_x >= 0)
            & (start_x <= width - kernel_w)
        )
        window_base = inp + n * stride_n + c * stride_c + start_y * stride_h
        window_base += start_x * stride_w
        best = tl.load(window_base, valid, other=-float("inf")).to(tl.float32)
        best_offset = tl.full((block,), 0, index_dtype)
        for k in range(1, kernel_h * kernel_w):
            row = (k // kernel_w).to(index_dtype)
            col = (k % kernel_w).to(index_dtype)
            value = tl.load(
                window_base + row * stride_h + col * stride_w,
                valid,
                other=-float("inf"),
            ).to(tl.float32)
            take = (value > best) | (value != value)
            best = tl.where(take, value, best)
            if return_indices:
                best_offset = tl.where(take, row * width + col, best_offset)
        tl.store(output + offset, best, offset < total)
        if return_indices:
            tl.store(
                indices + offset,
                start_y * width + start_x + best_offset,
                offset < total,
            )


@triton.jit
def _replace_max(best, value):
    return (value > best) | (value != value)


@triton.jit
def _pool_2x2(top_left, top_right, bottom_left, bottom_right):
    take_top_right = _replace_max(top_left, top_right)
    take_bottom_right = _replace_max(bottom_left, bottom_right)
    top_best = tl.where(take_top_right, top_right, top_left)
    bottom_best = tl.where(take_bottom_right, bottom_right, bottom_left)
    take_bottom = _replace_max(top_best, bottom_best)
    value = tl.where(take_bottom, bottom_best, top_best)
    dx = tl.where(take_bottom, take_bottom_right, take_top_right).to(tl.int32)
    dy = take_bottom.to(tl.int32)
    return value, dx, dy


@libentry()
@triton.jit(
    do_not_specialize=[
        "rows",
        "channels",
        "height",
        "width",
        "out_h",
        "out_w",
        "sample_stride_n",
        "sample_stride_c",
        "sample_stride_axis",
    ]
)
def _fractional_max_pool2d_rows(
    inp,
    samples,
    output,
    indices,
    rows,
    channels,
    height,
    width,
    out_h,
    out_w,
    sample_stride_n,
    sample_stride_c,
    sample_stride_axis,
    return_indices: tl.constexpr,
    block_rows: tl.constexpr,
    block_out: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(rows, block_rows), tl.num_programs(0)):
        row = pid * block_rows + tl.arange(0, block_rows)
        plane = row // out_h
        row_valid = row < rows
        n = plane // channels
        c = plane % channels
        sample_base = samples + n * sample_stride_n + c * sample_stride_c
        sample_w = tl.load(sample_base, row_valid, other=0)
        sample_h = tl.load(sample_base + sample_stride_axis, row_valid, other=0)
        start_y = _window_start(row % out_h, sample_h, height, 2, out_h)
        out_x = tl.arange(0, block_out)
        row_valid &= (start_y >= 0) & (start_y <= height - 2)

        start_x = _window_start(out_x[None, :], sample_w[:, None], width, 2, out_w)
        valid = row_valid[:, None] & (out_x[None, :] < out_w)
        valid &= (start_x >= 0) & (start_x <= width - 2)
        # Compute the translated address for each valid window. Device loads
        # stay inside the two actual rows and need no padded UB gather.
        base = ((plane * height + start_y) * width)[:, None] + start_x
        top_left = tl.load(inp + base, valid, other=-float("inf")).to(tl.float32)
        top_right = tl.load(inp + base + 1, valid, other=-float("inf")).to(tl.float32)
        bottom_left = tl.load(inp + base + width, valid, other=-float("inf")).to(
            tl.float32
        )
        bottom_right = tl.load(inp + base + width + 1, valid, other=-float("inf")).to(
            tl.float32
        )
        value, dx, dy = _pool_2x2(top_left, top_right, bottom_left, bottom_right)
        offset = row[:, None] * out_w + out_x[None, :]
        mask = (row[:, None] < rows) & (out_x[None, :] < out_w)
        tl.store(output + offset, value, mask)
        if return_indices:
            tl.store(
                indices + offset, (start_y[:, None] + dy) * width + start_x + dx, mask
            )


@libentry()
@triton.jit(
    do_not_specialize=[
        "planes",
        "channels",
        "height",
        "width",
        "out_h",
        "out_w",
        "sample_stride_n",
        "sample_stride_c",
        "sample_stride_axis",
    ]
)
def _fractional_max_pool2d_planes(
    inp,
    samples,
    output,
    indices,
    planes,
    channels,
    height,
    width,
    out_h,
    out_w,
    sample_stride_n,
    sample_stride_c,
    sample_stride_axis,
    return_indices: tl.constexpr,
    block_planes: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    for pid in range(
        tl.program_id(0), tl.cdiv(planes, block_planes), tl.num_programs(0)
    ):
        plane = pid * block_planes + tl.arange(0, block_planes)
        valid = plane < planes
        n = plane // channels
        c = plane % channels
        sample_base = samples + n * sample_stride_n + c * sample_stride_c
        sample_w = tl.load(sample_base, valid, other=0)
        sample_h = tl.load(sample_base + sample_stride_axis, valid, other=0)

        out_pos = tl.arange(0, block_out)
        start_y = _window_start(
            out_pos[None, :] // out_w, sample_h[:, None], height, 2, out_h
        )
        start_x = _window_start(
            out_pos[None, :] % out_w, sample_w[:, None], width, 2, out_w
        )
        start = tl.broadcast_to(start_y * width + start_x, (block_planes, block_out))
        legal = (
            (out_pos[None, :] < out_h * out_w)
            & (start_y >= 0)
            & (start_y <= height - 2)
            & (start_x >= 0)
            & (start_x <= width - 2)
        )
        win = tl.where(legal, start, 0)

        in_pos = tl.arange(0, block_in)
        data = tl.load(
            inp + plane[:, None] * (height * width) + in_pos[None, :],
            valid[:, None] & (in_pos[None, :] < height * width),
            other=0,
        ).to(tl.float32)
        value, dx, dy = _pool_2x2(
            tl.gather(data, win, axis=1),
            tl.gather(data, win + 1, axis=1),
            tl.gather(data, win + width, axis=1),
            tl.gather(data, win + width + 1, axis=1),
        )
        offset = plane[:, None] * (out_h * out_w) + out_pos[None, :]
        mask = valid[:, None] & (out_pos[None, :] < out_h * out_w)
        tl.store(output + offset, value, mask)
        if return_indices:
            tl.store(indices + offset, start + dy * width + dx, mask)


def fractional_max_pool2d(
    input: torch.Tensor,
    kernel_size,
    output_size=None,
    output_ratio=None,
    return_indices: bool = True,
    _random_samples=None,
):
    """Pool each input plane using two independent fractional window sequences."""
    logger.debug("GEMS_ASCEND FRACTIONAL_MAX_POOL2D")
    # ATen passes the random samples as its fourth positional argument.
    aten_call = isinstance(output_ratio, torch.Tensor)
    if aten_call:
        _random_samples, output_ratio = output_ratio, None

    if input.ndim not in (3, 4) or any(size == 0 for size in input.shape[1:]):
        raise ValueError("fractional_max_pool2d expects a nonempty CHW or NCHW plane")

    channels, height, width = input.shape[-3:]
    batches = input.shape[0] if input.ndim == 4 else 1
    kernel_h, kernel_w = (
        (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    )
    if output_size is None:
        if output_ratio is None:
            raise ValueError(
                "fractional_max_pool2d requires output_size or output_ratio"
            )
        ratio_h, ratio_w = (
            (output_ratio, output_ratio)
            if isinstance(output_ratio, (int, float))
            else output_ratio
        )
        out_h, out_w = int(height * ratio_h), int(width * ratio_w)
    else:
        out_h, out_w = (
            (output_size, output_size) if isinstance(output_size, int) else output_size
        )

    if (
        min(kernel_h, kernel_w) <= 0
        or min(out_h, out_w) < 0
        or out_h + kernel_h - 1 > height
        or out_w + kernel_w - 1 > width
    ):
        raise ValueError("fractional_max_pool2d has an invalid kernel or output size")

    if _random_samples is None:
        _random_samples = torch.empty(
            (batches, channels, 2), dtype=torch.float32, device=input.device
        )
        if _random_samples.numel():
            uniform_(_random_samples)
    elif (
        _random_samples.ndim != 3
        or _random_samples.shape[0] < batches
        or _random_samples.shape[1:] != (channels, 2)
        or _random_samples.device != input.device
        or (aten_call and _random_samples.dtype != input.dtype)
    ):
        raise ValueError("fractional_max_pool2d has invalid random samples")

    shape = (*input.shape[:-2], out_h, out_w)
    output = torch.empty(shape, dtype=input.dtype, device=input.device)
    indices = (
        torch.empty(shape, dtype=torch.int64, device=input.device)
        if return_indices
        else None
    )
    total = output.numel()
    if not total:
        return (output, indices) if return_indices else output

    input_strides = input.stride()
    sample_strides = _random_samples.stride()
    stride_n = input_strides[0] if input.ndim == 4 else 0
    stride_c, stride_h, stride_w = input_strides[-3:]
    # Older Ascend compilers lower some int32 divisions through FP32.
    span = max(
        total,
        input.numel(),
        sum((size - 1) * stride for size, stride in zip(input.shape, input_strides)),
        sum(
            (size - 1) * stride
            for size, stride in zip(_random_samples.shape, sample_strides)
        ),
    )
    wide_offsets = span >= 1 << 24
    # Limit launches by the vector-core count reported by the backend.
    grid_limit = get_codegen_config().max_grid_size[0]
    stage_input = (
        kernel_h == kernel_w == 2
        # Staged kernels divide only row or plane numbers, not flat offsets.
        and batches * channels * out_h < 1 << 24
        and span < 1 << 31
        and input.is_contiguous()
        and width <= _MAX_STAGED_ROW
    )

    with torch_device_fn.device(input.device):
        if stage_input:
            area = height * width
            output_area = out_h * out_w
            element_bytes = input.element_size()
            aligned_plane = (
                area <= 1024
                and output_area <= 256
                and area * element_bytes % 32 == 0
                and output_area * element_bytes % 32 == 0
            )
            tile_size = _STAGED_TILE_SIZE
            if area <= _MAX_STAGED_PLANE or aligned_plane:
                kernel = _fractional_max_pool2d_planes
                input_span, output_span = area, output_area
                groups = batches * channels
                if area > _MAX_STAGED_PLANE:
                    # Load two aligned planes per block to bound UB use.
                    tile_size = 2 * triton.next_power_of_2(area)
                else:
                    # Bound live per-output coordinates and four gather tiles.
                    block_capacity = max(1, 1024 // triton.next_power_of_2(output_area))
                    tile_size = min(
                        tile_size, block_capacity * triton.next_power_of_2(area)
                    )
            else:
                kernel = _fractional_max_pool2d_rows
                input_span, output_span = width, out_w
                groups = batches * channels * out_h
            block_in = triton.next_power_of_2(input_span)
            block_out = triton.next_power_of_2(output_span)
            block_groups = tile_size // block_in
            launch_options = {}
            if kernel is _fractional_max_pool2d_rows:
                block_groups = min(block_groups, max(2, 512 // block_in))
                tile_args = (block_groups, block_out)
                launch_options["multibuffer"] = False
            else:
                tile_args = (block_groups, block_in, block_out)
            programs = triton.cdiv(groups, block_groups)
            kernel[(min(programs, grid_limit),)](
                input,
                _random_samples,
                output,
                indices,
                groups,
                channels,
                height,
                width,
                out_h,
                out_w,
                *sample_strides,
                return_indices,
                *tile_args,
                enable_fp_fusion=False,
                **launch_options,
            )
            return (output, indices) if return_indices else output
        block = _DIRECT_BLOCK_SIZE
        _fractional_max_pool2d_kernel[(min(grid_limit, triton.cdiv(total, block)),)](
            input,
            _random_samples,
            output,
            indices,
            total,
            channels,
            height,
            width,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_n,
            stride_c,
            stride_h,
            stride_w,
            *sample_strides,
            return_indices,
            wide_offsets,
            block,
            enable_fp_fusion=False,
        )
    return (output, indices) if return_indices else output
