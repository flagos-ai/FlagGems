# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .uniform import uniform_

logger = logging.getLogger(__name__)


@triton.jit
def _sample_precision(value, dtype: tl.constexpr):
    value = value.to(tl.float32)
    if dtype == tl.float16 or dtype == tl.bfloat16:
        discarded_bits: tl.constexpr = 13 if dtype == tl.float16 else 16
        bits = value.to(tl.uint32, bitcast=True)
        bias: tl.constexpr = (1 << (discarded_bits - 1)) - 1
        bits += bias + ((bits >> discarded_bits) & 1)
        value_rne = ((bits >> discarded_bits) << discarded_bits).to(
            tl.float32, bitcast=True
        )
        if dtype == tl.float16:
            # Shifted positions are normal or are exact input samples. A
            # subnormal product still truncates to zero as a window offset.
            value_rne = tl.where(value >= 65520.0, float("inf"), value_rne)
        return value_rne
    return value


@triton.jit
def _window_start(
    position,
    sample,
    length: tl.constexpr,
    window: tl.constexpr,
    output_size: tl.constexpr,
):
    if output_size == 1:
        start = tl.full(position.shape, length - window, tl.int32)
    elif output_size == 2:
        start = tl.where(position == 0, 0, length - window)
    else:
        dtype: tl.constexpr = sample.dtype
        sample = sample.to(tl.float32)
        if dtype == tl.float32:
            alpha = (length - window) / (output_size - 1)
            shifted = position.to(tl.float32) + sample
        else:
            numerator = _sample_precision(tl.full((), length - window, tl.int32), dtype)
            denominator = _sample_precision(
                tl.full((), output_size - 1, tl.int32), dtype
            )
            alpha = _sample_precision(numerator / denominator, dtype)
            shifted = _sample_precision(
                _sample_precision(position, dtype) + sample, dtype
            )
        shifted = _sample_precision(shifted * alpha, dtype).to(tl.int32)
        origin = _sample_precision(sample * alpha, dtype).to(tl.int32)
        start = tl.where(position == output_size - 1, length - window, shifted - origin)
    return start


@libentry()
@triton.jit
def _fractional_max_pool3d_direct(
    inp,
    samples,
    output,
    indices,
    total,
    channels: tl.constexpr,
    depth: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    out_d: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    kernel_d: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_n: tl.constexpr,
    stride_c: tl.constexpr,
    stride_d: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    sample_stride_n: tl.constexpr,
    sample_stride_c: tl.constexpr,
    sample_stride_axis: tl.constexpr,
    return_indices: tl.constexpr,
    linear_type: tl.constexpr,
    address_type: tl.constexpr,
    index_type: tl.constexpr,
    block: tl.constexpr,
):
    offset = tl.program_id(0).to(linear_type) * block + tl.arange(0, block)
    valid = offset < total
    plane = offset // (out_d * out_h * out_w)
    z = (offset // (out_h * out_w)) % out_d
    y = (offset // out_w) % out_h
    x = offset % out_w
    n = plane // channels
    c = plane % channels

    n_addr = n.to(address_type)
    c_addr = c.to(address_type)
    sample_base = samples + n_addr * sample_stride_n + c_addr * sample_stride_c
    sample_d = tl.load(sample_base, valid, other=0)
    sample_h = tl.load(sample_base + sample_stride_axis, valid, other=0)
    sample_w = tl.load(sample_base + 2 * sample_stride_axis, valid, other=0)
    start_d = _window_start(z.to(tl.int32), sample_d, depth, kernel_d, out_d)
    start_h = _window_start(y.to(tl.int32), sample_h, height, kernel_h, out_h)
    start_w = _window_start(x.to(tl.int32), sample_w, width, kernel_w, out_w)
    in_bounds = (
        valid
        & (start_d >= 0)
        & (start_d <= depth - kernel_d)
        & (start_h >= 0)
        & (start_h <= height - kernel_h)
        & (start_w >= 0)
        & (start_w <= width - kernel_w)
    )
    base = inp + n_addr * stride_n + c_addr * stride_c
    base += (
        start_d.to(address_type) * stride_d
        + start_h.to(address_type) * stride_h
        + start_w.to(address_type) * stride_w
    )
    best = tl.load(base, in_bounds, other=-float("inf")).to(tl.float32)
    best_offset = tl.full((block,), 0, index_type)
    for tap in tl.range(1, kernel_d * kernel_h * kernel_w):
        d = tap // (kernel_h * kernel_w)
        h = (tap // kernel_w) % kernel_h
        w = tap % kernel_w
        value = tl.load(
            base
            + d.to(address_type) * stride_d
            + h.to(address_type) * stride_h
            + w.to(address_type) * stride_w,
            in_bounds,
            other=-float("inf"),
        ).to(tl.float32)
        take = (value > best) | (value != value)
        best = tl.where(take, value, best)
        if return_indices:
            index = (d.to(index_type) * height + h) * width + w
            best_offset = tl.where(take, index, best_offset)

    tl.store(output + offset, best, valid)
    if return_indices:
        start = (start_d.to(index_type) * height + start_h) * width + start_w
        tl.store(indices + offset, start + best_offset, valid)


@triton.jit
def _choose_right(left, right):
    return (right > left) | (right != right)


@triton.jit
def _pool_two_rows(top_left, top_right, bottom_left, bottom_right):
    choose_top_right = _choose_right(top_left, top_right)
    choose_bottom_right = _choose_right(bottom_left, bottom_right)
    top = tl.where(choose_top_right, top_right, top_left)
    bottom = tl.where(choose_bottom_right, bottom_right, bottom_left)
    choose_bottom = _choose_right(top, bottom)
    return (
        tl.where(choose_bottom, bottom, top),
        tl.where(choose_bottom, choose_bottom_right, choose_top_right).to(tl.int32),
        choose_bottom.to(tl.int32),
    )


@triton.jit
def _read_depth_pair(
    inp,
    row_base,
    row_valid,
    start_x,
    regular,
    width: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
    split_columns: tl.constexpr,
):
    columns = tl.arange(0, block_in)
    mask = row_valid[:, None] & (columns[None, :] < width)
    top = tl.load(inp + row_base[:, None] + columns[None, :], mask, other=0)
    bottom = tl.load(inp + row_base[:, None] + width + columns[None, :], mask, other=0)
    top = top.to(tl.float32)
    bottom = bottom.to(tl.float32)
    if split_columns and regular:
        shape: tl.constexpr = (row_base.shape[0], block_out, 2)
        top_left, top_right = tl.split(tl.reshape(top, shape))
        bottom_left, bottom_right = tl.split(tl.reshape(bottom, shape))
    else:
        top_left = tl.gather(top, start_x, axis=1)
        top_right = tl.gather(top, start_x + 1, axis=1)
        bottom_left = tl.gather(bottom, start_x, axis=1)
        bottom_right = tl.gather(bottom, start_x + 1, axis=1)
    return _pool_two_rows(top_left, top_right, bottom_left, bottom_right)


@libentry()
@triton.jit
def _fractional_max_pool3d_rows(
    inp,
    samples,
    output,
    indices,
    rows,
    channels: tl.constexpr,
    depth: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    out_d: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    sample_stride_n: tl.constexpr,
    sample_stride_c: tl.constexpr,
    sample_stride_axis: tl.constexpr,
    return_indices: tl.constexpr,
    block_rows: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    valid_row = row < rows
    plane = row // (out_d * out_h)
    samples += (plane // channels) * sample_stride_n + (
        plane % channels
    ) * sample_stride_c
    sample_d = tl.load(samples, valid_row, other=0)
    sample_h = tl.load(samples + sample_stride_axis, valid_row, other=0)
    sample_w = tl.load(samples + 2 * sample_stride_axis, valid_row, other=0)
    start_d = _window_start((row // out_h) % out_d, sample_d, depth, 2, out_d)
    start_h = _window_start(row % out_h, sample_h, height, 2, out_h)
    x = tl.arange(0, block_out)
    can_split: tl.constexpr = (
        return_indices and height * width > 1024 and width == 2 * out_w
    )
    if can_split:
        # For alpha=2, rounding can shift a window only by crossing the next
        # fixed half-integer boundary. The distance to that boundary is
        # independent of x, and the rounding interval grows with x here.
        last = tl.full((block_rows,), out_w - 2, tl.int32)
        last_start = _window_start(last, sample_w, width, 2, out_w)
        shifted = (last_start != 2 * last) | (sample_w < 0) | (sample_w >= 1)
        regular = tl.max((shifted & valid_row).to(tl.int32), axis=0) == 0
    else:
        regular = False

    if regular:
        start_x = tl.broadcast_to(2 * x[None, :], (block_rows, block_out))
    else:
        start_x = _window_start(x[None, :], sample_w[:, None], width, 2, out_w)
        start_x = tl.broadcast_to(start_x, (block_rows, block_out))
    legal_x = (x[None, :] < out_w) & (start_x >= 0) & (start_x <= width - 2)
    window_x = tl.where(legal_x, start_x, 0)

    row_address = ((plane * depth + start_d) * height + start_h) * width
    row_bounds = valid_row & (start_d >= 0) & (start_d <= depth - 2)
    row_bounds &= (start_h >= 0) & (start_h <= height - 2)
    front, front_dx, front_dy = _read_depth_pair(
        inp,
        row_address,
        row_bounds,
        window_x,
        regular,
        width,
        block_in,
        block_out,
        can_split,
    )
    back, back_dx, back_dy = _read_depth_pair(
        inp,
        row_address + height * width,
        row_bounds,
        window_x,
        regular,
        width,
        block_in,
        block_out,
        can_split,
    )
    choose_back = _choose_right(front, back)
    offset = row[:, None] * out_w + x[None, :]
    mask = valid_row[:, None] & (x[None, :] < out_w)
    tl.store(output + offset, tl.where(choose_back, back, front), mask)
    if return_indices:
        dx = tl.where(choose_back, back_dx, front_dx)
        dy = tl.where(choose_back, back_dy, front_dy)
        spatial = (
            (start_d[:, None] + choose_back.to(tl.int32)) * height
            + start_h[:, None]
            + dy
        ) * width
        tl.store(indices + offset, spatial + start_x + dx, mask)


@libentry()
@triton.jit
def _fractional_max_pool3d_owned_rows(
    inp,
    samples,
    output,
    indices,
    channels: tl.constexpr,
    depth: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    out_d: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    sample_stride_n: tl.constexpr,
    sample_stride_c: tl.constexpr,
    sample_stride_axis: tl.constexpr,
    return_indices: tl.constexpr,
    block_rows: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    slabs_per_plane: tl.constexpr = out_d * tl.cdiv(out_h, block_rows)
    stripes_per_slab: tl.constexpr = tl.cdiv(out_h, block_rows)
    tile = tl.program_id(0)
    plane = tile // slabs_per_plane
    slab = (tile // stripes_per_slab) % out_d
    y = (tile % stripes_per_slab) * block_rows + tl.arange(0, block_rows)
    valid_row = y < out_h
    sample_base = samples + (plane // channels) * sample_stride_n
    sample_base += (plane % channels) * sample_stride_c
    sample_d = tl.load(sample_base)
    sample_h = tl.load(sample_base + sample_stride_axis)
    sample_w = tl.load(sample_base + 2 * sample_stride_axis)
    start_d = _window_start(slab, sample_d, depth, 2, out_d)
    start_h = _window_start(y, sample_h, height, 2, out_h)
    x = tl.arange(0, block_out)
    # Each tile uses one sample to test whether the columns are regular.
    last = tl.full((), out_w - 2, tl.int32)
    last_start = _window_start(last, sample_w, width, 2, out_w)
    regular = (last_start == 2 * last) & (sample_w >= 0) & (sample_w < 1)

    if regular:
        start_x = tl.broadcast_to(2 * x[None, :], (block_rows, block_out))
    else:
        start_x = _window_start(x[None, :], sample_w, width, 2, out_w)
        start_x = tl.broadcast_to(start_x, (block_rows, block_out))
    legal_x = (x[None, :] < out_w) & (start_x >= 0) & (start_x <= width - 2)
    window_x = tl.where(legal_x, start_x, 0)

    row_address = ((plane * depth + start_d) * height + start_h) * width
    row_bounds = valid_row & (start_d >= 0) & (start_d <= depth - 2)
    row_bounds &= (start_h >= 0) & (start_h <= height - 2)
    front, front_dx, front_dy = _read_depth_pair(
        inp,
        row_address,
        row_bounds,
        window_x,
        regular,
        width,
        block_in,
        block_out,
        True,
    )
    back, back_dx, back_dy = _read_depth_pair(
        inp,
        row_address + height * width,
        row_bounds,
        window_x,
        regular,
        width,
        block_in,
        block_out,
        True,
    )
    choose_back = _choose_right(front, back)
    row = (plane * out_d + slab) * out_h + y
    offset = row[:, None] * out_w + x[None, :]
    mask = valid_row[:, None] & (x[None, :] < out_w)
    tl.store(output + offset, tl.where(choose_back, back, front), mask)
    if return_indices:
        dx = tl.where(choose_back, back_dx, front_dx)
        dy = tl.where(choose_back, back_dy, front_dy)
        spatial = (
            (start_d + choose_back.to(tl.int32)) * height + start_h[:, None] + dy
        ) * width
        tl.store(indices + offset, spatial + start_x + dx, mask)


@triton.jit
def _pool_depth_plane(data, window, width: tl.constexpr):
    return _pool_two_rows(
        tl.gather(data, window, axis=0),
        tl.gather(data, window + 1, axis=0),
        tl.gather(data, window + width, axis=0),
        tl.gather(data, window + width + 1, axis=0),
    )


@libentry()
@triton.jit
def _fractional_max_pool3d_slabs(
    inp,
    samples,
    output,
    indices,
    channels: tl.constexpr,
    depth: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    out_d: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    sample_stride_n: tl.constexpr,
    sample_stride_c: tl.constexpr,
    sample_stride_axis: tl.constexpr,
    return_indices: tl.constexpr,
    block_in: tl.constexpr,
    block_out: tl.constexpr,
):
    slab = tl.program_id(0)
    plane = slab // out_d
    sample_ptr = samples + (plane // channels) * sample_stride_n
    sample_ptr += (plane % channels) * sample_stride_c
    sample_d = tl.load(sample_ptr)
    sample_h = tl.load(sample_ptr + sample_stride_axis)
    sample_w = tl.load(sample_ptr + 2 * sample_stride_axis)

    out_pos = tl.arange(0, block_out)
    start_d = _window_start(slab % out_d, sample_d, depth, 2, out_d)
    start_h = _window_start(out_pos // out_w, sample_h, height, 2, out_h)
    start_w = _window_start(out_pos % out_w, sample_w, width, 2, out_w)
    spatial_start = start_h * width + start_w
    legal = (out_pos < out_h * out_w) & (start_h >= 0) & (start_h <= height - 2)
    legal &= (start_w >= 0) & (start_w <= width - 2)
    location = tl.where(legal, spatial_start, 0)

    in_pos = tl.arange(0, block_in)
    plane_size: tl.constexpr = height * width
    base = inp + (plane * depth + start_d) * plane_size
    mask = (in_pos < plane_size) & (start_d >= 0) & (start_d <= depth - 2)
    front = tl.load(base + in_pos, mask, other=0).to(tl.float32)
    back = tl.load(base + plane_size + in_pos, mask, other=0).to(tl.float32)

    front, front_dx, front_dy = _pool_depth_plane(front, location, width)
    back, back_dx, back_dy = _pool_depth_plane(back, location, width)
    choose_back = _choose_right(front, back)
    offset = slab * (out_h * out_w) + out_pos
    valid = out_pos < out_h * out_w
    tl.store(output + offset, tl.where(choose_back, back, front), valid)
    if return_indices:
        dx = tl.where(choose_back, back_dx, front_dx)
        dy = tl.where(choose_back, back_dy, front_dy)
        dz = start_d + choose_back.to(tl.int32)
        tl.store(
            indices + offset, dz * plane_size + spatial_start + dy * width + dx, valid
        )


def _triple(size):
    return (size, size, size) if isinstance(size, (float, int)) else tuple(size)


def _max_storage_offset(tensor):
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )


def fractional_max_pool3d(
    input: torch.Tensor,
    kernel_size,
    output_size=None,
    output_ratio=None,
    return_indices: bool = True,
    _random_samples=None,
):
    """Pool CDHW or NCDHW using fractional windows along depth, height and width."""
    logger.debug("GEMS_ASCEND FRACTIONAL_MAX_POOL3D")
    # ATen's fourth argument is the random samples. The public API uses a ratio.
    aten_call = isinstance(output_ratio, torch.Tensor)
    if aten_call:
        _random_samples, output_ratio = output_ratio, None

    if input.ndim not in (4, 5) or any(size == 0 for size in input.shape[1:]):
        raise ValueError("fractional_max_pool3d expects nonempty CDHW or NCDHW planes")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            "fractional_max_pool3d expects float16, bfloat16 or float32 input"
        )

    channels, depth, height, width = input.shape[-4:]
    batches = input.shape[0] if input.ndim == 5 else 1
    spatial = (depth, height, width)
    kernel = _triple(kernel_size)
    if output_size is None:
        if output_ratio is None:
            raise ValueError(
                "fractional_max_pool3d requires output_size or output_ratio"
            )
        ratio = _triple(output_ratio)
        if len(ratio) != 3:
            raise ValueError("fractional_max_pool3d expects three output ratios")
        output_size = tuple(int(size * scale) for size, scale in zip(spatial, ratio))
    else:
        output_size = _triple(output_size)
    if (
        len(kernel) != 3
        or len(output_size) != 3
        or any(
            win <= 0
            or win > size
            or out < 0
            or out + win - 1 > size
            or (aten_call and out + win - 1 == size)
            for size, win, out in zip(spatial, kernel, output_size)
        )
    ):
        raise ValueError("fractional_max_pool3d has an invalid kernel or output size")

    if _random_samples is None:
        _random_samples = torch.empty(
            (batches, channels, 3), dtype=input.dtype, device=input.device
        )
        if _random_samples.numel():
            uniform_(_random_samples)
    elif (
        _random_samples.ndim != 3
        or _random_samples.shape[0] < batches
        or _random_samples.shape[1:] != (channels, 3)
        or _random_samples.device != input.device
        or _random_samples.dtype not in (input.dtype, torch.float32)
        or (aten_call and _random_samples.dtype != input.dtype)
    ):
        raise ValueError("fractional_max_pool3d has invalid random samples")

    shape = (*input.shape[:-3], *output_size)
    output = torch.empty(shape, dtype=input.dtype, device=input.device)
    indices = (
        torch.empty(shape, dtype=torch.int64, device=input.device)
        if return_indices
        else None
    )
    total = output.numel()
    if total:
        # The Ascend unstructured load cannot lower large noncontiguous strides.
        if not input.is_contiguous() and max(input.stride()) >= (1 << 24):
            input = input.contiguous()
        if not _random_samples.is_contiguous() and max(_random_samples.stride()) >= (
            1 << 24
        ):
            _random_samples = _random_samples.contiguous()
        stride_n = input.stride(0) if input.ndim == 5 else 0
        # Some Ascend compiler versions lower int32 div/mod via FP32.
        max_address = max(
            _max_storage_offset(input), _max_storage_offset(_random_samples)
        )
        wide_offsets = max(total, input.numel(), max_address) >= (1 << 24)
        stage_input = kernel == (2, 2, 2) and input.is_contiguous() and not wide_offsets
        out_d, out_h, out_w = output_size
        stage_rows = stage_input and 4 <= out_w <= width <= 256
        area = height * width
        small_sparse_plane = 16 <= area <= 128 and max(output_size) <= 2
        dense_small_plane = (
            stage_rows and height == 2 * out_h and width == 2 * out_w and area <= 1024
        )
        stage_slabs = (
            stage_input
            and return_indices
            and (small_sparse_plane or dense_small_plane)
            and batches * channels * out_d >= 32
        )
        with torch_device_fn.device(input.device):
            if stage_slabs:
                _fractional_max_pool3d_slabs[(batches * channels * out_d,)](
                    input,
                    _random_samples,
                    output,
                    indices,
                    channels,
                    *spatial,
                    *output_size,
                    *_random_samples.stride(),
                    return_indices,
                    triton.next_power_of_2(height * width),
                    16 if small_sparse_plane else triton.next_power_of_2(out_h * out_w),
                    enable_fp_fusion=False,
                )
            elif stage_rows:
                rows = batches * channels * out_d * out_h
                block_in = triton.next_power_of_2(width)
                block_out = triton.next_power_of_2(out_w)
                # A singleton dimension on either side of the 2-D gather
                # cannot be lowered by the Ascend compiler.
                block_rows = min(
                    1024 // block_in, triton.next_power_of_2(max(2, rows // 48))
                )
                if (
                    return_indices
                    and area > 1024
                    and height == 2 * out_h
                    and width == 2 * out_w
                    and block_rows >= 16
                ):
                    tiles = batches * channels * out_d * triton.cdiv(out_h, block_rows)
                    _fractional_max_pool3d_owned_rows[(tiles,)](
                        input,
                        _random_samples,
                        output,
                        indices,
                        channels,
                        *spatial,
                        *output_size,
                        *_random_samples.stride(),
                        return_indices,
                        block_rows,
                        block_in,
                        block_out,
                        enable_fp_fusion=False,
                    )
                    return output, indices
                _fractional_max_pool3d_rows[(triton.cdiv(rows, block_rows),)](
                    input,
                    _random_samples,
                    output,
                    indices,
                    rows,
                    channels,
                    *spatial,
                    *output_size,
                    *_random_samples.stride(),
                    return_indices,
                    block_rows,
                    block_in,
                    block_out,
                    enable_fp_fusion=False,
                )
            else:
                block = 256
                _fractional_max_pool3d_direct[(triton.cdiv(total, block),)](
                    input,
                    _random_samples,
                    output,
                    indices,
                    total,
                    channels,
                    *spatial,
                    *output_size,
                    *kernel,
                    stride_n,
                    *input.stride()[-4:],
                    *_random_samples.stride(),
                    return_indices,
                    tl.int64 if total >= (1 << 24) else tl.int32,
                    tl.int64 if max_address >= (1 << 31) else tl.int32,
                    tl.int64 if depth * height * width > (1 << 31) else tl.int32,
                    block,
                    enable_fp_fusion=False,
                )

    return (output, indices) if return_indices else output
