# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .uniform import uniform_

logger = logging.getLogger(__name__)


@triton.jit
def _logical(value, NEG: tl.constexpr):
    # Triton receives the underlying storage even for a lazy negative view.
    if NEG:
        # A subtraction from zero loses the sign of a zero on Ascend.
        uint: tl.constexpr = tl.uint32 if value.dtype == tl.float32 else tl.uint16
        sign: tl.constexpr = 0x80000000 if value.dtype == tl.float32 else 0x8000
        bits = value.to(uint, bitcast=True) ^ sign
        return bits.to(uint).to(value.dtype, bitcast=True)
    return value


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
    length,
    window,
    output_size,
):
    # Both branches must have the window's broadcast shape.
    position, sample = tl.broadcast(position, sample)
    dtype: tl.constexpr = sample.dtype
    sample = sample.to(tl.float32)
    if output_size == 1:
        start = tl.zeros(position.shape, tl.int32) + length - window
    elif output_size == 2:
        start = tl.where(position == 0, 0, length - window)
    else:
        if dtype == tl.float32:
            alpha = (length - window) / (output_size - 1)
            shifted = position.to(tl.float32) + sample
        else:
            numerator = _sample_precision((length - window).to(tl.int32), dtype)
            denominator = _sample_precision((output_size - 1).to(tl.int32), dtype)
            alpha = _sample_precision(numerator / denominator, dtype)
            shifted = _sample_precision(
                _sample_precision(position, dtype) + sample, dtype
            )
        shifted = _sample_precision(shifted * alpha, dtype).to(tl.int32)
        origin = _sample_precision(sample * alpha, dtype).to(tl.int32)
        start = tl.where(position == output_size - 1, length - window, shifted - origin)
    return start


_RUNTIME_GEOMETRY = (
    "planes",
    "channels",
    "depth",
    "height",
    "width",
    "od",
    "oh",
    "ow",
    "sn",
    "sc",
    "sd",
    "sh",
    "sw",
    "rn",
    "rc",
    "ra",
)
_RUNTIME_WINDOW = ("kd", "kh", "kw")


@triton.jit
def _plane_parameters(inp, samples, plane, channels, sn, sc, rn, rc):
    n = (plane // channels).to(tl.int64)
    c = (plane % channels).to(tl.int64)
    return inp + n * sn + c * sc, samples + n * rn + c * rc


@triton.jit
def _take(old, value, valid):
    # Traverse taps in D/H/W order. Keep the first maximum and the last NaN.
    return valid & ((value > old) | (value != value))


@libentry()
@triton.jit(do_not_specialize=_RUNTIME_GEOMETRY)
def _fractional_max_pool3d_plane(
    inp,
    samples,
    output,
    indices,
    planes,
    channels,
    depth,
    height,
    width,
    od,
    oh,
    ow,
    kd: tl.constexpr,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sn,
    sc,
    sd,
    sh,
    sw,
    rn,
    rc,
    ra,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    INDEX_I32: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_SAMPLES: tl.constexpr,
    WRITE_INDEX: tl.constexpr,
):
    slab_lanes = tl.arange(0, OUT)
    ub_lanes = tl.arange(0, IN)
    for slab in range(tl.program_id(0), planes.to(tl.int64) * od, tl.num_programs(0)):
        plane, z = slab // od, (slab % od).to(tl.int32)
        source, sample = _plane_parameters(
            inp, samples, plane, channels, sn, sc, rn, rc
        )
        d = _window_start(z, _logical(tl.load(sample), NEG_SAMPLES), depth, kd, od)
        h = _window_start(
            slab_lanes // ow,
            _logical(tl.load(sample + ra), NEG_SAMPLES),
            height,
            kh,
            oh,
        )
        w = _window_start(
            slab_lanes % ow,
            _logical(tl.load(sample + 2 * ra.to(tl.int64)), NEG_SAMPLES),
            width,
            kw,
            ow,
        )
        valid = slab_lanes < oh * ow
        in_bounds = valid & (h >= 0) & (h + kh <= height) & (w >= 0) & (w + kw <= width)
        origin = tl.where(in_bounds, h * sh + w * sw, 0).to(tl.int32)
        span = (height - 1) * sh + (width - 1) * sw + 1
        best = tl.full((OUT,), -float("inf"), tl.float32)
        if WRITE_INDEX:
            if INDEX_I32:
                base = (d * height + h) * width + w
            else:
                base = (d.to(tl.int64) * height + h.to(tl.int64)) * width + w.to(
                    tl.int64
                )
            winner = base
        for dz in tl.static_range(kd):
            plane_d = d + dz
            data = tl.load(
                source + plane_d.to(tl.int64) * sd + ub_lanes,
                (ub_lanes < span) & (plane_d >= 0) & (plane_d < depth),
                other=0,
            ).to(tl.float32)
            data = _logical(data, NEG_INPUT)
            for dy in tl.static_range(kh):
                for dx in tl.static_range(kw):
                    tap = origin + dy * sh + dx * sw
                    v = tl.gather(
                        data, tl.where(in_bounds, tap, 0).to(tl.int32), axis=0
                    )
                    take = _take(best, v, in_bounds)
                    best = tl.where(take, v, best)
                    if WRITE_INDEX:
                        offset_tap = (dz * height + dy) * width + dx
                        if not INDEX_I32:
                            offset_tap = offset_tap.to(tl.int64)
                        winner = tl.where(take, base + offset_tap, winner)
        offset = slab.to(tl.int64) * (oh * ow) + slab_lanes
        tl.store(output + offset, best, valid)
        if WRITE_INDEX:
            tl.store(indices + offset, winner, valid)


@triton.jit
def _strip_depth_pair(base, sh, offset, mask, left, right, NEG_INPUT: tl.constexpr):
    top = tl.load(base + offset, mask, other=0).to(tl.float32)
    bottom = tl.load((base + sh) + offset, mask, other=0).to(tl.float32)
    top = _logical(top, NEG_INPUT)
    bottom = _logical(bottom, NEG_INPUT)
    top_left = tl.gather(top, left, axis=1)
    top_right = tl.gather(top, right, axis=1)
    bottom_left = tl.gather(bottom, left, axis=1)
    bottom_right = tl.gather(bottom, right, axis=1)
    top_from_right = _take(top_left, top_right, True)
    bottom_from_right = _take(bottom_left, bottom_right, True)
    top_best = tl.where(top_from_right, top_right, top_left)
    bottom_best = tl.where(bottom_from_right, bottom_right, bottom_left)
    from_bottom = _take(top_best, bottom_best, True)
    return (
        tl.where(from_bottom, bottom_best, top_best),
        tl.where(from_bottom, bottom_from_right, top_from_right),
        from_bottom,
    )


@libentry()
@triton.jit(do_not_specialize=_RUNTIME_GEOMETRY + ("tiles",))
def _fractional_max_pool3d_strip(
    inp,
    samples,
    output,
    indices,
    tiles,
    channels,
    depth,
    height,
    width,
    od,
    oh,
    ow,
    kd: tl.constexpr,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sn,
    sc,
    sd,
    sh,
    sw,
    rn,
    rc,
    ra,
    ROWS: tl.constexpr,
    IN: tl.constexpr,
    COLS: tl.constexpr,
    ROW_FITS: tl.constexpr,
    INDEX_I32: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_SAMPLES: tl.constexpr,
    WRITE_INDEX: tl.constexpr,
):
    stripes_h = tl.cdiv(oh, ROWS)
    stripes_w = tl.cdiv(ow, COLS)
    per_slab = stripes_h * stripes_w
    rows = tl.arange(0, ROWS)
    columns = tl.arange(0, COLS)
    input_columns = tl.arange(0, IN)
    pid = tl.program_id(0)
    grid_stride = tl.num_programs(0)
    # Use the runtime launch count's width for division. Stepping by
    # iteration avoids overflowing the final tile increment near INT_MAX.
    if tiles.dtype != tl.int32:
        tiles = tiles.to(tl.int64)
    for iteration in range((tiles - pid - 1) // grid_stride + 1):
        tile = pid + iteration * grid_stride
        slab = tile // per_slab
        stripe = (tile - slab * per_slab).to(tl.int32)
        plane = slab // od
        z = (slab - plane * od).to(tl.int32)
        first_y = (stripe // stripes_w) * ROWS
        first_x = (stripe % stripes_w) * COLS
        source, sample = _plane_parameters(
            inp, samples, plane, channels, sn, sc, rn, rc
        )
        d = _window_start(z, _logical(tl.load(sample), NEG_SAMPLES), depth, kd, od)
        sample_h = _logical(tl.load(sample + ra), NEG_SAMPLES)
        sample_w = _logical(tl.load(sample + 2 * ra.to(tl.int64)), NEG_SAMPLES)
        y = first_y + rows
        x = first_x + columns
        h = _window_start(y, sample_h, height, kh, oh)
        w = _window_start(x, sample_w, width, kw, ow)
        h0 = _window_start(first_y, sample_h, height, kh, oh)
        w0 = tl.maximum(0, _window_start(first_x, sample_w, width, kw, ow))
        w1 = _window_start(tl.minimum(first_x + COLS, ow) - 1, sample_w, width, kw, ow)
        extent = (tl.minimum(width, w1 + kw) - w0 - 1) * sw + 1
        valid = (y[:, None] < oh) & (x[None, :] < ow)
        window_column = (w - w0) * sw
        row_legal = (y < oh) & (h >= 0) & (h + kh <= height)
        col_legal = (x < ow) & (w >= 0) & (w + kw <= width)
        d_legal = (d >= 0) & (d + kd <= depth)
        in_offset = ((h - h0) * sh)[:, None] + input_columns[None, :]
        depth_stride = sd.to(tl.int64)
        tile_base = source + (
            d.to(tl.int64) * depth_stride + h0.to(tl.int64) * sh + w0.to(tl.int64) * sw
        )
        if kd == 2 and kh == 2 and kw == 2 and (ROW_FITS or extent <= IN):
            # Each rectangular UB row covers both taps. Reuse the same two
            # gather indices for all four rows, regardless of fractional shifts.
            right_column = window_column + sw
            col_legal &= (window_column >= 0) & (right_column < extent)
            left = tl.broadcast_to(
                tl.where(col_legal, window_column, 0)[None, :], (ROWS, COLS)
            )
            right = tl.broadcast_to(
                tl.where(col_legal, right_column, 0)[None, :], (ROWS, COLS)
            )
            load_mask = d_legal & row_legal[:, None] & (input_columns[None, :] < extent)
            front, front_right, front_bottom = _strip_depth_pair(
                tile_base, sh, in_offset, load_mask, left, right, NEG_INPUT
            )
            back, back_right, back_bottom = _strip_depth_pair(
                tile_base + depth_stride,
                sh,
                in_offset,
                load_mask,
                left,
                right,
                NEG_INPUT,
            )
            window_legal = d_legal & row_legal[:, None] & col_legal[None, :]
            from_back = _take(front, back, window_legal)
            best = tl.where(
                window_legal, tl.where(from_back, back, front), -float("inf")
            )
            if WRITE_INDEX:
                from_bottom = window_legal & tl.where(
                    from_back, back_bottom, front_bottom
                )
                from_right = window_legal & tl.where(from_back, back_right, front_right)
                winner_offset = (
                    tl.where(from_back, height * width, 0)
                    + tl.where(from_bottom, width, 0)
                    + from_right.to(tl.int32)
                )
        else:
            best = tl.full((ROWS, COLS), -float("inf"), tl.float32)
            if WRITE_INDEX:
                winner_offset = tl.full((ROWS, COLS), 0, tl.int32)
            for dz in tl.range(kd, loop_unroll_factor=1):
                for dy in tl.range(kh, loop_unroll_factor=1):
                    base = tile_base + (dz * depth_stride + dy * sh)
                    if WRITE_INDEX:
                        row_offset = (dz * height + dy) * width
                    for begin in range(0, extent, IN):
                        data = tl.load(
                            (base + begin) + in_offset,
                            d_legal
                            & row_legal[:, None]
                            & (input_columns[None, :] < extent - begin),
                            other=0,
                        ).to(tl.float32)
                        data = _logical(data, NEG_INPUT)
                        for dx in tl.range(kw, loop_unroll_factor=1):
                            col = window_column + dx * sw - begin
                            in_segment = col_legal & (col >= 0) & (col < IN)
                            safe = tl.broadcast_to(
                                tl.where(in_segment, col, 0)[None, :], (ROWS, COLS)
                            )
                            value = tl.gather(data, safe, axis=1)
                            take = _take(
                                best,
                                value,
                                d_legal & row_legal[:, None] & in_segment[None, :],
                            )
                            best = tl.where(take, value, best)
                            if WRITE_INDEX:
                                winner_offset = tl.where(
                                    take, row_offset + dx, winner_offset
                                )
        out_base = (slab.to(tl.int64) * oh + first_y) * ow + first_x
        out_lane = rows[:, None] * ow + columns[None, :]
        tl.store(output + out_base + out_lane, best, valid)
        if WRITE_INDEX:
            idx_lane = (h - h0)[:, None] * width + (w - w0)[None, :] + winner_offset
            if INDEX_I32:
                idx_base = (d * height + h0) * width + w0
            else:
                idx_base = (d.to(tl.int64) * height + h0) * width + w0
            tl.store(indices + out_base + out_lane, idx_base + idx_lane, valid)


@libentry()
@triton.jit(do_not_specialize=_RUNTIME_GEOMETRY + _RUNTIME_WINDOW)
def _fractional_max_pool3d_generic(
    inp,
    samples,
    output,
    indices,
    planes,
    channels,
    depth,
    height,
    width,
    od,
    oh,
    ow,
    kd,
    kh,
    kw,
    sn,
    sc,
    sd,
    sh,
    sw,
    rn,
    rc,
    ra,
    OUT: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_SAMPLES: tl.constexpr,
    WRITE_INDEX: tl.constexpr,
):
    spatial = od.to(tl.int64) * oh * ow
    for tile in range(
        tl.program_id(0), tl.cdiv(planes * spatial, OUT), tl.num_programs(0)
    ):
        pos = tile.to(tl.int64) * OUT + tl.arange(0, OUT)
        valid = pos < planes * spatial
        source, sample = _plane_parameters(
            inp, samples, pos // spatial, channels, sn, sc, rn, rc
        )
        d = _window_start(
            ((pos // (oh.to(tl.int64) * ow)) % od).to(tl.int32),
            _logical(tl.load(sample, valid, 0), NEG_SAMPLES),
            depth,
            kd,
            od,
        )
        h = _window_start(
            ((pos // ow) % oh).to(tl.int32),
            _logical(tl.load(sample + ra, valid, 0), NEG_SAMPLES),
            height,
            kh,
            oh,
        )
        w = _window_start(
            (pos % ow).to(tl.int32),
            _logical(tl.load(sample + 2 * ra.to(tl.int64), valid, 0), NEG_SAMPLES),
            width,
            kw,
            ow,
        )
        bounds = valid & (d >= 0) & (d + kd <= depth) & (h >= 0) & (h + kh <= height)
        bounds &= (w >= 0) & (w + kw <= width)
        base = source + d.to(tl.int64) * sd + h.to(tl.int64) * sh + w.to(tl.int64) * sw
        first = (d.to(tl.int64) * height + h) * width + w
        best = tl.full((OUT,), -float("inf"), tl.float32)
        winner = first
        for dz in range(kd):
            for dy in range(kh):
                for dx in range(kw):
                    v = tl.load(
                        base
                        + dz.to(tl.int64) * sd
                        + dy.to(tl.int64) * sh
                        + dx.to(tl.int64) * sw,
                        bounds,
                        other=-float("inf"),
                    ).to(tl.float32)
                    v = _logical(v, NEG_INPUT)
                    take = _take(best, v, bounds)
                    best = tl.where(take, v, best)
                    if WRITE_INDEX:
                        winner = tl.where(
                            take,
                            first + (dz.to(tl.int64) * height + dy) * width + dx,
                            winner,
                        )
        tl.store(output + pos, best, valid)
        if WRITE_INDEX:
            tl.store(indices + pos, winner, valid)


@lru_cache(maxsize=None)
def _vector_cores(device):
    try:
        properties = torch.npu.get_device_properties(device)
    except (AttributeError, RuntimeError):
        return 0
    return getattr(properties, "vector_core_num", 0) or getattr(
        properties, "multi_processor_count", 0
    )


def _pool_grid(tiles, cores):
    # One persistent program per vector core; each program walks the remaining tiles.
    return (min(tiles, cores if cores else tiles, 65535),)


def _triple(size):
    return (size, size, size) if isinstance(size, (float, int)) else tuple(size)


def fractional_max_pool3d(
    input: torch.Tensor,
    kernel_size,
    output_size=None,
    output_ratio=None,
    return_indices: bool = True,
    _random_samples=None,
):
    """Pool CDHW or NCDHW along depth, height and width.

    Input supports float16, bfloat16 and float32. Optional random samples
    have shape (N, C, 3) on the input device, where N is at least the input
    batch size (one for CDHW). ATen samples must match the input dtype.
    The direct FlagGems API also accepts float32 samples for a narrower input.
    PyTorch 2.10 ATen requires output + kernel - 1 < input on each
    spatial axis. The direct API also accepts equality.
    """
    logger.debug("GEMS_ASCEND FRACTIONAL_MAX_POOL3D")
    # ATen's fourth argument is the random samples. The public API uses a ratio.
    aten_call = isinstance(output_ratio, torch.Tensor)
    if aten_call:
        _random_samples, output_ratio = output_ratio, None

    if input.ndim not in (4, 5) or any(size == 0 for size in input.shape[-4:]):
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
        stride_n = input.stride(0) if input.ndim == 5 else 0
        stride_c, stride_d, stride_h, stride_w = input.stride()[-4:]
        planes = batches * channels
        od, oh, ow = output_size
        span_w = (width - 1) * stride_w + 1
        span_hw = (height - 1) * stride_h + span_w
        output_area = oh * ow
        buffers = (input, _random_samples, output, indices)
        geometry = (
            channels,
            *spatial,
            *output_size,
            *kernel,
            stride_n,
            stride_c,
            stride_d,
            stride_h,
            stride_w,
            *_random_samples.stride(),
        )
        with torch_device_fn.device(input.device):
            cores = _vector_cores(input.device)
            if (
                stride_w > 0
                and stride_h >= span_w
                and span_hw <= 4096
                and output_area <= 1024
                and kernel[0] * kernel[1] * kernel[2] <= 64
            ):
                _fractional_max_pool3d_plane[_pool_grid(planes * od, cores)](
                    *buffers,
                    planes,
                    *geometry,
                    triton.next_power_of_2(span_hw),
                    max(16, triton.next_power_of_2(output_area)),
                    depth * height * width < (1 << 31),
                    input.is_neg(),
                    _random_samples.is_neg(),
                    return_indices,
                    enable_fp_fusion=False,
                )
            elif (
                0 < stride_w
                and span_w <= 4 * width
                and stride_h >= span_w
                and span_hw < (1 << 31)
                and kernel[0] * height * width < (1 << 31)
            ):
                in_tile = min(128, max(32, triton.next_power_of_2(span_w)))
                out_tile = min(64, max(16, triton.next_power_of_2(ow)))
                row_tile = max(2, min(16, 1024 // in_tile))
                tiles = (
                    planes * od * triton.cdiv(oh, row_tile) * triton.cdiv(ow, out_tile)
                )
                _fractional_max_pool3d_strip[_pool_grid(tiles, cores)](
                    *buffers,
                    tiles,
                    *geometry,
                    row_tile,
                    in_tile,
                    out_tile,
                    span_w <= in_tile,
                    depth * height * width <= (1 << 31),
                    input.is_neg(),
                    _random_samples.is_neg(),
                    return_indices,
                    enable_fp_fusion=False,
                )
            else:
                tile = 256
                _fractional_max_pool3d_generic[
                    _pool_grid(triton.cdiv(total, tile), cores)
                ](
                    *buffers,
                    planes,
                    *geometry,
                    tile,
                    input.is_neg(),
                    _random_samples.is_neg(),
                    return_indices,
                    enable_fp_fusion=False,
                )

    return (output, indices) if return_indices else output
