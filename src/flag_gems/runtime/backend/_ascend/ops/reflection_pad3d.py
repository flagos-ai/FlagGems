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
import operator

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import can_use_int32_index

logger = logging.getLogger(__name__)


@triton.jit
def _reflect(coordinate, pad, length):
    mirrored = tl.abs(coordinate - pad.to(coordinate.dtype))
    edge = (length.to(coordinate.dtype) - 1) * 2
    return tl.minimum(mirrored, edge - mirrored)


@triton.jit
def _lane_div(lane, reciprocal, shift):
    return ((lane.to(tl.uint32) * reciprocal.to(tl.uint32)) >> shift).to(tl.int32)


def _divider(block, divisor):
    # For lane < block, rounding the reciprocal up adds < 1/divisor.
    # With block <= 8192 the intermediate product fits in uint32.
    shift = (block * divisor - 1).bit_length()
    return triton.cdiv(1 << shift, divisor), shift


@triton.jit
def _split_axis(base, delta, size, BLOCK: tl.constexpr):
    # Keep the potentially large quotient scalar. Vector division on Ascend
    # can round offsets beyond the exact integer range of float32.
    outer = base // size
    start = base - outer * size
    # delta < BLOCK. Large dimensions can cross at most one boundary.
    local = tl.minimum(start, BLOCK).to(tl.int32) + delta
    carry = local // tl.minimum(size, BLOCK).to(tl.int32)
    carry = tl.where(size > BLOCK, (delta >= size - start).to(tl.int32), carry)
    return outer, carry, start + delta - carry * size


@libentry()
@triton.jit(
    do_not_specialize=[
        "elements",
        "C",
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "FRONT",
        "TOP",
        "LEFT",
        "SN",
        "SC",
        "SD",
        "SH",
        "SW",
        "TN",
        "TC",
        "TD",
        "TH",
        "TW",
    ]
)
def _reflection_pad3d_flat(
    source,
    destination,
    elements,
    C,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    FRONT,
    TOP,
    LEFT,
    SN,
    SC,
    SD,
    SH,
    SW,
    TN,
    TC,
    TD,
    TH,
    TW,
    PACK: tl.constexpr,
    DENSE: tl.constexpr,
    COPY: tl.constexpr,
    WIDE: tl.constexpr,
    NEGATE: tl.constexpr,
    CONJUGATE: tl.constexpr,
    COMPONENT_WORDS: tl.constexpr,
    FLOAT_SIGN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if WIDE:
        elements = elements.to(tl.int64)
    for block in range(tl.program_id(0), tl.cdiv(elements, BLOCK), tl.num_programs(0)):
        if WIDE:
            block = block.to(tl.int64)
        offset = block * BLOCK + tl.arange(0, BLOCK)
        if DENSE and COPY:
            source_offset = offset
            destination_offset = offset
        else:
            base = block * (BLOCK // PACK)
            delta = tl.arange(0, BLOCK) // PACK
            row, dy, w = _split_axis(base, delta, OW, BLOCK)
            plane, dz, h = _split_axis(row, dy, OH, BLOCK)
            channel, dc, d = _split_axis(plane, dz, OD, BLOCK)
            if COPY:
                iw = w
                ih = h
                id_ = d
            else:
                iw = _reflect(w, LEFT, W)
                ih = _reflect(h, TOP, H)
                id_ = _reflect(d, FRONT, D)
            if DENSE:
                nc = channel + dc
                source_offset = (((nc * D + id_) * H + ih) * W + iw) * PACK
                destination_offset = offset
            else:
                batch, dn, c = _split_axis(channel, dc, C, BLOCK)
                n = batch + dn
                source_offset = (n * SN + c * SC + id_ * SD + ih * SH + iw * SW) * PACK
                destination_offset = (
                    n * TN + c * TC + d * TD + h * TH + w * TW
                ) * PACK + offset % PACK
            source_offset += offset % PACK
        mask = offset < elements
        value = tl.load(source + source_offset, mask, other=0)
        if NEGATE or CONJUGATE:
            word = offset % PACK
            if FLOAT_SIGN:
                flip = word % COMPONENT_WORDS == COMPONENT_WORDS - 1
                if CONJUGATE:
                    flip &= (word >= COMPONENT_WORDS) != NEGATE
                value ^= tl.where(flip, FLOAT_SIGN, 0).to(value.dtype)
            elif PACK == 2:
                # A two-word integer negation carries into the high word if
                # its low word is zero.
                low = tl.load(source + source_offset - word, mask, other=0)
                value = tl.where(word == 0, -value, ~value + (low == 0).to(value.dtype))
            else:
                value = -value
        tl.store(destination + destination_offset, value, mask)


@triton.jit
def _slab_indices(tile, height_tiles, rows, row, iw, H, OH, W, TOP, step):
    h_start = (tile % height_tiles) * rows
    count = tl.minimum(rows, OH - h_start)
    # Minimum reflected row on [lo, hi], including a crossing through zero.
    lo = h_start - TOP
    hi = lo + count - 1
    start = tl.maximum(-hi, tl.minimum(tl.maximum(lo, 0), 2 * (H - 1) - hi))
    ih = _reflect(h_start + tl.minimum(row, count.to(tl.int32) - 1), TOP, H)
    return h_start, count, start, ((ih - start).to(tl.int32) * W + iw) * step


@triton.jit
def _reverse_strip(source, destination, end, length, dst, SINGLE: tl.constexpr):
    lane = tl.arange(0, 128)
    for start in range(0, 128 if SINGLE else length, 128):
        base = tl.maximum(0, end - start - 127)
        values = tl.load(source + base + lane)
        if values.dtype == tl.int16:
            values = values.to(tl.float16, bitcast=True)
        index = tl.maximum(end - start - base - lane, 0)
        data = tl.gather(values, index, 0)
        tl.store(
            destination + dst + start + lane,
            data.to(destination.dtype.element_ty, bitcast=True),
            lane < length - start,
        )


@libentry()
@triton.jit(
    do_not_specialize=[
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "FRONT",
        "TOP",
        "LEFT",
        "rows",
        "height_tiles",
        "tiles",
        "width_reciprocal",
        "width_shift",
        "src_step",
        "dst_step",
        "step_reciprocal",
        "step_shift",
    ]
)
def _reflection_pad3d_slab(
    source,
    destination,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    FRONT,
    TOP,
    LEFT,
    rows,
    height_tiles,
    tiles,
    width_reciprocal,
    width_shift,
    src_step,
    dst_step,
    step_reciprocal,
    step_shift,
    REUSE: tl.constexpr,
    WHOLE_PLANE: tl.constexpr,
    STRIDED_OUT: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if src_step is None:
        src_step = 1
        dst_step = 1
    lane = tl.arange(0, BLOCK)
    row = _lane_div(lane, width_reciprocal, width_shift)
    # Physical lanes cover the gaps too. Only the view's lanes are stored.
    if STRIDED_OUT:
        logical = _lane_div(lane, step_reciprocal, step_shift)
        col = logical - row * OW
        selected = logical * dst_step == lane
    else:
        col = lane - row * OW
    iw = _reflect(col, LEFT, W)
    if WHOLE_PLANE:
        # Both planes fit. Build a single map for every depth and channel.
        h_start = 0
        start = 0
        count = OH
        index = _reflect(tl.minimum(row, OH - 1), TOP, H) * W + iw
    elif REUSE:
        h_start, count, start, index = _slab_indices(
            tl.program_id(0), height_tiles, rows, row, iw, H, OH, W, TOP, src_step
        )
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if WIDE:
            tile = tile.to(tl.int64)
        plane = tile if WHOLE_PLANE else tile // height_tiles
        if not REUSE and not WHOLE_PLANE:
            h_start = (tile % height_tiles) * rows
            count = tl.minimum(rows, OH - h_start)
            first = _reflect(h_start, TOP, H)
            last = _reflect(h_start + count - 1, TOP, H)
            start = tl.minimum(first, last)
            start = tl.where((h_start <= TOP) & (TOP < h_start + count), 0, start)
        channel_plane = plane // OD
        id_ = _reflect(plane % OD, FRONT, D)
        source_offset = ((channel_plane * D + id_) * H + start) * W

        # Reflection is 1-Lipschitz, so these rows fit in the same contiguous
        # scratch span as the output. Convert only BF16 storage words for gather.
        length = (
            H * W
            if WHOLE_PLANE
            else (tl.minimum(count, H - start) * W - 1) * src_step + 1
        )
        src = tl.make_block_ptr(
            base=source + source_offset * src_step,
            shape=(length,),
            strides=(1,),
            offsets=(0,),
            block_shape=(BLOCK,),
            order=(0,),
        )
        values = tl.load(src, boundary_check=(0,), padding_option="zero")
        if values.dtype == tl.int16:
            values = values.to(tl.float16, bitcast=True)
        if not REUSE and not WHOLE_PLANE:
            ih = _reflect(h_start + tl.minimum(row, count.to(tl.int32) - 1), TOP, H)
            index = ((ih - start).to(tl.int32) * W + iw) * src_step
        gathered = tl.gather(values, index, 0)
        output = gathered.to(destination.dtype.element_ty, bitcast=True)
        base = destination + (plane * OH + h_start) * OW * dst_step
        if STRIDED_OUT:
            length = (count * OW - 1) * dst_step + 1
            tl.store(base + lane, output, (lane < length) & selected)
        else:
            dst = tl.make_block_ptr(
                base=base,
                shape=(count * OW,),
                strides=(1,),
                offsets=(0,),
                block_shape=(BLOCK,),
                order=(0,),
            )
            tl.store(dst, output, boundary_check=(0,))


@libentry()
@triton.jit(
    do_not_specialize=[
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "FRONT",
        "TOP",
        "LEFT",
        "tiles",
        "width_tiles",
        "columns",
        "src_step",
        "dst_step",
        "step_reciprocal",
        "step_shift",
    ]
)
def _reflection_pad3d_columns(
    source,
    destination,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    FRONT,
    TOP,
    LEFT,
    tiles,
    width_tiles,
    columns,
    BULK: tl.constexpr,
    SINGLE: tl.constexpr,
    src_step,
    dst_step,
    step_reciprocal,
    step_shift,
    STRIDED_OUT: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    if STRIDED_OUT:
        logical = _lane_div(lane, step_reciprocal, step_shift)
        selected = logical * dst_step == lane
    else:
        logical = lane
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        if WIDE:
            tile = tile.to(tl.int64)
        row = tile // width_tiles
        plane = row // OH
        ih = _reflect(row % OH, TOP, H)
        id_ = _reflect(plane % OD, FRONT, D)
        if BULK:
            # The two border strips are independent of the copy tile boundaries.
            # Only the first and last tiles of a row write them.
            offset = ((plane // OD * D + id_) * H + ih) * W
            col = tile % width_tiles * BLOCK
            right = OW - W - LEFT
            valid = lane < W - col
            x = tl.load(source + offset + col + lane, valid, other=0)
            y = destination + row * OW
            tl.store(y + LEFT + col + lane, x, valid)
            # Reverse contiguous strips in UB, independently of the copy
            # tile boundaries. OW <= 3 * W ensures a full 128-lane read fits.
            if col == 0:
                _reverse_strip(source + offset, y, LEFT, LEFT, 0, SINGLE)
            if col + BLOCK >= W:
                _reverse_strip(source + offset, y, W - 2, right, LEFT + W, SINGLE)
        else:
            col = tile % width_tiles * columns
            count = tl.minimum(columns, OW - col)
            first = _reflect(col, LEFT, W)
            last = _reflect(col + count - 1, LEFT, W)
            start = tl.where(
                (col <= LEFT) & (LEFT < col + count), 0, tl.minimum(first, last)
            )
            offset = (((plane // OD * D + id_) * H + ih) * W + start) * src_step
            src = tl.make_block_ptr(
                base=source + offset,
                shape=((tl.minimum(count, W - start) - 1) * src_step + 1,),
                strides=(1,),
                offsets=(0,),
                block_shape=(BLOCK,),
                order=(0,),
            )
            values = tl.load(src, boundary_check=(0,), padding_option="zero")
            if values.dtype == tl.int16:
                values = values.to(tl.float16, bitcast=True)
            iw = _reflect(col + tl.minimum(logical, count.to(tl.int32) - 1), LEFT, W)
            data = tl.gather(values, (iw - start).to(tl.int32) * src_step, 0)
            output = data.to(destination.dtype.element_ty, bitcast=True)
            base = destination + (row * OW + col) * dst_step
            if STRIDED_OUT:
                length = (count - 1) * dst_step + 1
                tl.store(base + lane, output, (lane < length) & selected)
            else:
                dst = tl.make_block_ptr(
                    base=base,
                    shape=(count,),
                    strides=(1,),
                    offsets=(0,),
                    block_shape=(BLOCK,),
                    order=(0,),
                )
                tl.store(dst, output, boundary_check=(0,))


def _pitch(tensor):
    """Return the element spacing of a flattened view, or zero for irregular strides."""
    if tensor.is_contiguous():
        return 1
    step = tensor.stride(-1)
    expected = step
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if size > 1 and stride != expected:
            return 0
        expected *= size
    return step


def _strides5(tensor):
    strides = tensor.stride()
    return (0, *strides) if tensor.ndim == 4 else strides


def _launch(input, out, front, top, left):
    # Wider elements are moved as adjacent 32-bit words. This also covers complex
    # storage without performing any floating-point or complex arithmetic.
    pack = max(1, input.element_size() // 4)
    negate = input.is_neg() != out.is_neg()
    conjugate = input.is_conj() != out.is_conj()
    has_view_bits = negate or conjugate
    word_bytes = input.element_size() // pack
    component_words = pack // (2 if input.is_complex() else 1)
    float_sign = (
        1 << (8 * word_bytes - 1)
        if has_view_bits and (input.is_floating_point() or input.is_complex())
        else 0
    )
    storage_type = None
    if pack > 1:
        storage_type = tl.uint32
    elif float_sign:
        storage_type = {1: tl.uint8, 2: tl.uint16, 4: tl.uint32}[word_bytes]
    elif input.dtype == torch.bfloat16:
        # Some Ascend lowering paths promote BF16 gathers to FP32 and back.
        # Move the original storage words to preserve NaN payloads as well.
        storage_type = tl.int16
    elif input.dtype == torch.bool:
        storage_type = tl.uint8
    source = triton.reinterpret(input, storage_type) if storage_type else input
    destination = triton.reinterpret(out, storage_type) if storage_type else out

    channels, depth, height, width = input.shape[-4:]
    out_depth, out_height, out_width = out.shape[-3:]
    elements = out.numel() * pack
    cores = CORE_NUM
    # One program per vector core reuses the width indices across tiles.
    # Grid-stride loops cover tensors larger than the launch grid.
    grid_limit = min(65535, cores)
    block = min(
        2048, max(128, triton.next_power_of_2(triton.cdiv(elements, 2 * cores)))
    )
    dense = input.is_contiguous() and out.is_contiguous()
    copy = front == top == left == 0 and (depth, height, width) == (
        out_depth,
        out_height,
        out_width,
    )
    wide = (
        elements + 4096 >= 2**31
        or not can_use_int32_index(input)
        or not can_use_int32_index(out)
        or (
            pack > 1
            and not dense
            and any(
                sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
                * pack
                >= 2**31 - pack
                for t in (input, out)
            )
        )
    )

    src_step, dst_step = _pitch(input), _pitch(out)
    span_width = max(width * src_step, out_width * dst_step)
    # The gather path needs both spans and index vectors in UB. A long
    # contiguous row can instead use a larger copy tile and two short strips.
    capacity = 4096
    if (
        0 < src_step <= 2048
        and 0 < dst_step <= 2048
        and (not copy or not dense)
        and not has_view_bits
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        bulk = (
            dense
            and span_width * 2 > capacity
            and 0 <= left
            and 0 <= out_width - width - left
        )
        if bulk or span_width > capacity:
            capacity = 8192 if bulk else 2048
            columns = capacity // max(src_step, dst_step)
            width_tiles = triton.cdiv(width if bulk else out_width, columns)
            tiles = out.numel() // out_width * width_tiles
            with torch_device_fn.device(input.device):
                _reflection_pad3d_columns[(min(grid_limit, tiles),)](
                    source,
                    destination,
                    depth,
                    height,
                    width,
                    out_depth,
                    out_height,
                    out_width,
                    front,
                    top,
                    left,
                    tiles,
                    width_tiles,
                    columns,
                    bulk,
                    bulk and max(left, out_width - width - left) <= 128,
                    src_step,
                    dst_step,
                    *_divider(capacity, dst_step),
                    dst_step != 1,
                    wide,
                    capacity,
                    multibuffer=False,
                )
            return
        slab = triton.next_power_of_2(
            max(512, min(capacity, min(out_height, 32) * span_width))
        )

        pitch = out_width * dst_step
        rows = min(out_height, slab // span_width)
        height_tiles = triton.cdiv(out_height, rows)
        planes = out.numel() // (out_height * out_width)
        tiles = planes * height_tiles
        # A whole number of planes per wave keeps each program on the
        # same row strip. The input and output spans stay in the same tile.
        grid = min(grid_limit, tiles)
        aligned_grid = grid // height_tiles * height_tiles
        fits_plane = (
            dense
            and max(height * width, out_height * out_width) <= slab
            and height_tiles == 1
        )
        # Precomputing the row map delays the first load. For dense data
        # reuse it across two or more waves with at least half a gather tile.
        amortize = not dense or (2 * slab >= capacity and tiles >= 2 * grid)
        whole_plane = amortize and fits_plane and slab == capacity
        reuse = bool(amortize and not fits_plane and aligned_grid)
        spacing = (
            (None,) * 4 if dense else (src_step, dst_step, *_divider(slab, dst_step))
        )
        if reuse:
            grid = aligned_grid
        with torch_device_fn.device(input.device):
            _reflection_pad3d_slab[(grid,)](
                source,
                destination,
                depth,
                height,
                width,
                out_depth,
                out_height,
                out_width,
                front,
                top,
                left,
                rows,
                height_tiles,
                tiles,
                *_divider(slab, pitch),
                *spacing,
                reuse,
                whole_plane,
                dst_step != 1,
                wide,
                slab,
                multibuffer=False,
            )
        return

    with torch_device_fn.device(input.device):
        _reflection_pad3d_flat[(min(grid_limit, triton.cdiv(elements, block)),)](
            source,
            destination,
            elements,
            channels,
            depth,
            height,
            width,
            out_depth,
            out_height,
            out_width,
            front,
            top,
            left,
            *_strides5(input),
            *_strides5(out),
            pack,
            dense,
            copy,
            wide,
            negate,
            conjugate,
            component_words,
            float_sign,
            block,
        )


def _storage_ranges_overlap(input, out):
    if not input.numel() or not out.numel():
        return False
    first, second = sorted((input, out), key=lambda tensor: tensor.storage_offset())
    upper = first.storage_offset() + sum(
        (size - 1) * stride for size, stride in zip(first.shape, first.stride())
    )
    return upper >= second.storage_offset()


def _pad_volume(input, padding, out):
    if input.ndim not in (4, 5) or any(size == 0 for size in input.shape[-4:]):
        raise RuntimeError(
            "reflection_pad3d expects a 4D or 5D input with nonempty channel "
            "and spatial dimensions"
        )
    if len(padding) != 6:
        raise ValueError("reflection_pad3d expects six padding values")
    left, right, top, bottom, front, back = map(operator.index, padding)
    depth, height, width = input.shape[-3:]
    if (
        max(left, right) >= width
        or max(top, bottom) >= height
        or max(front, back) >= depth
    ):
        raise RuntimeError(
            "Padding size must be less than the corresponding input dimension"
        )
    spatial = (depth + front + back, height + top + bottom, width + left + right)
    if min(spatial) < 0 or not any(spatial):
        raise RuntimeError(f"Invalid reflection_pad3d output spatial shape: {spatial}")

    shape = (*input.shape[:-3], *spatial)
    if out is None:
        if (
            input.ndim == 5
            and not input.is_contiguous()
            and input.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            n, c, od, oh, ow = shape
            strides = (od * oh * ow * c, 1, oh * ow * c, ow * c, c)
            out = torch.empty_strided(
                shape, strides, dtype=input.dtype, device=input.device
            )
        else:
            out = torch.empty(shape, dtype=input.dtype, device=input.device)
    else:
        if out.device != input.device or out.dtype != input.dtype:
            raise RuntimeError("out must have the same device and dtype as input")
        needs_resize = tuple(out.shape) != shape
        if torch._C._overlaps(input, out):
            if needs_resize:
                raise RuntimeError(
                    "Cannot resize out when it shares storage with input"
                )
            if _storage_ranges_overlap(input, out):
                if (
                    not any(padding)
                    and input.data_ptr() == out.data_ptr()
                    and input.stride() == out.stride()
                    and input.is_neg() == out.is_neg()
                    and input.is_conj() == out.is_conj()
                ):
                    return out
                raise RuntimeError("Input and output memory ranges must not overlap")
        if needs_resize:
            out.resize_(shape)
        if any(size > 1 and stride == 0 for size, stride in zip(shape, out.stride())):
            raise RuntimeError(
                "Multiple elements of out refer to the same memory location"
            )

    if out.numel():
        _launch(input, out, front, top, left)
    return out


def reflection_pad3d(input, padding, *, out=None):
    logger.debug("GEMS_ASCEND REFLECTION_PAD3D")
    return _pad_volume(input, padding, out)


def reflection_pad3d_out(input, padding, out):
    logger.debug("GEMS_ASCEND REFLECTION_PAD3D_OUT")
    return _pad_volume(input, padding, out)
