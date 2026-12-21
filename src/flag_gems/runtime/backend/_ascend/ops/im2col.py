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
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.ops.im2col import _compute_output_dims, _parse_2tuple
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(
    do_not_specialize=["numel", "channels", "height", "width", "sn", "sc", "sh", "sw"]
)
def _im2col_copy(
    x,
    out,
    numel,
    channels,
    height,
    width,
    sn,
    sc,
    sh,
    sw,
    NEGATIVE: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    for tile in range(
        tl.program_id(0), tl.cdiv(numel.to(INDEX), BLOCK), tl.num_programs(0)
    ):
        offset = tile.to(INDEX) * BLOCK + lane
        valid = offset < numel
        if NEGATIVE:
            # Raw Triton loads see the storage, not the lazy negative bit.
            # Resolve it before inserting padding so out-of-image zeros stay +0.
            row = offset // width
            plane = row // height
            src = (
                (plane // channels) * sn
                + (plane % channels) * sc
                + (row % height) * sh
                + (offset % width) * sw
            )
            value = tl.load(x + src, valid, other=0)
            if x.dtype.element_ty == tl.float32:
                value = (value.to(tl.int32, bitcast=True) ^ -2147483648).to(
                    tl.float32, bitcast=True
                )
            elif x.dtype.element_ty == tl.float16 or x.dtype.element_ty == tl.bfloat16:
                word = value.to(tl.int16, bitcast=True)
                value = (
                    (word ^ -32768).to(tl.int16).to(x.dtype.element_ty, bitcast=True)
                )
            else:
                value = -value
        else:
            value = tl.load(x + offset, valid, other=0)
        tl.store(out + offset, value, valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "rows",
        "groups",
        "reciprocal",
        "inv_width",
        "inv_length",
        "inv_filter_row",
        "inv_plane",
        "tiles",
        "tiles_per_tap",
        "tiles_w",
        "channels",
        "height",
        "width",
        "out_height",
        "out_width",
        "batch_stride",
        "channel_stride",
        "row_stride",
        "col_stride",
        "kernel_width",
        "taps",
        "dilation_h",
        "dilation_w",
        "pad_h",
        "pad_w",
        "step_h",
        "step_w",
    ]
)
def _im2col_rows(
    x,
    out,
    tiles,
    tiles_per_tap,
    tiles_w,
    channels,
    height,
    width,
    out_height,
    out_width,
    batch_stride,
    channel_stride,
    row_stride,
    col_stride,
    kernel_width,
    taps,
    dilation_h,
    dilation_w,
    pad_h,
    pad_w,
    step_h,
    step_w,
    rows,
    groups,
    reciprocal,
    inv_width,
    inv_length,
    inv_filter_row,
    inv_plane,
    ONE_WAVE: tl.constexpr,
    PACK_PLANES: tl.constexpr,
    MERGE: tl.constexpr,
    STRIP: tl.constexpr,
    INTERIOR: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    INDEX: tl.constexpr,
    DENSE_COLUMNS: tl.constexpr,
    CONTIGUOUS_WIDTH: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    if SPAN:
        # Gather from a contiguous physical interval. A program owns a
        # tap and a row group, sharing its index map across input planes.
        pid = tl.program_id(0)
        programs = tl.num_programs(0)
        slots = taps * tiles_per_tap
        length = out_height * out_width
        end = (height - 1) * row_stride + (width - 1) * col_stride
        lane = tl.arange(0, BLOCK_W)
        raw = tl.arange(0, SPAN)
        if ONE_WAVE:
            # Start the input transfer before building the vector map.
            # For a small padded rectangle, rows counts input planes and
            # groups indicates whether its row pitch allows aligned DMA.
            # Each program owns a contiguous output interval. Taking the
            # quotient at the lane midpoint keeps the fp32 product away
            # from integer boundaries (positions below 2**19).
            if STRIP and groups == 1:
                owner = pid % rows
                offset = pid // rows * BLOCK_W
                target = owner * taps * length + offset
                size = taps * length - offset
            elif PACK_PLANES:
                offset = pid * BLOCK_W
                owner = offset // (taps * length)
                target = offset
                size = rows * taps * length - offset
                if not INTERIOR:
                    # Number filter rows from the first source plane of this
                    # tile. The two signed coordinates then fit even when a
                    # wave contains thousands of tiny planes.
                    offset -= owner * taps * length
            else:
                offset = (pid % tiles_per_tap) * BLOCK_W
                owner = pid // tiles_per_tap
                target = owner * taps * length + offset
                size = taps * length - offset
            pos = offset + lane
            if STRIP and groups == 1:
                plane_ptr = tl.make_block_ptr(
                    base=x + owner * height * width,
                    shape=(height, width),
                    strides=(width, 1),
                    offsets=(0, 0),
                    block_shape=(32, 32),
                    order=(1, 0),
                )
                plane_buffer = tl.reshape(
                    tl.load(plane_ptr, boundary_check=(0, 1), padding_option="zero"),
                    (1024,),
                )
            else:
                count_values = height * width
                if PACK_PLANES:
                    count_values = tl.minimum(
                        SPAN if INTERIOR else SPAN - 1, (rows - owner) * count_values
                    )
                plane_buffer = tl.load(
                    x + owner * height * width + raw, raw < count_values, other=0
                )
            midpoint = pos.to(tl.float32) + 0.5
            line = (midpoint * inv_width).to(tl.int32)
            window = (midpoint * inv_length).to(tl.int32)
            filter_row = (midpoint * inv_filter_row).to(tl.int32)
            if STRIP and groups == 1:
                # Negative columns wrap to the zero suffix of the
                # previous row. Negative rows wrap to zero rows.
                padded = (
                    pos * step_w
                    + line * (step_h * 32 - out_width * step_w)
                    + window * (dilation_w - out_height * step_h * 32)
                    + filter_row * (dilation_h * 32 - kernel_width * dilation_w)
                    - pad_h * 32
                    - pad_w
                )
                addr_map = padded & 1023
            elif INTERIOR:
                # Expand both coordinates into one linear address. Wrap
                # inactive lanes inside UB before the unmasked gather.
                addr_map = (
                    pos * step_w
                    + line * (step_h * width - out_width * step_w)
                    + window * (dilation_w - out_height * step_h * width)
                    + filter_row * (dilation_h * width - kernel_width * dilation_w)
                )
                if PACK_PLANES:
                    # The linear window number also includes all preceding
                    # planes. Cancel their filter rows and add their strides.
                    plane_idx = (midpoint * inv_plane).to(tl.int32)
                    addr_map += (plane_idx - owner) * height * width - plane_idx * (
                        (taps // kernel_width) * dilation_h * width
                    )
                addr_map = addr_map & (SPAN - 1)
            else:
                # Pack row and column into signed halfwords. A negative
                # coordinate or distance to the opposite edge sets a sign
                # bit. A borrow from a negative column is already invalid.
                if PACK_PLANES:
                    plane_idx = (midpoint * inv_plane).to(tl.int32)
                xy = (
                    pos * step_w
                    + line * ((step_h << 16) - out_width * step_w)
                    + window * (dilation_w - ((out_height * step_h) << 16))
                    + filter_row * ((dilation_h << 16) - kernel_width * dilation_w)
                    - ((pad_h << 16) + pad_w)
                )
                if PACK_PLANES:
                    # Packed windows have unit dilation. Only the vertical
                    # position needs a correction.
                    # The column already wraps at the end of a filter row.
                    xy -= plane_idx * ((taps // kernel_width) << 16)
                edge = ((height - 1) << 16) + width - 1
                inside = ((xy | (edge - xy)) & (-(1 << 31) | (1 << 15))) == 0
                local_idx = (xy >> 16) * width + (xy & 65535)
                if PACK_PLANES:
                    local_idx += plane_idx * height * width
                addr_map = tl.where(inside, local_idx, SPAN - 1)
            result = tl.gather(plane_buffer, addr_map, axis=0)
            tl.store(out + target + lane, result, lane < size)
            return
        if MERGE:
            if SPAN >= 16 and rows > 0:
                # Each core starts within a plane. A vector crosses at most two
                # image boundaries, so all waves can reuse the same local map.
                spatial = height * width
                extent = taps * length
                planes = tiles // tiles_per_tap
                start = pid * BLOCK_W
                base_plane = ((start.to(tl.float32) + 0.5) * inv_plane).to(tl.int32)
                offsets = start - base_plane * extent + lane
                f = offsets.to(tl.float32) + 0.5
                lines = (f * inv_width).to(tl.int32)
                windows = (f * inv_length).to(tl.int32)
                filter_rows = (f * inv_filter_row).to(tl.int32)
                owners = (f * inv_plane).to(tl.int32)
                if INTERIOR:
                    # All output positions use valid pixels. Fold both axes into
                    # one linear transformation, wrapping only inactive tail lanes.
                    idx = (
                        offsets * step_w
                        + lines * (step_h * width - out_width * step_w)
                        + windows * (dilation_w - out_height * step_h * width)
                        + filter_rows * (dilation_h * width - kernel_width * dilation_w)
                        + owners
                        * (spatial - (taps // kernel_width) * dilation_h * width)
                    ) & (SPAN - 1)
                else:
                    # Compute both coordinates at once. Subtract whole filter
                    # heights when the vector crosses a plane boundary.
                    encoded = (
                        offsets * step_w
                        + lines * ((step_h << 16) - out_width * step_w)
                        + windows * (dilation_w - ((out_height * step_h) << 16))
                        + filter_rows * ((dilation_h << 16) - kernel_width * dilation_w)
                        - owners * (((taps // kernel_width) * dilation_h) << 16)
                        - ((pad_h << 16) + pad_w)
                    )
                    bound = ((height - 1) << 16) + width - 1
                    okay = (
                        (encoded | (bound - encoded)) & (-(1 << 31) | (1 << 15))
                    ) == 0
                    idx = tl.where(
                        okay,
                        owners * spatial + (encoded >> 16) * width + (encoded & 65535),
                        SPAN - 1,
                    )
                for first_plane in range(0, planes - base_plane, rows):
                    src_plane = first_plane + base_plane
                    available = (planes - src_plane) * spatial
                    # A full read can cross plane boundaries but must stay
                    # inside the input allocation. The last 16 elements
                    # are never used for a valid pixel.
                    if available >= SPAN:
                        vals = tl.load(x + src_plane * spatial + raw)
                        values = tle.dsa.insert_slice(
                            vals,
                            tl.full((16,), 0.0, vals.dtype),
                            [SPAN - 16],
                            [16],
                            [1],
                        )
                    else:
                        values = tl.load(
                            x + src_plane * spatial + raw, raw < available, other=0
                        )
                    data = tl.gather(values, idx, axis=0)
                    limit = tl.minimum(rows, planes - first_plane) * extent
                    tl.store(
                        out + first_plane * extent + start + lane,
                        data,
                        lane < limit - start,
                    )
            else:
                # Build a multi-window map once, then reuse it across planes.
                slots = tiles_per_tap
                for part in range(pid % slots, slots, programs):
                    offsets = part * BLOCK_W + lane
                    tap = offsets // length
                    within = offsets - tap * length
                    dy = within // out_width
                    ky = tap // kernel_width
                    y = dy * step_h + ky * dilation_h - pad_h
                    z = (
                        (within - dy * out_width) * step_w
                        + (tap - ky * kernel_width) * dilation_w
                        - pad_w
                    )
                    valid = (y >= 0) & (y < height) & (z >= 0) & (z < width)
                    idx = tl.where(valid, y * row_stride + z * col_stride, SPAN - 1).to(
                        tl.int32
                    )
                    workers = (programs - 1 - pid % slots) // slots + 1
                    planes = tiles // slots
                    spatial = height * width
                    extent = taps * length
                    for plane in range((pid // slots) * MERGE, planes, workers * MERGE):
                        count_in = tl.minimum(MERGE, planes - plane) * spatial
                        values = tl.load(
                            x + plane.to(INDEX) * spatial + raw, raw < count_in, other=0
                        )
                        for extra in tl.static_range(MERGE):
                            loc = tl.minimum(idx + extra * spatial, SPAN - 1)
                            data = tl.gather(values, loc, axis=0)
                            dst = (plane.to(INDEX) + extra) * extent
                            tl.store(
                                out + dst + offsets,
                                data,
                                (offsets < extent) & (plane + extra < planes),
                            )
            return
        if DENSE_COLUMNS and not STRIP:
            # Contiguous padded rows are short enough to divide at the lane midpoint.
            dy = ((lane.to(tl.float32) + 0.5) * inv_width).to(tl.int32)
        else:
            # The integer reciprocal can overestimate by at most one.
            dy = (lane * reciprocal) >> 17
            dy = tl.where(dy * out_width > lane, dy - 1, dy)
        dx = lane - dy * out_width
        if STRIP and INTERIOR and DENSE_COLUMNS:
            # A vector spans at most two output rows. Adjust the input
            # offset once at the row boundary and reuse the map across
            # planes instead of assigning a full vector to each row tail.
            workers = (programs - 1 - pid % slots) // slots + 1
            for part in range(pid % slots, slots, programs):
                tap = part // tiles_per_tap
                start = part % tiles_per_tap * BLOCK_W
                row = start // out_width
                column = start % out_width
                sy = row * step_h + tap // kernel_width * dilation_h
                sx = column * step_w + tap % kernel_width * dilation_w
                gap = step_h * width - out_width * step_w
                offsets = lane * step_w + tl.where(lane < out_width - column, 0, gap)
                mapped = tl.minimum(offsets, SPAN - 1)
                count = tl.minimum((height - sy) * width - sx, SPAN)
                for plane in range(pid // slots, tiles // slots, workers):
                    addr = (plane * height + sy) * width + sx
                    packed = tl.load(x + addr + raw, raw < count, other=0)
                    if x.dtype.element_ty == tl.bfloat16:
                        packed = packed.to(tl.float16, bitcast=True)
                    sampled = tl.gather(packed, mapped.to(tl.int32), axis=0)
                    if x.dtype.element_ty == tl.bfloat16:
                        sampled = sampled.to(tl.bfloat16, bitcast=True)
                    dest = (plane * taps + tap) * length + start
                    tl.store(out + dest + lane, sampled, lane < length - start)
            return
        if STRIP and INTERIOR:
            # Dense source rows without padding have the same gather map
            # across all windows, including the last partial strip.
            gather_idx = lane * step_w
            for job in range(pid, tiles, programs):
                filt_row = job // tiles_per_tap
                kernel = filt_row % taps
                row_part = job % tiles_per_tap
                col_start = (row_part % tiles_w) * BLOCK_W
                start_row = (
                    row_part // tiles_w * step_h + kernel // kernel_width * dilation_h
                )
                start_col = col_start * step_w + kernel % kernel_width * dilation_w
                addr = ((filt_row // taps) * height + start_row) * width + start_col
                packed = tl.load(
                    x + addr + raw, raw < tl.minimum(width - start_col, SPAN), other=0
                )
                if x.dtype.element_ty == tl.bfloat16:
                    packed = packed.to(tl.float16, bitcast=True)
                sampled = tl.gather(packed, gather_idx.to(tl.int32), axis=0)
                if x.dtype.element_ty == tl.bfloat16:
                    sampled = sampled.to(tl.bfloat16, bitcast=True)
                dest = (
                    filt_row * out_height + row_part // tiles_w
                ) * out_width + col_start
                tl.store(out + dest + lane, sampled, lane < out_width - col_start)
            return
        if INTERIOR:
            fixed = tl.minimum(dy * step_h * width + dx * step_w, SPAN - 1)
            for work in range(pid, tiles, programs):
                group = work // tiles_per_tap
                filt = group % taps
                start = work % tiles_per_tap * rows
                source = (
                    group // taps * height
                    + start * step_h
                    + filt // kernel_width * dilation_h
                ) * width + filt % kernel_width * dilation_w
                actual = tl.minimum(rows, out_height - start)
                count_in = (actual - 1) * step_h * width + (out_width - 1) * step_w + 1
                buf = tl.load(x + source + raw, raw < count_in, other=0)
                if x.dtype.element_ty == tl.bfloat16:
                    buf = buf.to(tl.float16, bitcast=True)
                gathered = tl.gather(buf, fixed, axis=0)
                if x.dtype.element_ty == tl.bfloat16:
                    gathered = gathered.to(tl.bfloat16, bitcast=True)
                tl.store(
                    out + group * length + start * out_width + lane,
                    gathered,
                    lane < actual * out_width,
                )
            return
        # When a row group is shared by many compact planes, give each
        # worker consecutive plane jobs. No slot waits for a full extra
        # wave just because the slot count does not divide the grid.
        planes = tiles // slots
        if CONTIGUOUS_WIDTH:
            quota = tiles // programs
            tail = tiles % programs
            first_job = pid * quota + tl.minimum(pid, tail)
            last_job = first_job + quota + (pid < tail).to(tl.int32)
            first_part = first_job // planes
            end_part = tl.cdiv(last_job, planes)
            part_step = 1
            workers = 1
        else:
            first_part = pid % slots
            end_part = slots
            part_step = programs
            workers = (programs - 1 - first_part) // slots + 1
        for part in range(first_part, end_part, part_step):
            tap = part // tiles_per_tap
            if STRIP:
                first = (part % tiles_per_tap) // tiles_w
                col = (part % tiles_w) * BLOCK_W
            else:
                first = part % tiles_per_tap * rows
                col = 0
            top = first * step_h + tap // kernel_width * dilation_h - pad_h
            clipped = tl.minimum(tl.maximum(top, 0), height - 1)
            if DENSE_COLUMNS and not STRIP:
                origin = clipped * width
            else:
                origin = clipped * row_stride
            y = top + dy * step_h
            left = col * step_w + tap % kernel_width * dilation_w - pad_w
            z = dx * step_w + left
            if STRIP:
                origin = (
                    origin + tl.minimum(tl.maximum(left, 0), width - 1) * col_stride
                )
            if DENSE_COLUMNS and not STRIP:
                # Check both image edges and the final row in one sign test.
                last_y = tl.minimum(height - top, rows) - 1
                valid = (y | (last_y - dy) | z | (width - 1 - z)) >= 0
                delta = lane + dy * (width - out_width) + (top - clipped) * width + left
                idx = tl.where(valid, delta, SPAN - 1)
                count = tl.minimum(rows * width, height * width - origin)
            else:
                valid = (y >= 0) & (y < height) & (z >= 0) & (z < width) & (dy < rows)
                count = tl.minimum(end - origin + 1, SPAN - 1)
                idx = tl.where(
                    valid, y * row_stride + z * col_stride - origin, SPAN - 1
                )
            if CONTIGUOUS_WIDTH:
                begin = tl.maximum(0, first_job - part * planes)
                stop = tl.minimum(planes, last_job - part * planes)
            else:
                begin = pid // slots
                stop = planes
            for plane in range(begin, stop, workers):
                if DENSE_COLUMNS and not STRIP:
                    base = plane.to(INDEX) * height * width
                    # Avoid a masked input transfer on complete row groups.
                    if height * width - origin >= SPAN and rows * width <= SPAN - 16:
                        field = tl.load(x + base + origin + raw)
                        values = tle.dsa.insert_slice(
                            field,
                            tl.full((16,), 0.0, field.dtype),
                            [SPAN - 16],
                            [16],
                            [1],
                        )
                    else:
                        values = tl.load(x + base + origin + raw, raw < count, other=0)
                else:
                    base = (plane // channels).to(INDEX) * batch_stride + (
                        plane % channels
                    ).to(INDEX) * channel_stride
                    values = tl.load(x + base + origin + raw, raw < count, other=0)
                if x.dtype.element_ty == tl.bfloat16:
                    values = values.to(tl.float16, bitcast=True)
                data = tl.gather(values, idx.to(tl.int32), axis=0)
                if x.dtype.element_ty == tl.bfloat16:
                    data = data.to(tl.bfloat16, bitcast=True)
                dst = (plane.to(INDEX) * taps + tap) * length + first * out_width
                tl.store(
                    out + dst + col + lane,
                    data,
                    lane < tl.minimum(rows, out_height - first) * out_width - col,
                )
        return

    lane_h = tl.arange(0, BLOCK_H)
    lane_w = tl.arange(0, BLOCK_W)
    # Reuse an input tile across taps. Split the taps only when there
    # are too few independent plane tiles to populate the device.
    for job in range(tl.program_id(0), tiles, tl.num_programs(0)):
        # Neighboring workers stream consecutive plane tiles for each
        # tap group. Within a group, step down the filter column.
        target = job % (tiles // groups)
        plane = (target // tiles_per_tap).to(INDEX)
        within = target % tiles_per_tap
        for tap in range(job // (tiles // groups), taps, groups):
            row = plane * taps + tap
            oh_start = (within // tiles_w) * BLOCK_H
            oh = oh_start + lane_h
            ow_start = (within % tiles_w).to(INDEX) * BLOCK_W
            ow = ow_start + lane_w
            first_h = oh_start * step_h + tap // kernel_width * dilation_h - pad_h
            ih = first_h + lane_h.to(INDEX) * step_h
            first_w = ow_start * step_w + tap % kernel_width * dilation_w - pad_w
            h_mask = (oh < out_height) & (ih >= 0) & (ih < height)
            if CONTIGUOUS_WIDTH:
                iw = first_w + lane_w
            else:
                iw = first_w + lane_w.to(INDEX) * step_w
            w_mask = (iw >= 0) & (iw < width)
            xbase = (plane // channels).to(INDEX) * batch_stride + (
                plane % channels
            ).to(INDEX) * channel_stride
            dst = row * out_height * out_width + oh[:, None] * out_width + ow[None, :]
            if CONTIGUOUS_WIDTH:
                src_block = tl.make_block_ptr(
                    base=x + xbase,
                    shape=(height, width),
                    strides=(row_stride, 1),
                    offsets=(first_h, first_w),
                    block_shape=(BLOCK_H, BLOCK_W),
                    order=(1, 0),
                )
                dst_block = tl.make_block_ptr(
                    base=out + row * out_height * out_width,
                    shape=(out_height, out_width),
                    strides=(out_width, 1),
                    offsets=(oh_start, ow_start),
                    block_shape=(BLOCK_H, BLOCK_W),
                    order=(1, 0),
                )
                patch = tl.load(src_block, boundary_check=(0, 1), padding_option="zero")
                tl.store(dst_block, patch, boundary_check=(0, 1))
            else:
                if TRANSPOSE:
                    sy = first_h + lane_h
                    src = x + xbase + iw[:, None] * col_stride + sy[None, :]
                    raw = tl.load(
                        src,
                        w_mask[:, None] & ((sy >= 0) & (sy < height))[None, :],
                        other=0,
                    )
                    data = tl.trans(raw)
                else:
                    if DENSE_COLUMNS:
                        ptr = x + xbase + ih[:, None] * row_stride + iw[None, :]
                    else:
                        valid_h = tl.maximum(0, tl.minimum(ih, height - 1))
                        valid_w = tl.maximum(0, tl.minimum(iw, width - 1))
                        ptr = (
                            x
                            + xbase
                            + valid_h[:, None] * row_stride
                            + valid_w[None, :] * col_stride
                        )
                    data = tl.load(ptr, h_mask[:, None] & w_mask[None, :], other=0)
                tl.store(
                    out + dst,
                    data,
                    (oh < out_height)[:, None] & (ow < out_width)[None, :],
                )


def _geometry(height, width, kernel_size, dilation, padding, stride):
    kh, kw = _parse_2tuple(kernel_size, "kernel_size")
    dh, dw = _parse_2tuple(dilation, "dilation")
    ph, pw = _parse_2tuple(padding, "padding")
    sh, sw = _parse_2tuple(stride, "stride")
    if min(kh, kw, dh, dw, sh, sw) <= 0 or min(ph, pw) < 0:
        raise ValueError(
            "im2col requires positive kernel size, dilation and stride, and nonnegative padding"
        )

    if min(height, width) <= 0:
        raise ValueError("im2col requires nonzero spatial dimensions")
    oh, ow = _compute_output_dims(height, width, kh, kw, dh, dw, ph, pw, sh, sw)
    if min(oh, ow) <= 0:
        raise ValueError("im2col requires positive output spatial dimensions")

    return kh, kw, dh, dw, ph, pw, sh, sw, oh, ow


def _copy_negative(x, out=None):
    # Left-pad rank 2 or 3 views to use the same strided copy for VJPs and inputs.
    if out is None:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel():
        shape = (1,) * (4 - x.ndim) + tuple(x.shape)
        strides = (0,) * (4 - x.ndim) + x.stride()
        span = sum((n - 1) * step for n, step in zip(shape, strides))
        index = tl.int64 if max(x.numel(), span) + 1024 >= 2**31 else tl.int32
        with torch_device_fn.device(x.device):
            grid = (
                min(
                    get_codegen_config().max_grid_size[0], triton.cdiv(x.numel(), 1024)
                ),
            )
            _im2col_copy[grid](
                x, out, x.numel(), *shape[1:], *strides, True, 1024, index
            )
    return out


def _im2col_impl(input, kernel_size, dilation=1, padding=0, stride=1):
    channels, height, width = input.shape[-3:]
    if not channels:
        raise ValueError("im2col requires nonzero channels")
    kh, kw, dh, dw, ph, pw, sh, sw, oh, ow = _geometry(
        height, width, kernel_size, dilation, padding, stride
    )
    taps = kh * kw
    length = oh * ow
    out = torch.empty(
        (*input.shape[:-3], channels * taps, length),
        dtype=input.dtype,
        device=input.device,
    )
    numel = out.numel()
    if not numel:
        return out

    if input.is_neg():
        if kh == kw == sh == sw == 1 and ph == pw == 0:
            return _copy_negative(input, out)
        input = _copy_negative(input)

    if (
        input.stride(-1) != 1
        and input.stride(-2) == 1
        and length > 2048
        and taps > 1
        and length * taps > 2 * height * width
    ):
        # Reuse one physical transpose when multiple windows amortize
        # both transfers. The inner single-tap call cannot recurse.
        input = _im2col_impl(input, 1, 1, 0, 1).view(input.shape)
    input_span = sum(
        (size - 1) * step for size, step in zip(input.shape, input.stride())
    )
    coordinate_span = max(
        (oh + 127) * sh + (kh - 1) * dh, (ow + 255) * sw + (kw - 1) * dw
    )
    # Bound pointer arithmetic for a full tail tile, including its masked lanes.
    output_span = numel + max(8192, 128 * ow + 256)
    index = (
        tl.int32 if max(output_span, input_span, coordinate_span) < 2**31 else tl.int64
    )
    with torch_device_fn.device(input.device):
        cores = get_codegen_config().max_grid_size[0]
        if kh == kw == sh == sw == 1 and ph == pw == 0 and input.is_contiguous():
            block = min(8192, triton.next_power_of_2(triton.cdiv(numel, cores)))
            block = max(2048, block)
            grid = (min(cores, triton.cdiv(numel, block)),)
            _im2col_copy[grid](
                input,
                out,
                numel,
                channels,
                height,
                width,
                0,
                0,
                0,
                0,
                False,
                block,
                index,
            )
        else:
            n_stride = input.stride(0) if input.ndim == 4 else 0
            c_stride, h_stride, w_stride = input.stride()[-3:]
            # A single block pointer crossing both edges can drop valid
            # elements on Ascend. Use a bounded interval or clamped indices
            # whenever the output extends beyond an input dimension.
            expanded = oh > height or ow > width
            contiguous_width = (
                not expanded and w_stride == sw == sh == 1 and index == tl.int32
            )
            transpose = not expanded and w_stride != 1 and h_stride == sh == 1
            strip = flat_strip = False
            span = rows = 0
            compact = input.is_contiguous()
            interior = compact and ph == pw == 0
            # For full 32-byte output rows, block pointers can do direct
            # transfers. Otherwise use flat tiles to coalesce short tails.
            dma_width = min(256, triton.next_power_of_2(ow))
            aligned_dma = (
                contiguous_width
                and (not compact or ow % dma_width == 0)
                and (
                    not interior
                    or (
                        ow * input.element_size() >= 256
                        and (ow * input.element_size()) % 32 == 0
                    )
                )
            )
            # Multiple taps per tile avoid repeating short reads and stores.
            # The map is shared when the source plane fits in a single tile.
            extent = taps * length
            planes = numel // extent
            # For long planes each vector intersects at most two inputs.
            # Bound the coordinate pack and all midpoint quotients, including
            # the unused lanes of the last worker.
            long_plane = (
                4096 < extent <= cores * 4096 < 2**19
                and (interior or planes >= 2 * cores)
                and 2 * height * width + 16 <= 8192
                and (extent + 4096) * max(sh, sw, dh, dw) + max(ph, pw) < 2**15
            )
            merge = int(
                compact
                and height * width < 8192
                and (length <= 512 or long_plane)
                and taps > 1
                and extent < 2**24
                and index == tl.int32
                and input.dtype in (torch.float16, torch.float32, torch.bfloat16)
            )

            # One row group and its source interval must both fit in UB.
            # Reserve a zero lane whenever the gather needs padding.
            line = (width - 1) * w_stride + 1
            pack_planes = False
            interval = 0
            plane_tiles_fit = planes * triton.cdiv(extent, 1024) <= cores
            one_wave = bool(merge and extent < 2**18 and plane_tiles_fit)
            if merge and not interior:
                # Use a plane-relative coordinate even for packed windows.
                if (extent + 1024) * max(sh, sw, dh, dw) + max(ph, pw) < 2**13:
                    if (
                        planes > 1
                        and sh == sw == dh == dw == 1
                        and triton.cdiv(numel, 1024) <= cores
                    ):
                        interval = (1 + triton.cdiv(1023, extent)) * height * width + 1
                        pack_planes = interval <= 8192
                    one_wave = plane_tiles_fit or pack_planes
                else:
                    one_wave = False
            if one_wave:
                span = triton.next_power_of_2(height * width + int(not interior))
                block_h = tiles_w = 1
                block_w = max(64, min(1024, triton.next_power_of_2(extent)))
                tiles_per_tap = triton.cdiv(extent, block_w)
                if pack_planes:
                    span = triton.next_power_of_2(interval)
                    block_w = 1024
                    rows = planes
                # Combine pairs of short unpadded planes in a vector.
                if interior and extent <= 512 and planes >= 4:
                    interval = (1 + triton.cdiv(1023, extent)) * height * width
                    if interval <= 8192 and numel < 2**19:
                        span = triton.next_power_of_2(interval)
                        block_w = 1024
                        pack_planes = True
                        rows = planes
                # A square buffer can hold every pixel plus both halos.
                # Row alignment is handled at run time within this capacity.
                if (
                    not interior
                    and plane_tiles_fit
                    and span <= 1024
                    and height + 2 * ph <= 32
                    and width + 2 * pw <= 32
                ):
                    span = 1024
                    rows = planes
                    strip = True
                transpose = contiguous_width = False
            elif merge:
                # For short streams, reuse each vector map across two
                # three-plane source intervals before adding more workers.
                # This amortizes map setup without growing the gather tile.
                if (
                    2048 < extent <= 4096
                    and planes >= 4
                    and 3 * height * width + 16 <= 2048
                    and 8192 * max(sh, sw, dh, dw) + max(ph, pw) < 2**15
                ):
                    cores = min(cores, triton.cdiv(planes, 6))
                    merge = 4
                elif (
                    planes >= 2 * cores
                    and length * taps <= 4096
                    and height * width < 4096
                ):
                    merge = 4 if planes >= 4 * cores and height * width < 2048 else 2
                span = triton.next_power_of_2(merge * height * width + 1)
                block_h = tiles_w = 1
                work = min(taps * length, triton.cdiv(numel, cores))
                block_w = min(4096, max(128, triton.next_power_of_2(work)))
                tiles_per_tap = triton.cdiv(extent, block_w)
                # When a vector spans less than two planes, reserve a zero
                # suffix beyond all three possible source planes.
                # Rounding down by less than one plane still uses every core.
                if (
                    merge > 1
                    and extent <= block_w < 2 * extent
                    and 3 * height * width + 16 <= span
                    and cores * block_w < 2**19
                    and 2 * block_w * max(sh, sw, dh, dw) + max(ph, pw) < 2**15
                ):
                    rows = cores * block_w // extent
                    tiles_per_tap = cores
                elif long_plane:
                    block_w = 4096
                    # End on a whole plane. Omit idle workers so each
                    # program starts strictly inside the current wave.
                    merge = 2
                    rows = min(planes, cores * block_w // extent)
                    span = triton.next_power_of_2(2 * height * width + 16)
                    tiles_per_tap = triton.cdiv(rows * extent, block_w)
                transpose = contiguous_width = False
            elif (
                index == tl.int32
                and max(sh * width, sw) * 4096 < 2**31
                and ow <= 4096
                and line < 8192
                and input.dtype in (torch.float16, torch.float32, torch.bfloat16)
                and (length <= 2048 or (not transpose and not aligned_dma))
            ):
                capacity = 2048 if expanded else 4096
                rows = min(oh, max(1, capacity // ow))
                if h_stride:
                    rows = min(rows, 1 + (8191 - line) // (h_stride * sh))
                span = triton.next_power_of_2(line + (rows - 1) * sh * h_stride + 1)
                block_h = tiles_w = 1
                block_w = max(128, triton.next_power_of_2(rows * ow))
                tiles_per_tap = triton.cdiv(oh, rows)
                contiguous_width = (
                    compact
                    and contiguous_width
                    and not aligned_dma
                    and not interior
                    and tiles_per_tap * taps < cores < planes * tiles_per_tap * taps
                )
                transpose = False
            elif (
                not transpose
                and not contiguous_width
                and index == tl.int32
                and sw * w_stride < 128
                and max(sh * width, sw) * 4096 < 2**31
                and input.dtype in (torch.float16, torch.float32, torch.bfloat16)
            ):
                # Split very wide rows into contiguous source intervals.
                strip = True
                rows = block_h = 1
                step = max(1, sw * w_stride)
                block_w = min(4096, 1 << ((8191 // step).bit_length() - 1))
                span = triton.next_power_of_2(2 + (block_w - 1) * step)
                tiles_w = triton.cdiv(ow, block_w)
                tiles_per_tap = oh * tiles_w
                # The row gap accounts for both the input row pitch
                # and the part skipped by the horizontal window stride.
                gap = sh * width - ow * sw
                interval = (block_w - 1) * sw + max(0, gap) + 1
                flat_strip = (
                    interior
                    and ow >= block_w
                    and ow % block_w != 0
                    and interval <= 8192
                )
                if flat_strip:
                    span = triton.next_power_of_2(interval)
                    tiles_per_tap = triton.cdiv(length, block_w)
            else:
                block_w = dma_width
                tile_capacity = 1024
                if contiguous_width:
                    tile_capacity = max(
                        4096, min(16384, 1 << (length.bit_length() - 1))
                    )
                block_h = min(
                    128 if contiguous_width else 32,
                    triton.next_power_of_2(oh),
                    tile_capacity // block_w,
                )
                if transpose:
                    block_w = block_h = 64
                tiles_w = triton.cdiv(ow, block_w)
                tiles_per_tap = triton.cdiv(oh, block_h) * tiles_w
            plane_tiles = planes * tiles_per_tap
            if span:
                groups = 1 if merge else taps
            else:
                waves = triton.cdiv(plane_tiles, cores)
                # Keep a full window together only if idle slots cost at
                # most one extra wave compared with assigning individual taps.
                balanced = triton.cdiv(plane_tiles * taps, cores)
                if plane_tiles >= cores and contiguous_width:
                    groups = kw
                else:
                    groups = 1 if waves * taps <= balanced + 1 else taps
            aligned_tile = one_wave and strip and width * input.element_size() % 32 == 0
            tiles = (
                triton.cdiv(numel, block_w)
                if one_wave and pack_planes and not aligned_tile
                else plane_tiles * groups
            )
            # The DMA flag only controls the local layout. It must not
            # change the number of programs for unaligned rows.
            if one_wave and strip:
                groups = int(aligned_tile)
            if tiles >= 2**24:
                index = tl.int64
            workers = (
                tiles_per_tap if merge and not one_wave and rows else min(cores, tiles)
            )
            # Compact gathers only move bits. Use same-size views so a BF16
            # vector does not need a conversion on every pass through UB.
            src, dst = input, out
            if merge and input.dtype == torch.bfloat16:
                src = input.view(torch.float16)
                dst = out.view(torch.float16)
            _im2col_rows[(workers,)](
                src,
                dst,
                tiles,
                tiles_per_tap,
                tiles_w,
                channels,
                height,
                width,
                oh,
                ow,
                n_stride,
                c_stride,
                h_stride,
                w_stride,
                kw,
                taps,
                dh,
                dw,
                ph,
                pw,
                sh,
                sw,
                rows,
                groups,
                triton.cdiv(1 << 17, ow),
                1.0 / ow,
                1.0 / length,
                1.0 / (length * kw),
                1.0 / extent,
                one_wave,
                pack_planes,
                merge,
                strip,
                bool(span) and (one_wave or not merge or long_plane) and interior,
                span,
                block_h,
                block_w,
                index,
                flat_strip
                or (not span and not expanded and w_stride == 1)
                or (
                    span >= 16
                    and not merge
                    and not strip
                    and compact
                    and not interior
                    and sh == sw == 1
                    and (height + ph) * width < 2**31
                ),
                contiguous_width,
                transpose,
            )
    return out


@libentry()
@triton.jit(
    do_not_specialize=[
        "tiles",
        "channels",
        "height",
        "width",
        "out_h",
        "out_w",
        "kh",
        "kw",
        "dh",
        "dw",
        "ph",
        "pw",
        "sh",
        "sw",
        "batch_stride",
        "tap_stride",
        "pos_stride",
        "shift_h",
        "shift_w",
    ]
)
def _im2col_grad(
    grad,
    dx,
    tiles,
    channels,
    height,
    width,
    out_h,
    out_w,
    kh,
    kw,
    dh,
    dw,
    ph,
    pw,
    sh,
    sw,
    batch_stride,
    tap_stride,
    pos_stride,
    shift_h,
    shift_w,
    BUFFER: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX: tl.constexpr,
):
    # One owner per input pixel. Sum contributing windows in tap order.
    lane = tl.arange(0, BLOCK)
    spatial = height * width
    per_plane = tl.cdiv(spatial, BLOCK)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        plane = tile // per_plane
        pos = (tile % per_plane) * BLOCK + lane
        y = pos // width + ph
        z = pos % width + pw
        base = (plane // channels).to(INDEX) * batch_stride + (plane % channels).to(
            INDEX
        ) * kh * kw * tap_stride
        acc = tl.zeros([BLOCK], tl.float32)
        for tap in range(kh * kw):
            h = y - tap // kw * dh
            w = z - tap % kw * dw
            source = grad + base + tap.to(INDEX) * tap_stride
            if BUFFER:
                # A consecutive block of pixels touches a bounded interval
                # of one tap. Read the interval once, with a final zero lane.
                oh, ow = h >> shift_h, w >> shift_w
                valid = (h >= 0) & (w >= 0) & (oh < out_h) & (ow < out_w)
                valid = valid & ((h & (sh - 1)) == 0) & ((w & (sw - 1)) == 0)
                top = (tile % per_plane) * BLOCK // width + ph - tap // kw * dh
                start = (tl.maximum(0, top) >> shift_h) * out_w
                raw = tl.arange(0, BUFFER)
                count = tl.minimum(BUFFER - 1, out_h * out_w - start)
                buf = tl.load(source + start + raw, raw < count, other=0)
                if grad.dtype.element_ty == tl.bfloat16:
                    buf = buf.to(tl.float16, bitcast=True)
                loc = tl.where(
                    valid & (pos < spatial), oh * out_w + ow - start, BUFFER - 1
                )
                g = tl.gather(buf, loc.to(tl.int32), axis=0)
                if grad.dtype.element_ty == tl.bfloat16:
                    g = g.to(tl.bfloat16, bitcast=True)
            else:
                valid = (h >= 0) & (w >= 0) & (h % sh == 0) & (w % sw == 0)
                oh, ow = h // sh, w // sw
                valid = valid & (oh < out_h) & (ow < out_w) & (pos < spatial)
                loc = tl.where(valid, oh.to(INDEX) * out_w + ow, 0)
                g = tl.load(source + loc * pos_stride, valid, other=0)
            acc += g.to(tl.float32)
        tl.store(dx + plane.to(INDEX) * spatial + pos, acc, pos < spatial)


def im2col_backward(
    grad_output, input_size, kernel_size, dilation=1, padding=0, stride=1
):
    """Sum patch gradients into the input image, including overlapping windows."""
    logger.debug("GEMS_ASCEND IM2COL_BACKWARD")
    if grad_output.ndim not in (2, 3):
        raise ValueError("im2col_backward expects a 2-D or 3-D grad_output")
    h, w = _parse_2tuple(input_size, "input_size")
    kh, kw, dh, dw, ph, pw, sh, sw, oh, ow = _geometry(
        h, w, kernel_size, dilation, padding, stride
    )
    channels, rem = divmod(grad_output.shape[-2], kh * kw)
    if not channels or rem or grad_output.shape[-1] != oh * ow:
        raise ValueError("grad_output shape does not match the sliding windows")
    dx = torch.empty(
        (*grad_output.shape[:-2], channels, h, w),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    if dx.numel():
        if grad_output.is_neg():
            grad_output = _copy_negative(grad_output)
        batch = grad_output.stride(0) if grad_output.ndim == 3 else 0
        span = sum((n - 1) * s for n, s in zip(grad_output.shape, grad_output.stride()))
        index = (
            tl.int64
            if max(span, dx.numel(), oh * ow, (h + ph) * ow, w + pw) + 8192 >= 2**31
            else tl.int32
        )
        block = 512
        buffer = 0
        if (
            grad_output.stride(-1) == 1
            and index == tl.int32
            and sh & (sh - 1) == 0
            and sw & (sw - 1) == 0
            and grad_output.dtype in (torch.float16, torch.float32, torch.bfloat16)
        ):
            capacity = min(2048, triton.next_power_of_2(h * w))
            # Bound the rows spanned by a block, including a partial first row.
            rows = min(oh, 1 + triton.cdiv(triton.cdiv(capacity - 1, w), sh))
            if rows * ow < 8192:
                block = capacity
                buffer = triton.next_power_of_2(rows * ow + 1)
        tiles = (dx.numel() // (h * w)) * triton.cdiv(h * w, block)
        with torch_device_fn.device(dx.device):
            cores = get_codegen_config().max_grid_size[0]
            _im2col_grad[(min(cores, tiles),)](
                grad_output,
                dx,
                tiles,
                channels,
                h,
                w,
                oh,
                ow,
                kh,
                kw,
                dh,
                dw,
                ph,
                pw,
                sh,
                sw,
                batch,
                *grad_output.stride()[-2:],
                sh.bit_length() - 1,
                sw.bit_length() - 1,
                buffer,
                block,
                index,
            )
    return dx


class Im2colFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, kernel_size, dilation, padding, stride):
        ctx.input_size = (input.shape[-2], input.shape[-1])
        ctx.kernel_size = _parse_2tuple(kernel_size, "kernel_size")
        ctx.dilation = _parse_2tuple(dilation, "dilation")
        ctx.padding = _parse_2tuple(padding, "padding")
        ctx.stride = _parse_2tuple(stride, "stride")
        return _im2col_impl(input, kernel_size, dilation, padding, stride)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            im2col_backward(
                grad_output,
                ctx.input_size,
                ctx.kernel_size,
                ctx.dilation,
                ctx.padding,
                ctx.stride,
            ),
            None,
            None,
            None,
            None,
        )


def im2col(input, kernel_size, dilation=1, padding=0, stride=1):
    """Extract sliding blocks from a 3-D or 4-D input into new storage."""
    logger.debug("GEMS_ASCEND IM2COL")
    if input.ndim not in (3, 4):
        raise ValueError("im2col expects input of shape (N, C, H, W) or (C, H, W)")
    if torch.is_grad_enabled() and input.requires_grad:
        return Im2colFunction.apply(input, kernel_size, dilation, padding, stride)
    return _im2col_impl(input, kernel_size, dilation, padding, stride)
