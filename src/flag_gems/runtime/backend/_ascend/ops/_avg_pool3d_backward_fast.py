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

import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

try:
    from triton.experimental.tle.language import dsa
except (ImportError, RuntimeError):
    dsa = None


@triton.jit
def window_length(
    output,
    size,
    kernel: tl.constexpr,
    stride,
    pad,
    include_pad: tl.constexpr,
):
    start = output * stride - pad
    if include_pad:
        return tl.minimum(start + kernel, size + pad) - start
    return tl.minimum(start + kernel, size) - tl.maximum(start, 0)


@triton.jit
def _stride_two_divisor(
    d,
    h,
    w,
    ID,
    IH,
    IW,
    INCLUDE_PAD: tl.constexpr,
):
    return (
        window_length(d, ID, 3, 2, 1, INCLUDE_PAD)
        * window_length(h, IH, 3, 2, 1, INCLUDE_PAD)
        * window_length(w, IW, 3, 2, 1, INCLUDE_PAD)
    )


@triton.jit
def _iterations(tiles, axis: tl.constexpr, MULTI: tl.constexpr):
    if MULTI:
        return tl.cdiv(tiles - tl.program_id(axis), tl.num_programs(axis))
    return 1


@libentry()
@triton.jit(do_not_specialize=["NC", "ID", "IH", "IW", "volume", "H", "W", "PITCH"])
def _transpose_grad(
    source,
    target,
    NC,
    ID,
    IH,
    IW,
    volume,
    H,
    W,
    PITCH,
    PACK: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    INDEX64: tl.constexpr,
    BC: tl.constexpr,
    BP: tl.constexpr,
    MULTI: tl.constexpr,
):
    nx = tl.num_programs(0)
    ny = tl.num_programs(1)
    for i in range(_iterations(PITCH // BC, 0, MULTI)):
        channel_tile = i * nx + tl.program_id(0)
        c = channel_tile * BC + tl.arange(0, BC)
        for j in range(_iterations(tl.cdiv(volume, BP), 1, MULTI)):
            spatial_tile = j * ny + tl.program_id(1)
            p = spatial_tile * BP + tl.arange(0, BP)
            cb = c.to(tl.int64) if INDEX64 else c
            pb = p.to(tl.int64) if INDEX64 else p
            dense = cb[:, None] * volume + p[None, :]
            packed = pb[:, None] * PITCH + c[None, :]
            dense_mask = (c[:, None] < NC) & (p[None, :] < volume)
            if PACK:
                values = tl.load(source + dense, dense_mask, other=0)
                if NORMALIZE:
                    # Recover both remainders from the two quotients.
                    q = p // W
                    z = q // H
                    divisor = _stride_two_divisor(
                        z, q - z * H, p - q * W, ID, IH, IW, INCLUDE_PAD
                    )
                    values = values.to(tl.float32) / tl.maximum(divisor[None, :], 1)
                tl.store(target + packed, tl.trans(values), p[:, None] < volume)
            else:
                values = tl.load(source + packed, p[:, None] < volume, other=0)
                tl.store(target + dense, tl.trans(values), dense_mask)


@triton.jit
def _load_stride_two_row(
    grad,
    c,
    d,
    h,
    live,
    w_start,
    NC,
    OD,
    OH,
    OW,
    ID,
    IH,
    IW,
    PITCH,
    INCLUDE_PAD: tl.constexpr,
    SCALE,
    PACKED: tl.constexpr,
    BW: tl.constexpr,
    INDEX64: tl.constexpr,
    VARIABLE_DIVISOR: tl.constexpr,
):
    w = w_start + tl.arange(0, BW)
    if INDEX64:
        d, c = d.to(tl.int64), c.to(tl.int64)
    if PACKED:
        w = w[:, None]
        offset = ((d * OH + h) * OW + w) * PITCH + c[None, :]
        step = PITCH
    else:
        w = w[None, :]
        offset = ((c[:, None] * OD + d) * OH + h) * OW + w
        live = live & (c[:, None] < NC)
        step = 1

    left = tl.load(grad + offset, live & (w < OW), other=0).to(tl.float32)
    right = tl.load(grad + offset + step, live & (w + 1 < OW), other=0).to(tl.float32)
    if VARIABLE_DIVISOR and not PACKED:
        left /= tl.maximum(_stride_two_divisor(d, h, w, ID, IH, IW, INCLUDE_PAD), 1)
        right /= tl.maximum(
            _stride_two_divisor(d, h, w + 1, ID, IH, IW, INCLUDE_PAD), 1
        )
    elif not VARIABLE_DIVISOR:
        left *= SCALE
        right *= SCALE
    return left, left + right


@triton.jit
def _store_stride_two_row(
    out,
    c,
    d,
    h,
    even,
    odd,
    live,
    w_start,
    NC,
    ID,
    IH,
    IW,
    PITCH,
    PACKED: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
    INDEX64: tl.constexpr,
):
    w = 2 * w_start + tl.arange(0, 2 * BW)
    if INDEX64:
        d, c = d.to(tl.int64), c.to(tl.int64)
    if PACKED:
        # Give the two width phases disjoint UB rows so the DMA to GM is contiguous.
        buf = dsa.alloc(
            [2 * BW, BC], dtype=out.dtype.element_ty, mem_addr_space=dsa.ascend.UB
        )
        lo = dsa.subview(buf, [0, 0], [BW, BC], [2, 1])
        hi = dsa.subview(buf, [1, 0], [BW, BC], [2, 1])
        dsa.to_buffer(even.to(out.dtype.element_ty), bind_buffer=lo)
        dsa.to_buffer(odd.to(out.dtype.element_ty), bind_buffer=hi)
        row = dsa.to_tensor(buf, writable=False)
        offset = ((d * IH + h) * IW + w[:, None]) * PITCH + c[None, :]
        tl.store(out + offset, row, live & (w[:, None] < IW))
    else:
        row = tl.reshape(tl.join(even, odd), (BC, 2 * BW))
        offset = ((c[:, None] * ID + d) * IH + h) * IW + w[None, :]
        tl.store(out + offset, row, live & (c[:, None] < NC) & (w[None, :] < IW))


@triton.jit
def _stride_two_tile(
    grad,
    out,
    NC,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    PITCH,
    INCLUDE_PAD: tl.constexpr,
    SCALE,
    PACKED: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
    ROW_PAIRS,
    INDEX64: tl.constexpr,
    VARIABLE_DIVISOR: tl.constexpr,
    c,
    d,
    first,
    w_start,
):
    a0, a1 = _load_stride_two_row(
        grad,
        c,
        d,
        first,
        (d < OD) & (first < OH),
        w_start,
        NC,
        OD,
        OH,
        OW,
        ID,
        IH,
        IW,
        PITCH,
        INCLUDE_PAD,
        SCALE,
        PACKED,
        BW,
        INDEX64,
        VARIABLE_DIVISOR,
    )
    b0, b1 = _load_stride_two_row(
        grad,
        c,
        d + 1,
        first,
        (d + 1 < OD) & (first < OH),
        w_start,
        NC,
        OD,
        OH,
        OW,
        ID,
        IH,
        IW,
        PITCH,
        INCLUDE_PAD,
        SCALE,
        PACKED,
        BW,
        INDEX64,
        VARIABLE_DIVISOR,
    )
    for i in range(ROW_PAIRS):
        h = first + i
        a2, a3 = _load_stride_two_row(
            grad,
            c,
            d,
            h + 1,
            (d < OD) & (h + 1 < OH),
            w_start,
            NC,
            OD,
            OH,
            OW,
            ID,
            IH,
            IW,
            PITCH,
            INCLUDE_PAD,
            SCALE,
            PACKED,
            BW,
            INDEX64,
            VARIABLE_DIVISOR,
        )
        b2, b3 = _load_stride_two_row(
            grad,
            c,
            d + 1,
            h + 1,
            (d + 1 < OD) & (h + 1 < OH),
            w_start,
            NC,
            OD,
            OH,
            OW,
            ID,
            IH,
            IW,
            PITCH,
            INCLUDE_PAD,
            SCALE,
            PACKED,
            BW,
            INDEX64,
            VARIABLE_DIVISOR,
        )
        even_h, odd_h = h * 2 < IH, h * 2 + 1 < IH
        odd_d = d * 2 + 1 < ID
        _store_stride_two_row(
            out,
            c,
            d * 2,
            h * 2,
            a0,
            a1,
            even_h,
            w_start,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
            INDEX64,
        )
        _store_stride_two_row(
            out,
            c,
            d * 2,
            h * 2 + 1,
            a0 + a2,
            a1 + a3,
            odd_h,
            w_start,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
            INDEX64,
        )
        _store_stride_two_row(
            out,
            c,
            d * 2 + 1,
            h * 2,
            a0 + b0,
            a1 + b1,
            even_h & odd_d,
            w_start,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
            INDEX64,
        )
        _store_stride_two_row(
            out,
            c,
            d * 2 + 1,
            h * 2 + 1,
            (a0 + a2) + (b0 + b2),
            (a1 + a3) + (b1 + b3),
            odd_h & odd_d,
            w_start,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
            INDEX64,
        )
        a0, a1 = a2, a3
        b0, b1 = b2, b3


@triton.jit
def _load_stride_one_row(
    grad,
    c,
    d,
    h,
    w_start,
    OD,
    OH,
    OW,
    PITCH,
    SCALE,
    BW: tl.constexpr,
    BC: tl.constexpr,
    INDEX64: tl.constexpr,
):
    w = w_start + tl.arange(0, BW)
    accum = tl.full((BW, BC), 0.0, tl.float32)
    if (d >= 0) & (d < OD) & (h >= 0) & (h < OH):
        if INDEX64:
            d = d.to(tl.int64)
        off = ((d * OH + h) * OW + w[:, None]) * PITCH + c[None, :]
        a = tl.load(grad + off - PITCH, (w[:, None] > 0) & (w[:, None] <= OW), other=0)
        b = tl.load(grad + off, w[:, None] < OW, other=0)
        accum = a.to(tl.float32) * SCALE + b.to(tl.float32) * SCALE
    return accum


@triton.jit
def _stride_one_tile(
    grad,
    expanded,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    PITCH,
    SCALE,
    BC: tl.constexpr,
    BW: tl.constexpr,
    ROWS: tl.constexpr,
    INDEX64: tl.constexpr,
    c,
    d,
    first,
    w_start,
):
    above = _load_stride_one_row(
        grad, c, d - 1, first - 1, w_start, OD, OH, OW, PITCH, SCALE, BW, BC, INDEX64
    )
    above += _load_stride_one_row(
        grad, c, d, first - 1, w_start, OD, OH, OW, PITCH, SCALE, BW, BC, INDEX64
    )
    w = w_start + tl.arange(0, BW)
    for i in range(ROWS):
        h = first + i
        row = _load_stride_one_row(
            grad, c, d - 1, h, w_start, OD, OH, OW, PITCH, SCALE, BW, BC, INDEX64
        )
        row += _load_stride_one_row(
            grad, c, d, h, w_start, OD, OH, OW, PITCH, SCALE, BW, BC, INDEX64
        )
        depth = d.to(tl.int64) if INDEX64 else d
        off = ((depth * IH + h) * IW + w[:, None]) * PITCH + c[None, :]
        tl.store(expanded + off, above + row, (h < IH) & (w[:, None] < IW))
        above = row


@triton.jit
def _rolling_planes(
    grad,
    out,
    NC,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    scale,
    BLOCK: tl.constexpr,
    INDEX64: tl.constexpr,
):
    # A dense upstream plane fits in UB. Reuse horizontal sums across rows,
    # then carry the vertical sums across depth without transposing either tensor.
    lane = tl.arange(0, BLOCK)
    y = lane // IW
    x = lane - y * IW
    pos = y * OW + x
    # The final lane is padding in the upstream plane and zero in the
    # horizontal sum. Map out-of-bounds reads there before the depth loop.
    left = tl.where((x > 0) & (y < OH), pos - 1, BLOCK - 1)
    right = tl.where((x < OW) & (y < OH), pos, BLOCK - 1)
    above = tl.where(y > 0, lane - IW, BLOCK - 1)
    for channel in range(tl.program_id(0), NC, tl.num_programs(0)):
        c = channel.to(tl.int64) if INDEX64 else channel
        prev = tl.full((BLOCK,), 0.0, tl.float32)
        for z in range(OD):
            offset = (c * OD + z) * OH * OW
            plane = (
                tl.load(grad + offset + lane, lane < OH * OW, other=0).to(tl.float32)
                * scale
            )
            horiz = tl.gather(plane, left, axis=0) + tl.gather(plane, right, axis=0)
            curr = horiz + tl.gather(horiz, above, axis=0)
            tl.store(out + (c * ID + z) * IH * IW + lane, prev + curr, lane < IH * IW)
            prev = curr
        tl.store(out + (c * ID + OD) * IH * IW + lane, prev, lane < IH * IW)


@libentry()
@triton.jit(
    do_not_specialize=[
        "NC",
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
        "PITCH",
        "SCALE",
    ]
)
def _overlapping_pool_rows(
    grad,
    out,
    NC,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    PITCH,
    SCALE,
    INTERLEAVE: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
    VARIABLE_DIVISOR: tl.constexpr,
    PACKED: tl.constexpr,
    INDEX64: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
    ROW_LIMIT: tl.constexpr,
    MULTI: tl.constexpr,
):
    if not INTERLEAVE and not PACKED:
        _rolling_planes(grad, out, NC, ID, IH, IW, OD, OH, OW, SCALE, BW, INDEX64)
        return
    if PACKED:
        pitch = tl.multiple_of(PITCH, BC)
    else:
        pitch = PITCH
    if INTERLEAVE:
        depths = tl.cdiv(ID, 2)
        widths = tl.cdiv(IW, 2 * BW)
        if ROW_LIMIT == 3:
            # With one program per strip the grid encodes the strip count.
            # Balance short tails without specializing on the input height.
            heights = tl.num_programs(1) // (depths * widths)
            rows = tl.cdiv(IH, 2 * heights)
        else:
            heights = tl.cdiv(IH, 2 * ROW_LIMIT)
            rows = ROW_LIMIT
    else:
        depths = ID
        rows = ROW_LIMIT
        heights = tl.cdiv(IH, ROW_LIMIT)
        widths = tl.cdiv(IW, BW)

    nx = tl.num_programs(0)
    ny = tl.num_programs(1)
    for i in range(_iterations(tl.cdiv(NC, BC), 0, MULTI)):
        channel_tile = i * nx + tl.program_id(0)
        c = channel_tile * BC + tl.arange(0, BC)
        for j in range(_iterations(depths * heights * widths, 1, MULTI)):
            tile = j * ny + tl.program_id(1)
            d = tile // (heights * widths)
            first = (tile // widths % heights) * rows
            w_start = (tile % widths) * BW
            if INTERLEAVE:
                _stride_two_tile(
                    grad,
                    out,
                    NC,
                    ID,
                    IH,
                    IW,
                    OD,
                    OH,
                    OW,
                    pitch,
                    INCLUDE_PAD,
                    SCALE,
                    PACKED,
                    BC,
                    BW,
                    rows,
                    INDEX64,
                    VARIABLE_DIVISOR,
                    c,
                    d,
                    first,
                    w_start,
                )
            else:
                _stride_one_tile(
                    grad,
                    out,
                    ID,
                    IH,
                    IW,
                    OD,
                    OH,
                    OW,
                    pitch,
                    SCALE,
                    BC,
                    BW,
                    ROW_LIMIT,
                    INDEX64,
                    c,
                    d,
                    first,
                    w_start,
                )


def _launch(kernel, columns, tiles, cores, *args):
    # Use one program per tile for short grids. Only pay grid-stride
    # loop overhead when there are more than 32 waves of work.
    multi = columns * tiles > 32 * cores
    if multi:
        columns = min(columns, cores)
        tiles = min(tiles, triton.cdiv(32 * cores, columns))
    kernel[(columns, tiles)](*args, multi)


def launch_fast_backward(
    grad, out, kernel, stride, pad, count_include_pad, scale, cores
):
    """Use rolling rows for the two-window overlap patterns supported by this layout."""
    if grad.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    stride_two = (kernel, stride, pad) == ((3, 3, 3), (2, 2, 2), (1, 1, 1))
    stride_one = (kernel, stride, pad) == ((2, 2, 2), (1, 1, 1), (0, 0, 0))
    if not stride_two and not (stride_one and scale is not None):
        return False

    spatial, pooled = out.shape[-3:], grad.shape[-3:]
    depth, height, width = spatial
    nc = out.shape[0] * out.shape[1]
    # Below one vector tile of spatial work, pack channels to amortize
    # loop and local gather costs. Large planes require row tiling in UB.
    planes = stride_one and 256 < height * width <= 2048 and nc >= cores
    direct_bc = 16
    packed = not planes and (
        stride_one
        or (nc > min(cores, direct_bc) and dsa is not None and hasattr(dsa, "alloc"))
    )
    if planes:
        bc, bw, pitch = 1, triton.next_power_of_2(height * width), nc
    elif packed:
        row_width = triton.cdiv(width, 2) if stride_two else width
        bw = min(64, triton.next_power_of_2(row_width))
        # Each rolling row retains several FP32 vectors. Limit their UB footprint.
        bc = min(256, 2048 // bw)
        # Limit channel padding when fewer than one wave of direct blocks fits.
        if stride_two and nc < direct_bc * cores:
            bc = min(bc, 2 * direct_bc if nc <= 2 * direct_bc else 128)
        pitch = triton.cdiv(nc, bc) * bc
    else:
        bw = min(32, triton.next_power_of_2(triton.cdiv(width, 2)))
        bc, pitch = direct_bc, nc

    normalized = scale is None
    volume, pooled_volume = math.prod(spatial), math.prod(pooled)
    index64 = max(volume, pooled_volume) * pitch >= 2**31
    if packed:
        packed_grad = torch.empty(
            (pooled_volume, pitch),
            dtype=torch.float32 if normalized else grad.dtype,
            device=grad.device,
        )
        expanded = torch.empty((volume, pitch), dtype=out.dtype, device=out.device)
        io_bc = min(128, bc)
        pack_bp = min(128, triton.next_power_of_2(pooled_volume))
        # Amortize the divisor calculation over the full channel tile when
        # the FP32 transpose fits in the same 16K-element UB budget.
        pack_bc = min(bc, 16384 // pack_bp) if normalized else io_bc

        def transpose(src, dst, pack, channels, block):
            # Unpacking needs only the volume. Omit unused scalar arguments.
            size = pooled_volume if pack else volume
            _launch(
                _transpose_grad,
                pitch // channels,
                triton.cdiv(size, block),
                cores,
                src,
                dst,
                nc,
                *(spatial if pack else (None,) * 3),
                size,
                *(pooled[1:] if pack else (None, None)),
                pitch,
                pack,
                pack and count_include_pad,
                pack and normalized,
                index64,
                channels,
                block,
            )

        transpose(grad, packed_grad, True, pack_bc, pack_bp)
    else:
        packed_grad, expanded = grad, out

    # Long rolling strips reduce redundant row loads when there are enough
    # tiles for several waves. Keep finer tiling for short channel groups.
    strips = triton.cdiv(nc, bc) * depth * triton.cdiv(height, 4)
    rows = 4 if stride_one and strips >= 4 * cores else 2
    step = 2 if stride_two else 1
    slices = triton.cdiv(depth, step) * triton.cdiv(width, step * bw)
    row_limit = rows
    if stride_two:
        # Balance launch waves against the number of serial row pairs.
        groups = triton.cdiv(nc, bc) * slices
        waves_two = triton.cdiv(groups * triton.cdiv(height, 4), cores)
        waves_three = triton.cdiv(groups * triton.cdiv(height, 6), cores)
        waves_four = triton.cdiv(groups * triton.cdiv(height, 8), cores)
        # Keep compact channel groups on the same dynamic strip kernel across waves.
        if nc <= (2 if packed else 1) * bc and waves_two <= 32:
            row_limit = 3
            if 3 * waves_three <= 2 * waves_two:
                rows = row_limit
        elif packed and 2 * waves_four <= waves_two:
            rows = row_limit = 4
    row_tiles = slices * triton.cdiv(height, step * rows)
    _launch(
        _overlapping_pool_rows,
        triton.cdiv(nc, bc),
        1 if planes else row_tiles,
        cores,
        packed_grad,
        expanded,
        nc,
        *spatial,
        *pooled,
        pitch,
        1.0 if normalized else scale,
        stride_two,
        count_include_pad,
        normalized,
        packed,
        index64,
        bc,
        bw,
        row_limit,
    )
    if packed:
        # Longer contiguous stores amortize DMA overhead on saturated grids.
        if pitch * volume > 32 * cores * 16384:
            transpose(expanded, out, False, min(64, io_bc), 256)
        else:
            transpose(expanded, out, False, io_bc, 128)
    return True
