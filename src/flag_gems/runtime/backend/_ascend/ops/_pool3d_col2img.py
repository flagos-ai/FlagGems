# Copyright 2026 FlagOS Contributors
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

"""Dynamic phase packing and plane-owned FP32 pooling backward."""

import math

import torch
import triton
import triton.language as tl
from triton.experimental.tle.language import dsa

from flag_gems.utils import libentry


@triton.jit
def _quotient(numerator, divisor, inv):
    # The packer's FP32 quotient estimate is at most one away for 24-bit
    # numerators. Correct both directions using the integer remainder.
    q = (numerator.to(tl.float32) * inv).to(tl.int32)
    remainder = numerator - q * divisor
    return q + (remainder >= divisor).to(tl.int32) - (remainder < 0).to(tl.int32)


@triton.jit
def _pack_tile(
    grad,
    index,
    packed_grad,
    packed_key,
    flags,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    inv_ohw,
    inv_ow,
    BC: tl.constexpr,
    BS: tl.constexpr,
    PACKED_CHANNEL_TILE: tl.constexpr,
    DEPTH_STRIDE_ONE: tl.constexpr,
    tile,
    WIDE: tl.constexpr,
    EXACT_FP32_QUOTIENT: tl.constexpr,
    UNAMBIGUOUS_OFFSETS: tl.constexpr,
):
    offset_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    output_volume = OD.to(offset_type) * OH * OW
    IV = ID.to(offset_type) * IH * IW
    PARTS = (output_volume + BS - 1) // BS
    channel_tile, part = tile // PARTS, tile % PARTS
    c = channel_tile * BC + tl.arange(0, BC)
    s = part * BS + tl.arange(0, BS)
    src = (c.to(offset_type) * output_volume)[:, None] + s[None, :]
    mask = (c[:, None] < P) & (s[None, :] < output_volume)
    val = tl.load(grad + src, mask, other=0)
    raw = tl.load(index + src, mask, other=-1)
    valid = mask & (raw >= 0) & (raw < IV)
    key = tl.where(valid, raw, 0).to(tl.int32 if EXACT_FP32_QUOTIENT else offset_type)
    ihw = IH.to(offset_type) * IW
    ohw = OH.to(offset_type) * OW
    if EXACT_FP32_QUOTIENT:
        od = _quotient(s, ohw, inv_ohw)
        rem = s - od * ohw
        oh = _quotient(rem, OW, inv_ow)
    else:
        od = s // ohw
        rem = s - od * ohw
        oh = rem // OW
    input_d = (1 if DEPTH_STRIDE_ONE else 2) * od
    input_h = 2 * oh
    input_w = 2 * (rem - oh * OW)
    if UNAMBIGUOUS_OFFSETS:
        # A window reaches at most one position in each direction.
        # With at least three columns and rows, adjacent bands of flattened
        # window offsets are disjoint. Decode the relative index with
        # comparisons, then reject coordinates wrapping across a row or slab.
        center = input_d * ihw + input_h * IW + input_w
        delta = (key - center[None, :]).to(tl.float32)
        dd = tl.where(delta > ihw // 2, 1.0, tl.where(delta < -(ihw // 2), -1.0, 0.0))
        remainder = delta - dd * ihw
        dh = tl.where(
            remainder > IW // 2, 1.0, tl.where(remainder < -(IW // 2), -1.0, 0.0)
        )
        dw = remainder - dh * IW
        h = input_h[None, :] + dh
        w = input_w[None, :] + dw
        valid_position = (h >= 0) & (h < IH) & (w >= 0) & (w < IW)
    else:
        d = key // ihw
        remainder = key - d * ihw
        h = remainder // IW
        dd = d - input_d[None, :]
        dh = h - input_h[None, :]
        dw = remainder - h * IW - input_w[None, :]
        valid_position = True
    inside_depth = ((dd >= 0) & (dd <= 1)) if DEPTH_STRIDE_ONE else tl.abs(dd) <= 1
    in_window = valid_position & inside_depth & (tl.abs(dh) <= 1) & (tl.abs(dw) <= 1)
    code = tl.where(valid & in_window, 13 + 9 * dd + 3 * dh + dw, -1).to(tl.float16)
    # Each read tile is wholly within one packed channel block. Using
    # the scalar program index preserves affine, unit-stride lane writes.
    SUBTILES = PACKED_CHANNEL_TILE // BC
    block = channel_tile // SUBTILES
    channel = channel_tile % SUBTILES * BC + tl.arange(0, BC)
    dest = (
        block.to(offset_type) * output_volume + s[:, None]
    ) * PACKED_CHANNEL_TILE + channel[None, :]
    pm = s[:, None] < output_volume
    tl.store(packed_grad + dest, tl.trans(val), pm)
    tl.store(packed_key + dest, tl.trans(code), pm)
    outside = tl.max((valid & ~in_window).to(tl.int32), 1)
    outside_planes = tl.sum(outside << tl.arange(0, BC), 0)
    tl.store(flags + channel_tile.to(offset_type) * PARTS + part, outside_planes)


@triton.jit
def _load_packed_row(
    grad,
    index,
    offset,
    first_width,
    d,
    h,
    live,
    OH,
    OW,
    BC: tl.constexpr,
    BW: tl.constexpr,
):
    width = first_width + tl.arange(0, BW * 2)
    addr = ((d * OH + h) * OW + width[:, None]) * BC + offset[None, :]
    # The packer writes the full channel block, including padded lanes.
    mask = live & (h < OH) & (width[:, None] < OW)
    return tl.load(index + addr, mask, other=-1.0), tl.load(
        grad + addr, mask, other=0.0
    )


@triton.jit
def _row_terms(
    keys, vals, code, BW: tl.constexpr, BC: tl.constexpr, FOLLOWING: tl.constexpr
):
    k0 = dsa.extract_slice(keys, [0, 0], [BW, BC], [1, 1])
    k1 = dsa.extract_slice(keys, [1, 0], [BW, BC], [1, 1])
    v0 = dsa.extract_slice(vals, [0, 0], [BW, BC], [1, 1]).to(tl.float32)
    v1 = dsa.extract_slice(vals, [1, 0], [BW, BC], [1, 1]).to(tl.float32)
    if FOLLOWING:
        a00 = tl.full((BW, BC), 0, tl.float32)
        a01 = tl.full((BW, BC), 0, tl.float32)
    else:
        a00 = tl.where(k0 == code, v0, 0.0)
        a01 = tl.where(k0 == code + 1.0, v0, 0.0) + tl.where(k1 == code - 1.0, v1, 0.0)
    a10 = tl.where(k0 == code + 3.0, v0, 0.0)
    a11 = tl.where(k0 == code + 4.0, v0, 0.0) + tl.where(k1 == code + 2.0, v1, 0.0)
    return a00, a01, a10, a11


@triton.jit
def _roll_tile(
    grad,
    index,
    out,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    BC: tl.constexpr,
    BW: tl.constexpr,
    pairs,
    tile,
    WIDTH_TILES,
    DEPTH_STRIDE_ONE: tl.constexpr = False,
    WIDE: tl.constexpr = False,
):
    height_tiles = (OH + pairs - 1) // pairs
    first_width = tile % WIDTH_TILES * BW
    spatial_tile = tile // WIDTH_TILES
    depth_tile = spatial_tile // height_tiles
    # Stripe channels before depth so cores share the partial final slab.
    channel_tiles = (P + BC - 1) // BC
    block = depth_tile % channel_tiles
    offset_type: tl.constexpr = tl.int64 if WIDE else tl.int32
    c = block * BC + tl.arange(0, BC)
    offset = block.to(offset_type) * OD * OH * OW * BC + tl.arange(0, BC)
    current_depth = depth_tile // channel_tiles
    start = spatial_tile % height_tiles * pairs
    if DEPTH_STRIDE_ONE:
        od = tl.minimum(current_depth, OD - 1)
        neighbor = current_depth - 1
        extra_depth = (current_depth > 0) & (current_depth < OD)
        depth_base = current_depth
        primary_code = (13 + 9 * (current_depth - od)).to(tl.float16)
        neighbor_code = tl.full((), 22, tl.float16)
    else:
        od = current_depth
        neighbor = od + 1
        extra_depth = neighbor < OD
        depth_base = 2 * od
        primary_code = tl.full((), 13, tl.float16)
        neighbor_code = tl.full((), 4, tl.float16)
    k0, v0 = _load_packed_row(
        grad, index, offset, first_width, od, start, True, OH, OW, BC, BW
    )
    k1, v1 = _load_packed_row(
        grad,
        index,
        offset,
        first_width,
        neighbor,
        start,
        extra_depth,
        OH,
        OW,
        BC,
        BW,
    )
    # Adjacent input rows and depths consume the same pooled rows.
    row_buffer = dsa.alloc([2 * BW, BC], dtype=tl.float32, mem_addr_space=dsa.ascend.UB)
    even_width = dsa.subview(row_buffer, [0, 0], [BW, BC], [2, 1])
    odd_width = dsa.subview(row_buffer, [1, 0], [BW, BC], [2, 1])
    for row in range(0, tl.minimum(pairs, OH - start)):
        h = start + row
        n0, u0 = _load_packed_row(
            grad, index, offset, first_width, od, h + 1, True, OH, OW, BC, BW
        )
        n1, u1 = _load_packed_row(
            grad,
            index,
            offset,
            first_width,
            neighbor,
            h + 1,
            extra_depth,
            OH,
            OW,
            BC,
            BW,
        )
        for phase in tl.static_range(1 if DEPTH_STRIDE_ONE else 2):
            d = depth_base + phase
            if DEPTH_STRIDE_ONE or d < ID:
                code = primary_code + phase * 9.0
                a00, a01, a10, a11 = _row_terms(k0, v0, code, BW, BC, False)
                _, _, r10, r11 = _row_terms(n0, u0, code - 6.0, BW, BC, True)
                a10 += r10
                a11 += r11
                if DEPTH_STRIDE_ONE or phase == 1:
                    if DEPTH_STRIDE_ONE or extra_depth:
                        b00, b01, b10, b11 = _row_terms(
                            k1, v1, neighbor_code, BW, BC, False
                        )
                        _, _, s10, s11 = _row_terms(
                            n1, u1, neighbor_code - 6.0, BW, BC, True
                        )
                        a00 += b00
                        a01 += b01
                        a10 += b10 + s10
                        a11 += b11 + s11
                x = 2 * first_width + tl.arange(0, 2 * BW)
                dst = (
                    (c.to(offset_type) * (ID * IH * IW))[:, None]
                    + (d * IH + 2 * h) * IW
                    + x[None, :]
                )
                valid = (c[:, None] < P) & (x[None, :] < IW)
                dsa.to_buffer(a00, bind_buffer=even_width)
                dsa.to_buffer(a01, bind_buffer=odd_width)
                even = tl.trans(dsa.to_tensor(row_buffer, writable=False))
                tl.store(out + dst, even, valid & (2 * h < IH))
                dsa.to_buffer(a10, bind_buffer=even_width)
                dsa.to_buffer(a11, bind_buffer=odd_width)
                odd = tl.trans(dsa.to_tensor(row_buffer, writable=False))
                tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        k0, v0 = n0, u0
        k1, v1 = n1, u1


@libentry()
@triton.jit(
    do_not_specialize=[
        "P",
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
        "tiles",
        "inv_ohw",
        "inv_ow",
    ]
)
def _pack_phase_keys(
    grad,
    index,
    packed_grad,
    packed_key,
    flags,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    inv_ohw,
    inv_ow,
    tiles,
    BC: tl.constexpr,
    BS: tl.constexpr,
    CHANNELS: tl.constexpr,
    DEPTH_STRIDE_ONE: tl.constexpr,
    WIDE: tl.constexpr,
    EXACT_FP32_QUOTIENT: tl.constexpr,
    UNAMBIGUOUS_OFFSETS: tl.constexpr,
):
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        _pack_tile(
            grad,
            index,
            packed_grad,
            packed_key,
            flags,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            inv_ohw,
            inv_ow,
            BC,
            BS,
            CHANNELS,
            DEPTH_STRIDE_ONE,
            tile,
            WIDE,
            EXACT_FP32_QUOTIENT,
            UNAMBIGUOUS_OFFSETS,
        )


@libentry()
@triton.jit(
    do_not_specialize=[
        "P",
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
        "width_tiles",
        "pairs",
        "tiles",
    ]
)
def _roll_phase_keys(
    grad,
    index,
    out,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    width_tiles,
    pairs,
    tiles,
    BC: tl.constexpr,
    BW: tl.constexpr,
    DEPTH_STRIDE_ONE: tl.constexpr,
    WIDE: tl.constexpr,
):
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        _roll_tile(
            grad,
            index,
            out,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            BC,
            BW,
            pairs,
            tile,
            width_tiles,
            DEPTH_STRIDE_ONE,
            WIDE,
        )


@triton.jit
def _strided_offset(plane, s, channels, height, width, sn, sc, sd, sh, sw):
    # Keep strides as scalar SSA arguments across both JIT calls. FlagTree can
    # capture a tuple of runtime strides as a constant from the caller.
    batch = plane // channels
    channel = plane % channels
    depth = s // (height * width)
    row = s // width % height
    return (
        batch.to(tl.int64) * sn
        + channel.to(tl.int64) * sc
        + depth.to(tl.int64) * sd
        + row.to(tl.int64) * sh
        + (s % width).to(tl.int64) * sw
    )


@triton.jit
def _repair_slab(
    grad,
    index,
    out,
    plane,
    first,
    IV,
    OV,
    channels,
    OH,
    OW,
    BLOCK: tl.constexpr,
    READ: tl.constexpr,
    GC: tl.constexpr,
    IC: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
    gs0=0,
    gs1=0,
    gs2=0,
    gs3=0,
    gs4=0,
    is0=0,
    is1=0,
    is2=0,
    is3=0,
    is4=0,
):
    acc = dsa.to_buffer(tl.full((BLOCK,), 0, tl.float32), dsa.ascend.UB)
    lane = tl.arange(0, READ)
    for start in range(0, OV, READ):
        s = start + lane
        flat = plane.to(tl.int64) * OV + s
        go = flat
        if not GC:
            go = _strided_offset(plane, s, channels, OH, OW, gs0, gs1, gs2, gs3, gs4)
        io = flat
        if not IC:
            io = _strided_offset(plane, s, channels, OH, OW, is0, is1, is2, is3, is4)
        raw = tl.load(index + io, s < OV, other=-1)
        v = tl.load(grad + go, s < OV, other=0).to(tl.float32)
        valid = (raw >= first) & (raw < tl.minimum(IV, first + BLOCK - 1))
        key = tl.where(valid, raw - first, BLOCK - 1).to(tl.int32)
        lo = tl.min(tl.where(valid, key, BLOCK), 0)
        hi = tl.max(tl.where(valid, key, -1), 0)
        if hi >= 0:
            if lo == hi:
                target = dsa.subview(acc, [lo], [1], [1])
                delta = tl.sum(tl.where(valid, v, 0.0), 0)
                dsa.to_buffer(
                    dsa.to_tensor(target, writable=False) + delta, bind_buffer=target
                )
            else:
                value = tl.where(valid, v, 0.0)
                for j in tl.range(tl.minimum(OV - start, READ), loop_unroll_factor=4):
                    slot = dsa.extract_element(key, [j])
                    delta = dsa.extract_element(value, [j])
                    target = dsa.subview(acc, [slot], [1], [1])
                    dsa.to_buffer(
                        dsa.to_tensor(target, writable=False) + delta,
                        bind_buffer=target,
                    )
    lane_out = tl.arange(0, BLOCK)
    pos = first + lane_out
    if CHANNELS_LAST:
        dest = (plane.to(tl.int64) // channels * IV + pos) * channels + plane % channels
    else:
        dest = plane.to(tl.int64) * IV + pos
    tl.store(
        out + dest,
        dsa.to_tensor(acc, writable=False),
        (pos < IV) & (lane_out < BLOCK - 1),
    )


@triton.jit
def _single_source(grad, index, out, P, IV, tile, GROUP: tl.constexpr):
    # Spend the unused 16 source lanes on independent planes.
    plane = tile * (16 * GROUP) + tl.arange(0, (16 * GROUP))
    raw = tl.load(index + plane, plane < P, other=-1)
    val = tl.load(grad + plane, plane < P, other=0)
    for start in range(0, IV, 16):
        dst = start + tl.arange(0, 16)
        value = tl.where(raw[:, None] == dst[None, :], val[:, None], 0.0)
        tl.store(
            out + plane[:, None].to(tl.int64) * IV + dst[None, :],
            value,
            (plane[:, None] < P) & (dst[None, :] < IV),
        )


@triton.jit
def _gather_disjoint(
    grad,
    index,
    out,
    tile,
    P,
    IV,
    OV,
    IH,
    IW,
    OH,
    OW,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    READ: tl.constexpr,
):
    # Disjoint 2x2x2 windows have one possible source per destination.
    # Gather the entire group from UB, including a masked last plane.
    start = tile * GROUP
    p = start + tl.arange(0, GROUP)
    s = tl.arange(0, READ)
    pos = p[:, None].to(tl.int64) * OV + s[None, :]
    mask = (p[:, None] < P) & (s[None, :] < OV)
    raw = tl.load(index + pos, mask, other=-1)
    key_type: tl.constexpr = tl.float16 if BLOCK <= 2048 else tl.float32
    key = tl.where((raw >= 0) & (raw < IV), raw, -1).to(key_type)
    value_type: tl.constexpr = (
        tl.float16 if grad.dtype.element_ty == tl.float16 else tl.float32
    )
    val = tl.load(grad + pos, mask, other=0).to(value_type)
    dst = tl.arange(0, BLOCK)
    # Reciprocal multiplication rounds upwards. With axes >= 2 and at
    # most 4096 lanes the product fits int32 and the error is below one.
    flat = (dst * ((1048576 + IW - 1) // IW)) >> 20
    flat -= (flat * IW > dst).to(tl.int32)
    d = (flat * ((1048576 + IH - 1) // IH)) >> 20
    d -= (d * IH > flat).to(tl.int32)
    h = flat - d * IH
    w = dst - flat * IW
    source = ((d >> 1) * OH + (h >> 1)) * OW + (w >> 1)
    slot = tl.arange(0, GROUP)[:, None] * READ + tl.minimum(source[None, :], READ - 1)
    offsets = tl.reshape(slot, (GROUP * BLOCK,))
    k = tl.reshape(
        tl.gather(tl.reshape(key, (GROUP * READ,)), offsets, 0), (GROUP, BLOCK)
    )
    v = tl.reshape(
        tl.gather(tl.reshape(val, (GROUP * READ,)), offsets, 0), (GROUP, BLOCK)
    )
    hit = k == dst[None, :].to(key_type)
    # A source can match only its own unique spatial index. Equality
    # proves full coverage. A missing match (including a collision) needs
    # the same FP32 indexed accumulation as an arbitrary ATen call.
    count = tl.sum(tl.reshape(hit, (GROUP * BLOCK,)).to(tl.int32), 0)
    if count == tl.minimum(P - start, GROUP) * OV:
        tl.store(
            out + p[:, None].to(tl.int64) * IV + dst[None, :],
            tl.where(hit, v, 0.0),
            (p[:, None] < P) & (dst[None, :] < IV),
        )
    else:
        for j in range(tl.minimum(P - start, GROUP)):
            _repair_slab(
                grad,
                index,
                out,
                start + j,
                0,
                IV,
                OV,
                1,
                OH,
                OW,
                2 * BLOCK,
                READ,
                True,
                True,
                False,
            )


@triton.jit
def _bit_or(left, right):
    return left | right


@libentry()
@triton.jit(
    do_not_specialize=[
        "P",
        "IV",
        "OV",
        "channels",
        "OH",
        "OW",
        "IH",
        "IW",
        "gs0",
        "gs1",
        "gs2",
        "gs3",
        "gs4",
        "is0",
        "is1",
        "is2",
        "is3",
        "is4",
        "parts",
        "slabs",
        "tiles",
    ]
)
def _reduce_planes(
    grad,
    index,
    out,
    flags,
    P,
    IV,
    OV,
    channels,
    OH,
    OW,
    IH,
    IW,
    gs0,
    gs1,
    gs2,
    gs3,
    gs4,
    is0,
    is1,
    is2,
    is3,
    is4,
    parts,
    slabs,
    tiles,
    FLAG_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    READ: tl.constexpr,
    GROUP: tl.constexpr,
    DISJOINT: tl.constexpr,
    SMALL: tl.constexpr,
    CHECK_FLAGS: tl.constexpr,
    GC: tl.constexpr,
    IC: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
):
    if SMALL:
        if OV == 1:
            for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
                _single_source(grad, index, out, P, IV, tile, GROUP)
        else:
            for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
                plane = tile * GROUP + tl.arange(0, GROUP)
                source = tl.arange(0, READ)
                target = tl.arange(0, BLOCK)
                pos = plane[:, None].to(tl.int64) * OV + source[None, :]
                live = (plane[:, None] < P) & (source[None, :] < OV)
                raw = tl.load(index + pos, live, other=-1)
                key = tl.where((raw >= 0) & (raw < IV), raw, -1).to(tl.float16)
                val = tl.load(grad + pos, live, other=0)
                for start in range(0, IV, BLOCK):
                    dst = start + target
                    value = tl.sum(
                        tl.where(
                            key[:, :, None] == dst[None, None, :].to(tl.float16),
                            val[:, :, None],
                            0.0,
                        ),
                        1,
                        dtype=tl.float32,
                    )
                    tl.store(
                        out + plane[:, None].to(tl.int64) * IV + dst[None, :],
                        value,
                        (plane[:, None] < P) & (dst[None, :] < IV),
                    )
    else:
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            if DISJOINT:
                _gather_disjoint(
                    grad,
                    index,
                    out,
                    tile,
                    P,
                    IV,
                    OV,
                    IH,
                    IW,
                    OH,
                    OW,
                    GROUP,
                    BLOCK,
                    READ,
                )
            elif CHECK_FLAGS:
                # Consecutive channel groups share a scan of one UB vector.
                # Keep every part of a group under one owner, even for long planes.
                span = tl.maximum(1, FLAG_BLOCK // parts)
                first = tile * span
                groups = tl.minimum(span, (P + GROUP - 1) // GROUP - first)
                lanes = tl.arange(0, FLAG_BLOCK)
                bad = 0
                for start in range(0, parts * groups, FLAG_BLOCK):
                    part = start + lanes
                    flag = tl.load(
                        flags + first.to(tl.int64) * parts + part,
                        part < parts * groups,
                        other=0,
                    )
                    bad |= tl.reduce(flag, 0, _bit_or)
                if bad != 0:
                    for row in range(groups):
                        bits = bad
                        if groups > 1:
                            bits = 0
                            for part_id in range(parts):
                                bits |= tl.load(
                                    flags + (first + row).to(tl.int64) * parts + part_id
                                )
                        for j in range(GROUP):
                            if (bits & (1 << j)) != 0:
                                for slab in range(slabs):
                                    _repair_slab(
                                        grad,
                                        index,
                                        out,
                                        (first + row) * GROUP + j,
                                        slab * (BLOCK - 1),
                                        IV,
                                        OV,
                                        channels,
                                        OH,
                                        OW,
                                        BLOCK,
                                        READ,
                                        GC,
                                        IC,
                                        CHANNELS_LAST,
                                        gs0,
                                        gs1,
                                        gs2,
                                        gs3,
                                        gs4,
                                        is0,
                                        is1,
                                        is2,
                                        is3,
                                        is4,
                                    )
            else:
                _repair_slab(
                    grad,
                    index,
                    out,
                    tile // slabs,
                    tile % slabs * (BLOCK - 1),
                    IV,
                    OV,
                    channels,
                    OH,
                    OW,
                    BLOCK,
                    READ,
                    GC,
                    IC,
                    CHANNELS_LAST,
                    gs0,
                    gs1,
                    gs2,
                    gs3,
                    gs4,
                    is0,
                    is1,
                    is2,
                    is3,
                    is4,
                )


def reduce_planes(
    grad,
    indices,
    output,
    cores,
    *,
    flags,
    flag_group=1,
    channels_last=False,
    small=False,
    disjoint=False,
):
    """Assign each destination slab to one program, preserving repeated indices."""
    iv = math.prod(output.shape[-3:])
    ov = math.prod(grad.shape[-3:])
    planes = grad.numel() // ov
    checked = flags is not None
    parts = flags.shape[1] if checked else 1
    contiguous = grad.is_contiguous() and indices.is_contiguous() and not channels_last
    # Two FP16 vectors fit the UB budget of a single FP32 vector.
    # Use that extra capacity for disjoint windows with multiple sources.
    # Single-source planes only need one broadcast.
    narrow = grad.element_size() == 2
    direct = (
        disjoint and contiguous and iv <= 4096 and (not small or (narrow and ov > 1))
    )
    small = small and not direct
    if small:
        # Leave one 32-byte vector off the 256-byte half-precision
        # row pitch. FP32 uses fewer columns and more planes per group.
        group, block = (8, 112) if narrow else (16, 64)
        read, slabs = 16, 1
    elif direct:
        block = max(256, triton.next_power_of_2(iv))
        half = grad.dtype == torch.float16 and block <= 2048
        lanes = 8192 if half else 4096
        group, read, slabs = lanes // block, block // 8, 1
    else:
        # One slot in the FP32 UB slab is reserved for out-of-range indices.
        capacity = 8192 if contiguous else 1024
        block = capacity if checked else min(capacity, triton.next_power_of_2(iv + 1))
        group, read, slabs = flag_group, 256, triton.cdiv(iv, block - 1)
    batch = group * read if small and ov == 1 else group
    flag_block = 32
    if checked:
        batch *= max(1, flag_block // parts)
    tiles = triton.cdiv(planes, batch) * (1 if checked else slabs)
    gs = (0, *grad.stride()) if grad.ndim == 4 else grad.stride()
    ix = (0, *indices.stride()) if indices.ndim == 4 else indices.stride()
    _reduce_planes[(min(tiles, cores),)](
        grad,
        indices,
        output,
        flags if flags is not None else indices,
        planes,
        iv,
        ov,
        output.shape[-4],
        *grad.shape[-2:],
        *output.shape[-2:],
        *gs,
        *ix,
        parts,
        slabs,
        tiles,
        flag_block,
        block,
        read,
        group,
        direct,
        small,
        flags is not None,
        grad.is_contiguous(),
        indices.is_contiguous(),
        channels_last,
    )


def col2img_pool_grad(grad, indices, output, cores, depth_stride_one):
    """Pack window-local phases, roll rows, and repair off-window indices."""
    id_, ih, iw = output.shape[-3:]
    od, oh, ow = grad.shape[-3:]
    volume = od * oh * ow
    planes = grad.numel() // volume
    # Cap the width of a row tile and the number of its live UB vectors.
    # A single depth phase or a narrow channel block leaves room for
    # a wider row without exceeding the 1024-lane working set.
    width_limit = 32 if depth_stride_one or planes <= 1024 // 32 else 16
    width = min(width_limit, max(8, triton.next_power_of_2(ow)))
    channels = min(128, max(16, 1024 // width))
    if planes < channels:
        channels = max(16, triton.next_power_of_2(planes))
    element_bytes = grad.element_size() + indices.element_size()
    # Larger channel tiles use more contiguous packed writes while keeping
    # the product of channel and spatial lanes within the same UB budget.
    pack_channels = min(32, max(16, channels // 4)) if element_bytes <= 8 else 16
    pack_bound = 4096 // pack_channels if element_bytes <= 8 else 128
    pack_spatial = min(pack_bound, max(128, triton.next_power_of_2(volume)))
    channel_tiles = triton.cdiv(planes, channels)
    pitch = channel_tiles * channels
    parts = triton.cdiv(volume, pack_spatial)
    flags = torch.empty(
        (pitch // pack_channels, parts), device=grad.device, dtype=torch.int32
    )
    packed_grad = torch.empty((volume, pitch), device=grad.device, dtype=grad.dtype)
    packed_key = torch.empty((volume, pitch), device=grad.device, dtype=torch.float16)
    tiles = (pitch // pack_channels) * parts
    _pack_phase_keys[(min(tiles, cores),)](
        grad,
        indices,
        packed_grad,
        packed_key,
        flags,
        planes,
        id_,
        ih,
        iw,
        od,
        oh,
        ow,
        1.0 / (oh * ow),
        1.0 / ow,
        tiles,
        pack_channels,
        pack_spatial,
        channels,
        depth_stride_one,
        max(pitch * volume, id_ * ih * iw) >= 2**31,
        volume + pack_spatial <= 2**24,
        # Keep the decoded relative coordinates exact in FP32.
        ih >= 3 and iw >= 3 and id_ * ih * iw < 2**23,
        multibuffer=False,
    )
    width_tiles = triton.cdiv(ow, width)
    depth_tiles = id_ if depth_stride_one else od
    stripes = channel_tiles * depth_tiles * width_tiles

    # Estimate per-core waves in row units, including a half-row for
    # loading the shared halo. Only the loop bound changes at runtime.
    def row_cost(rows):
        waves = triton.cdiv(stripes * triton.cdiv(oh, rows), cores)
        return waves * (2 * rows + 1)

    # Reserve full-height stripes for grids with enough independent work.
    choices = (1, 2, oh) if stripes >= cores else (1, 2)
    pairs = 2 if depth_stride_one else min(choices, key=row_cost)
    tiles = stripes * triton.cdiv(oh, pairs)
    _roll_phase_keys[(min(tiles, cores),)](
        packed_grad,
        packed_key,
        output,
        planes,
        id_,
        ih,
        iw,
        od,
        oh,
        ow,
        width_tiles,
        pairs,
        tiles,
        channels,
        width,
        depth_stride_one,
        max(pitch * volume, output.numel()) >= 2**31,
    )
    reduce_planes(grad, indices, output, cores, flags=flags, flag_group=pack_channels)
    return output
