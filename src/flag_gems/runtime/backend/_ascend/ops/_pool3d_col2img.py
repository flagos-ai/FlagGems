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

"""Channel-tiled inverse pooling on the measured Ascend 910B layouts."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

try:
    from triton.experimental.tle.language import dsa
except ImportError:
    dsa = None


@libentry()
@triton.jit(do_not_specialize=["N", "IV"])
def _narrow_words(indices, output, N, IV, B: tl.constexpr):
    # This 910B host uses little-endian int64. Two contiguous int32 words
    # preserve the full range check without doing int64 vector comparisons.
    base = tl.program_id(0) * B
    words = base * 2 + tl.arange(0, B * 2)
    raw = tl.load(indices.to(tl.pointer_type(tl.int32)) + words, words < N * 2, other=0)
    lo, hi = tl.split(tl.reshape(raw, (B, 2)))
    valid = (hi == 0) & (lo >= 0) & (lo < IV)
    offset = base + tl.arange(0, B)
    tl.store(output + offset, tl.where(valid, lo, -1), offset < N)


@libentry()
@triton.jit(do_not_specialize=["P", "IV", "OV", "TILES"])
def _replace_outside_planes(
    grad,
    indices,
    output,
    flags,
    P,
    IV,
    OV,
    IB: tl.constexpr,
    OB: tl.constexpr,
    TILES,
    TB: tl.constexpr,
    GROUP: tl.constexpr,
    STRIPE: tl.constexpr,
):
    program = tl.program_id(0)
    tiles = tl.arange(0, TB)
    slots = tl.arange(0, GROUP)
    if STRIPE:
        stride = tl.num_programs(0) * STRIPE
        first = program * STRIPE
        planes = first + (slots // STRIPE) * stride + slots % STRIPE
    else:
        first = program * GROUP
        planes = first + slots
    group_bad = tl.load(
        flags + planes[:, None] * TILES + tiles[None, :],
        (planes[:, None] < P) & (tiles[None, :] < TILES),
        other=0,
    )
    per_plane = tl.max(group_bad, axis=1)
    if tl.max(per_plane, axis=0) != 0:
        for slot in range(GROUP):
            c = first + slot
            if STRIPE:
                c = first + (slot // STRIPE) * stride + slot % STRIPE
            if c < P:
                if STRIPE:
                    bad_plane = dsa.extract_element(per_plane, [slot])
                else:
                    bad = tl.load(flags + c * TILES + tiles, tiles < TILES, other=0)
                    bad_plane = tl.max(bad, axis=0)
                if bad_plane != 0:
                    lane = tl.arange(0, OB)
                    raw = tl.load(indices + c * OV + lane, lane < OV, other=-1)
                    val = tl.load(grad + c * OV + lane, lane < OV, other=0).to(
                        tl.float32
                    )
                    valid = (raw >= 0) & (raw < IV)
                    k = tl.where(valid, raw, IV).to(tl.int32)
                    v = tl.where(valid, val, 0.0)
                    ub = dsa.to_buffer(tl.full((IB,), 0, tl.float32), dsa.ascend.UB)
                    for i in tl.range(OV, loop_unroll_factor=4):
                        found = dsa.extract_element(k, [i])
                        addend = dsa.extract_element(v, [i])
                        piece = dsa.subview(ub, [found], [1], [1])
                        current = dsa.to_tensor(piece, writable=False)
                        dsa.to_buffer(current + addend, bind_buffer=piece)
                    target = tl.arange(0, IB)
                    tl.store(
                        output + c * IV + target,
                        dsa.to_tensor(ub, writable=False),
                        target < IV,
                    )


@triton.jit
def _write_chunked_slab(
    grad,
    indices,
    out,
    plane,
    depth,
    IV,
    OV,
    DEPTH_PLANE,
    IB: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Keep the destination slab in UB while streaming the pooled plane.
    slab = dsa.to_buffer(tl.full((IB,), 0, tl.float32), dsa.ascend.UB)
    lane = tl.arange(0, CHUNK)
    for first in range(0, OV, CHUNK):
        pos = first + lane
        raw = tl.load(indices + plane * OV + pos, pos < OV, other=-1)
        value = tl.load(grad + plane * OV + pos, pos < OV, other=0).to(tl.float32)
        relative = raw - depth * DEPTH_PLANE
        valid = (pos < OV) & (relative >= 0) & (relative < DEPTH_PLANE)
        lo = tl.min(tl.where(valid, relative, DEPTH_PLANE), 0)
        hi = tl.max(tl.where(valid, relative, -1), 0)
        if hi >= 0:
            if lo == hi:
                target = dsa.subview(slab, [lo], [1], [1])
                contribution = tl.sum(tl.where(valid, value, 0.0), 0)
                dsa.to_buffer(
                    dsa.to_tensor(target, writable=False) + contribution,
                    bind_buffer=target,
                )
            else:
                keys = tl.where(valid, relative, DEPTH_PLANE).to(tl.int32)
                selected = tl.where(valid, value, 0.0)
                for j in tl.range(CHUNK, loop_unroll_factor=4):
                    found = dsa.extract_element(keys, [j])
                    addend = dsa.extract_element(selected, [j])
                    target = dsa.subview(slab, [found], [1], [1])
                    dsa.to_buffer(
                        dsa.to_tensor(target, writable=False) + addend,
                        bind_buffer=target,
                    )
    x = tl.arange(0, IB)
    dst = out + plane * IV + depth * DEPTH_PLANE + x
    tl.store(dst, dsa.to_tensor(slab, writable=False), x < DEPTH_PLANE)


@libentry()
@triton.jit(do_not_specialize=["P", "IV", "OV", "DEPTH_PLANE", "PARTS"])
def _replace_chunked_slab(
    grad,
    indices,
    out,
    flags,
    P,
    IV,
    OV,
    DEPTH_PLANE,
    IB: tl.constexpr,
    CHUNK: tl.constexpr,
    PARTS,
    FB: tl.constexpr,
    GROUP: tl.constexpr,
):
    depth = tl.program_id(1)
    f = tl.arange(0, FB)
    if GROUP == 1:
        plane = tl.program_id(0)
        flagged = tl.load(flags + plane * PARTS + f, f < PARTS, other=0)
        if tl.max(flagged, 0) != 0:
            _write_chunked_slab(
                grad, indices, out, plane, depth, IV, OV, DEPTH_PLANE, IB, CHUNK
            )
    else:
        first = tl.program_id(0) * GROUP
        planes = first + tl.arange(0, GROUP)
        flagged = tl.load(
            flags + planes[:, None] * PARTS + f[None, :],
            (planes[:, None] < P) & (f[None, :] < PARTS),
            other=0,
        )
        per_plane = tl.max(flagged, 1)
        if tl.max(per_plane, 0) != 0:
            for slot in range(GROUP):
                if dsa.extract_element(per_plane, [slot]) != 0:
                    _write_chunked_slab(
                        grad,
                        indices,
                        out,
                        first + slot,
                        depth,
                        IV,
                        OV,
                        DEPTH_PLANE,
                        IB,
                        CHUNK,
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
        "CP",
        "STORAGE_CHANNELS",
    ]
)
def _pack_phase_keys(
    grad,
    index,
    packed_grad,
    packed_key,
    flags,
    P,
    CP,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    BC: tl.constexpr,
    BS: tl.constexpr,
    STORAGE_CHANNELS,
    DEPTH_STRIDE_ONE: tl.constexpr,
):
    output_volume = OD * OH * OW
    IV = ID * IH * IW
    PARTS = (output_volume + BS - 1) // BS
    part = tl.program_id(1)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    s = part * BS + tl.arange(0, BS)
    src = c[:, None] * output_volume + s[None, :]
    mask = (c[:, None] < P) & (s[None, :] < output_volume)
    val = tl.load(grad + src, mask, other=0)
    raw = tl.load(index + src, mask, other=-1)
    valid = mask & (raw >= 0) & (raw < IV)
    key = tl.where(valid, raw, 0).to(tl.int32)
    d = key // (IH * IW)
    remainder = key - d * IH * IW
    h = remainder // IW
    w = remainder - h * IW
    od = s // (OH * OW)
    rem = s - od * OH * OW
    oh = rem // OW
    ow = rem - oh * OW
    dd = d - (1 if DEPTH_STRIDE_ONE else 2) * od[None, :]
    dh = h - 2 * oh[None, :]
    dw = w - 2 * ow[None, :]
    inside_depth = ((dd >= 0) & (dd <= 1)) if DEPTH_STRIDE_ONE else tl.abs(dd) <= 1
    in_window = inside_depth & (tl.abs(dh) <= 1) & (tl.abs(dw) <= 1)
    code = tl.where(valid & in_window, 13 + 9 * dd + 3 * dh + dw, -1).to(tl.float16)
    # Each read tile is wholly within one packed channel block. Using
    # the scalar program index preserves affine, unit-stride lane writes.
    SUBTILES = STORAGE_CHANNELS // BC
    block = tl.program_id(0) // SUBTILES
    channel = tl.program_id(0) % SUBTILES * BC + tl.arange(0, BC)
    dest = (block * output_volume + s[:, None]) * STORAGE_CHANNELS + channel[None, :]
    pm = (s[:, None] < output_volume) & (c[None, :] < CP)
    tl.store(packed_grad + dest, tl.trans(val), pm)
    tl.store(packed_key + dest, tl.trans(code), pm)
    tl.store(
        flags + c * PARTS + part, tl.max((valid & ~in_window).to(tl.int32), 1), c < P
    )


@triton.jit
def _load_packed_row(
    grad,
    index,
    c,
    offset,
    d,
    h,
    live,
    P,
    OH,
    OW,
    BC: tl.constexpr,
    BW: tl.constexpr,
):
    width = tl.arange(0, BW * 2)
    addr = ((d * OH + h) * OW + width[:, None]) * BC + offset[None, :]
    mask = live & (h < OH) & (width[:, None] < OW) & (c[None, :] < P)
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


@libentry()
@triton.jit(do_not_specialize=["P", "ID", "IH", "IW", "OD", "OH", "OW"])
def _col2img_rolling_height(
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
    PAIRS: tl.constexpr,
    DEPTH_STRIDE_ONE: tl.constexpr = False,
    UB_INTERLEAVE: tl.constexpr = False,
):
    HEIGHT_TILES = (OH + PAIRS - 1) // PAIRS
    block = tl.program_id(0)
    c = block * BC + tl.arange(0, BC)
    offset = block * OD * OH * OW * BC + tl.arange(0, BC)
    d = tl.program_id(1) // HEIGHT_TILES
    start = tl.program_id(1) % HEIGHT_TILES * PAIRS
    if DEPTH_STRIDE_ONE:
        # Interior input depths receive from pooled depths d and d - 1.
        od = tl.minimum(d, OD - 1)
        neighbor = d - 1
        extra_depth = (d > 0) & (d < OD)
        code = (13 + 9 * (d - od)).to(tl.float16)
        neighbor_code = tl.full((), 22, tl.float16)
        neighbor_following_code = tl.full((), 16, tl.float16)
    else:
        od = d // 2
        neighbor = od + 1
        extra_depth = ((d & 1) != 0) & (neighbor < OD)
        code = (13 + 9 * (d & 1)).to(tl.float16)
        neighbor_code = code - 18.0
        neighbor_following_code = code - 24.0
    k0, v0 = _load_packed_row(
        grad, index, c, offset, od, start, True, P, OH, OW, BC, BW
    )
    k1, v1 = _load_packed_row(
        grad, index, c, offset, neighbor, start, extra_depth, P, OH, OW, BC, BW
    )
    # The next pair consumes the same pooled height row as its current row.
    if UB_INTERLEAVE:
        row_buffer = dsa.alloc(
            [2 * BW, BC], dtype=tl.float32, mem_addr_space=dsa.ascend.UB
        )
        even_width = dsa.subview(row_buffer, [0, 0], [BW, BC], [2, 1])
        odd_width = dsa.subview(row_buffer, [1, 0], [BW, BC], [2, 1])
    for i in range(0, PAIRS):
        h = start + i
        n0, u0 = _load_packed_row(
            grad, index, c, offset, od, h + 1, True, P, OH, OW, BC, BW
        )
        n1, u1 = _load_packed_row(
            grad, index, c, offset, neighbor, h + 1, extra_depth, P, OH, OW, BC, BW
        )
        a00, a01, a10, a11 = _row_terms(k0, v0, code, BW, BC, False)
        b00, b01, b10, b11 = _row_terms(k1, v1, neighbor_code, BW, BC, False)
        _, _, r10, r11 = _row_terms(n0, u0, code - 6.0, BW, BC, True)
        _, _, s10, s11 = _row_terms(n1, u1, neighbor_following_code, BW, BC, True)
        a00 += b00
        a01 += b01
        a10 += b10 + r10 + s10
        a11 += b11 + r11 + s11
        x = tl.arange(0, 2 * BW)
        dst = c[:, None] * (ID * IH * IW) + (d * IH + 2 * h) * IW + x[None, :]
        valid = (c[:, None] < P) & (x[None, :] < IW)
        if UB_INTERLEAVE:
            dsa.to_buffer(a00, bind_buffer=even_width)
            dsa.to_buffer(a01, bind_buffer=odd_width)
            even = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst, even, valid & (2 * h < IH))
            dsa.to_buffer(a10, bind_buffer=even_width)
            dsa.to_buffer(a11, bind_buffer=odd_width)
            odd = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        else:
            even = tl.reshape(tl.join(tl.trans(a00), tl.trans(a01)), (BC, 2 * BW))
            odd = tl.reshape(tl.join(tl.trans(a10), tl.trans(a11)), (BC, 2 * BW))
            tl.store(out + dst, even, valid & (2 * h < IH))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        k0, v0 = n0, u0
        k1, v1 = n1, u1


@triton.jit
def _roll_depth_tile(
    grad,
    index,
    out,
    d,
    start,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    BC: tl.constexpr,
    BW: tl.constexpr,
    PAIRS: tl.constexpr,
    UB_INTERLEAVE: tl.constexpr,
    COMPACT_STORE: tl.constexpr,
    EXTRA: tl.constexpr,
):
    block = tl.program_id(0)
    c = block * BC + tl.arange(0, BC)
    offset = block * OD * OH * OW * BC + tl.arange(0, BC)
    od = d // 2
    code = (13 + 9 * (d & 1)).to(tl.float16)
    k0, v0 = _load_packed_row(
        grad, index, c, offset, od, start, True, P, OH, OW, BC, BW
    )
    if EXTRA:
        k1, v1 = _load_packed_row(
            grad, index, c, offset, od + 1, start, True, P, OH, OW, BC, BW
        )
    if COMPACT_STORE:
        rows_ub = dsa.alloc(
            [4 * BW, BC], dtype=tl.float32, mem_addr_space=dsa.ascend.UB
        )
        even_row_even_col = dsa.subview(rows_ub, [0, 0], [BW, BC], [2, 1])
        even_row_odd_col = dsa.subview(rows_ub, [1, 0], [BW, BC], [2, 1])
        odd_row_even_col = dsa.subview(rows_ub, [IW, 0], [BW, BC], [2, 1])
        odd_row_odd_col = dsa.subview(rows_ub, [IW + 1, 0], [BW, BC], [2, 1])
    elif UB_INTERLEAVE:
        # Reuse one row for both height parities, writing width lanes in place.
        row_ub = dsa.alloc([2 * BW, BC], dtype=tl.float32, mem_addr_space=dsa.ascend.UB)
        even_width = dsa.subview(row_ub, [0, 0], [BW, BC], [2, 1])
        odd_width = dsa.subview(row_ub, [1, 0], [BW, BC], [2, 1])
    for i in range(0, PAIRS):
        h = start + i
        n0, u0 = _load_packed_row(
            grad, index, c, offset, od, h + 1, True, P, OH, OW, BC, BW
        )
        a00, a01, a10, a11 = _row_terms(k0, v0, code, BW, BC, False)
        _, _, r10, r11 = _row_terms(n0, u0, code - 6.0, BW, BC, True)
        if EXTRA:
            n1, u1 = _load_packed_row(
                grad, index, c, offset, od + 1, h + 1, True, P, OH, OW, BC, BW
            )
            b00, b01, b10, b11 = _row_terms(k1, v1, code - 18.0, BW, BC, False)
            _, _, s10, s11 = _row_terms(n1, u1, code - 24.0, BW, BC, True)
            a00 += b00
            a01 += b01
            a10 += b10 + r10 + s10
            a11 += b11 + r11 + s11
            k1, v1 = n1, u1
        else:
            a10 += r10
            a11 += r11
        x = tl.arange(0, 2 * BW)
        dst = c[:, None] * (ID * IH * IW) + (d * IH + 2 * h) * IW + x[None, :]
        valid = (c[:, None] < P) & (x[None, :] < IW)
        if COMPACT_STORE:
            # The odd row overwrites only the even row's padding lanes.
            dsa.to_buffer(a00, bind_buffer=even_row_even_col)
            dsa.to_buffer(a01, bind_buffer=even_row_odd_col)
            dsa.to_buffer(a10, bind_buffer=odd_row_even_col)
            dsa.to_buffer(a11, bind_buffer=odd_row_odd_col)
            position = tl.arange(0, 4 * BW)
            dst_pair = (
                c[:, None] * (ID * IH * IW) + (d * IH + 2 * h) * IW + position[None, :]
            )
            live = (c[:, None] < P) & (2 * h < IH) & (position[None, :] < 2 * IW)
            pair = tl.trans(dsa.to_tensor(rows_ub, writable=False))
            tl.store(out + dst_pair, pair, live)
        elif UB_INTERLEAVE:
            dsa.to_buffer(a00, bind_buffer=even_width)
            dsa.to_buffer(a01, bind_buffer=odd_width)
            even = tl.trans(dsa.to_tensor(row_ub, writable=False))
            tl.store(out + dst, even, valid & (2 * h < IH))
            dsa.to_buffer(a10, bind_buffer=even_width)
            dsa.to_buffer(a11, bind_buffer=odd_width)
            odd = tl.trans(dsa.to_tensor(row_ub, writable=False))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        else:
            even = tl.reshape(tl.join(tl.trans(a00), tl.trans(a01)), (BC, 2 * BW))
            odd = tl.reshape(tl.join(tl.trans(a10), tl.trans(a11)), (BC, 2 * BW))
            tl.store(out + dst, even, valid & (2 * h < IH))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        k0, v0 = n0, u0


@libentry()
@triton.jit(do_not_specialize=["P", "ID", "IH", "IW", "OD", "OH", "OW"])
def _col2img_rolling_hoisted(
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
    PAIRS: tl.constexpr,
    UB_INTERLEAVE: tl.constexpr = False,
    COMPACT_STORE: tl.constexpr = False,
):
    TILE_COUNT = (OH + PAIRS - 1) // PAIRS
    d = tl.program_id(1) // TILE_COUNT
    start = tl.program_id(1) % TILE_COUNT * PAIRS
    if ((d & 1) != 0) & (d // 2 + 1 < OD):
        _roll_depth_tile(
            grad,
            index,
            out,
            d,
            start,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            BC,
            BW,
            PAIRS,
            UB_INTERLEAVE,
            COMPACT_STORE,
            True,
        )
    else:
        _roll_depth_tile(
            grad,
            index,
            out,
            d,
            start,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            BC,
            BW,
            PAIRS,
            UB_INTERLEAVE,
            COMPACT_STORE,
            False,
        )


@triton.jit
def _store_height_pair(
    out,
    c,
    d,
    h,
    v00,
    v01,
    v10,
    v11,
    P,
    ID,
    IH,
    IW,
    BC: tl.constexpr,
    BW: tl.constexpr,
):
    even = tl.reshape(tl.join(tl.trans(v00), tl.trans(v01)), (BC, 2 * BW))
    odd = tl.reshape(tl.join(tl.trans(v10), tl.trans(v11)), (BC, 2 * BW))
    x = tl.arange(0, 2 * BW)
    dst = c[:, None] * (ID * IH * IW) + (d * IH + 2 * h) * IW + x[None, :]
    valid = (c[:, None] < P) & (x[None, :] < IW)
    tl.store(out + dst, even, valid & (2 * h < IH))
    tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))


@triton.jit
def _roll_depth_pair_tile(
    grad,
    index,
    out,
    od,
    start,
    P,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    BC: tl.constexpr,
    BW: tl.constexpr,
    PAIRS: tl.constexpr,
    UB_INTERLEAVE: tl.constexpr,
    EXTRA: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.arange(0, BC)
    c = block * BC + lane
    offset = block * OD * OH * OW * BC + lane
    k, v = _load_packed_row(grad, index, c, offset, od, start, True, P, OH, OW, BC, BW)
    if EXTRA:
        ks, vs = _load_packed_row(
            grad, index, c, offset, od + 1, start, True, P, OH, OW, BC, BW
        )
    if UB_INTERLEAVE:
        row_buffer = dsa.alloc(
            [2 * BW, BC], dtype=tl.float32, mem_addr_space=dsa.ascend.UB
        )
        even_width = dsa.subview(row_buffer, [0, 0], [BW, BC], [2, 1])
        odd_width = dsa.subview(row_buffer, [1, 0], [BW, BC], [2, 1])
    for i in range(PAIRS):
        h = start + i
        kn, vn = _load_packed_row(
            grad, index, c, offset, od, h + 1, True, P, OH, OW, BC, BW
        )
        # The even depth only uses the primary pooled depth.
        a00, a01, a10, a11 = _row_terms(
            k, v, tl.full((), 13, tl.float16), BW, BC, False
        )
        _, _, r10, r11 = _row_terms(kn, vn, tl.full((), 7, tl.float16), BW, BC, True)
        if UB_INTERLEAVE:
            x = tl.arange(0, 2 * BW)
            dst = (
                c[:, None] * (ID * IH * IW) + ((od * 2) * IH + 2 * h) * IW + x[None, :]
            )
            valid = (c[:, None] < P) & (x[None, :] < IW)
            dsa.to_buffer(a00, bind_buffer=even_width)
            dsa.to_buffer(a01, bind_buffer=odd_width)
            even = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst, even, valid & (2 * h < IH))
            dsa.to_buffer(a10 + r10, bind_buffer=even_width)
            dsa.to_buffer(a11 + r11, bind_buffer=odd_width)
            odd = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        else:
            _store_height_pair(
                out,
                c,
                od * 2,
                h,
                a00,
                a01,
                a10 + r10,
                a11 + r11,
                P,
                ID,
                IH,
                IW,
                BC,
                BW,
            )

        # Reuse those two rows for the odd depth, then add an adjacent depth.
        b00, b01, b10, b11 = _row_terms(
            k, v, tl.full((), 22, tl.float16), BW, BC, False
        )
        _, _, s10, s11 = _row_terms(kn, vn, tl.full((), 16, tl.float16), BW, BC, True)
        if EXTRA:
            kt, vt = _load_packed_row(
                grad, index, c, offset, od + 1, h + 1, True, P, OH, OW, BC, BW
            )
            e00, e01, e10, e11 = _row_terms(
                ks, vs, tl.full((), 4, tl.float16), BW, BC, False
            )
            _, _, t10, t11 = _row_terms(
                kt, vt, tl.full((), -2, tl.float16), BW, BC, True
            )
            b00 += e00
            b01 += e01
            b10 += e10 + s10 + t10
            b11 += e11 + s11 + t11
            ks, vs = kt, vt
        else:
            b10 += s10
            b11 += s11
        if UB_INTERLEAVE:
            x = tl.arange(0, 2 * BW)
            dst = (
                c[:, None] * (ID * IH * IW)
                + ((od * 2 + 1) * IH + 2 * h) * IW
                + x[None, :]
            )
            valid = (c[:, None] < P) & (x[None, :] < IW)
            dsa.to_buffer(b00, bind_buffer=even_width)
            dsa.to_buffer(b01, bind_buffer=odd_width)
            even = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst, even, valid & (2 * h < IH))
            dsa.to_buffer(b10, bind_buffer=even_width)
            dsa.to_buffer(b11, bind_buffer=odd_width)
            odd = tl.trans(dsa.to_tensor(row_buffer, writable=False))
            tl.store(out + dst + IW, odd, valid & (2 * h + 1 < IH))
        else:
            _store_height_pair(
                out,
                c,
                od * 2 + 1,
                h,
                b00,
                b01,
                b10,
                b11,
                P,
                ID,
                IH,
                IW,
                BC,
                BW,
            )
        k, v = kn, vn


@libentry()
@triton.jit(do_not_specialize=["P", "ID", "IH", "IW", "OD", "OH", "OW"])
def _col2img_rolling_depth_pair(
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
    PAIRS: tl.constexpr,
    UB_INTERLEAVE: tl.constexpr = False,
):
    TILES = (OH + PAIRS - 1) // PAIRS
    od = tl.program_id(1) // TILES
    start = tl.program_id(1) % TILES * PAIRS
    if od + 1 < OD:
        _roll_depth_pair_tile(
            grad,
            index,
            out,
            od,
            start,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            BC,
            BW,
            PAIRS,
            UB_INTERLEAVE,
            True,
        )
    else:
        _roll_depth_pair_tile(
            grad,
            index,
            out,
            od,
            start,
            P,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            BC,
            BW,
            PAIRS,
            UB_INTERLEAVE,
            False,
        )


def col2img_layout(planes, input_shape, output_shape, *, depth_stride_one):
    """Bound the rolling and exceptional-plane workspaces before launch."""
    depth, _, width = input_shape
    _, out_height, out_width = output_shape
    input_volume = math.prod(input_shape)
    output_volume = math.prod(output_shape)
    # The paired depth/height stores implement full two-cell groups.
    # The scalar scatter handles odd spatial tails until those stores are masked.
    if (
        width > 56
        or not output_volume
        or any(size % 2 for size in input_shape)
        or triton.next_power_of_2(out_width) > 32
    ):
        return None

    shallow = not depth_stride_one and depth <= 4 and input_volume <= 1024
    split_depth = input_volume > 8192
    channels = 16 if planes <= 32 else 64 if planes <= 1024 else 128
    if depth_stride_one and channels > 64:
        return None
    pack_channels = 32 if shallow and channels >= 32 else 16
    pack_spatial = 128 if shallow or (depth_stride_one and split_depth) else 256
    pairs = 2
    channel_tiles = triton.cdiv(planes, channels)
    pitch = channel_tiles * channels
    parts = triton.cdiv(output_volume, pack_spatial)
    # The rolling launch and the exceptional scatter/pack launches each
    # flatten to uint16 program counts. Use the largest plausible dimension.
    grid_bound = max(
        channel_tiles * depth * triton.cdiv(out_height, pairs),
        pitch // pack_channels * parts,
        triton.cdiv(planes * output_volume, 2048),
        planes * depth if split_depth else planes,
    )
    if grid_bound > 65535 or pitch * output_volume >= 2**24:
        return None
    return channels, pairs, split_depth, pack_channels, pack_spatial


def col2img_pool_grad(grad, indices, output, layout, *, depth_stride_one=False):
    in_dims = output.shape[-3:]
    out_dims = grad.shape[-3:]
    input_volume = math.prod(in_dims)
    output_volume = math.prod(out_dims)
    planes = grad.numel() // output_volume
    channels, pairs, split_depth, pack_channels, pack_spatial = layout
    shallow = not depth_stride_one and in_dims[0] <= 4 and input_volume <= 1024
    can_interleave = hasattr(dsa, "alloc")
    channel_pitch = triton.cdiv(planes, channels) * channels
    parts = triton.cdiv(output_volume, pack_spatial)

    index = indices
    if indices.dtype == torch.int64:
        index = torch.empty(indices.shape, dtype=torch.int32, device=indices.device)
        _narrow_words[(triton.cdiv(indices.numel(), 2048),)](
            indices, index, indices.numel(), input_volume, 2048
        )

    packed_shape = (output_volume, channel_pitch)
    packed_grad = torch.empty(packed_shape, device=grad.device, dtype=grad.dtype)
    packed_index = torch.empty(packed_shape, device=grad.device, dtype=torch.float16)
    outside = torch.empty((planes, parts), device=grad.device, dtype=torch.int32)
    _pack_phase_keys[(triton.cdiv(channel_pitch, pack_channels), parts)](
        grad,
        index,
        packed_grad,
        packed_index,
        outside,
        planes,
        channel_pitch,
        *in_dims,
        *out_dims,
        pack_channels,
        pack_spatial,
        channels,
        depth_stride_one,
    )
    depth_tiles = in_dims[0]
    depth_args = ()
    if depth_stride_one:
        rolling = _col2img_rolling_height
        depth_args = (True, hasattr(dsa, "alloc"))
    elif not shallow:
        rolling = _col2img_rolling_depth_pair
        depth_tiles = out_dims[0]
        depth_args = (hasattr(dsa, "alloc"),)
    else:
        rolling = _col2img_rolling_hoisted
        depth_args = (can_interleave, shallow and can_interleave)
    rolling[
        (
            triton.cdiv(planes, channels),
            depth_tiles * triton.cdiv(out_dims[1], pairs),
        )
    ](
        packed_grad,
        packed_index,
        output,
        planes,
        *in_dims,
        *out_dims,
        channels,
        triton.next_power_of_2(out_dims[-1]),
        pairs,
        *depth_args,
    )
    # The public ATen call also accepts legal indices outside the forward
    # window. Overwrite each flagged plane with its full scatter result.
    if split_depth:
        depth_plane = in_dims[1] * in_dims[2]
        group = 1 if depth_stride_one else 4
        _replace_chunked_slab[(triton.cdiv(planes, group), in_dims[0])](
            grad,
            index,
            output,
            outside,
            planes,
            input_volume,
            output_volume,
            depth_plane,
            triton.next_power_of_2(depth_plane + 1),
            1024,
            parts,
            triton.next_power_of_2(parts),
            group,
        )
    else:
        # Distribute contiguous runs of exceptional planes across programs.
        group, stripe = (64, 16) if shallow else (16, 0)
        _replace_outside_planes[(triton.cdiv(planes, group),)](
            grad,
            index,
            output,
            outside,
            planes,
            input_volume,
            output_volume,
            triton.next_power_of_2(input_volume + 1),
            triton.next_power_of_2(output_volume),
            parts,
            triton.next_power_of_2(parts),
            group,
            stripe,
        )
    return output
