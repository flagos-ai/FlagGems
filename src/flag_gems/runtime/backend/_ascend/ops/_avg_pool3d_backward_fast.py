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
    size: tl.constexpr,
    kernel: tl.constexpr,
    stride: tl.constexpr,
    pad: tl.constexpr,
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
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
):
    return (
        window_length(d, ID, 3, 2, 1, INCLUDE_PAD)
        * window_length(h, IH, 3, 2, 1, INCLUDE_PAD)
        * window_length(w, IW, 3, 2, 1, INCLUDE_PAD)
    )


@libentry()
@triton.jit
def _pack_grad(
    grad,
    packed,
    NC: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    PITCH: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    BC: tl.constexpr,
    BP: tl.constexpr,
):
    volume: tl.constexpr = OD * OH * OW
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    p = tl.program_id(1) * BP + tl.arange(0, BP)
    values = tl.load(
        grad + c[:, None] * volume + p[None, :],
        (c[:, None] < NC) & (p[None, :] < volume),
        other=0,
    )
    if NORMALIZE:
        divisor = _stride_two_divisor(
            p // (OH * OW), p // OW % OH, p % OW, ID, IH, IW, INCLUDE_PAD
        )
        values = values.to(tl.float32) / tl.maximum(divisor[None, :], 1)
    tl.store(
        packed + p[:, None] * PITCH + c[None, :], tl.trans(values), p[:, None] < volume
    )


@libentry()
@triton.jit
def _unpack_grad(
    packed,
    grad,
    NC: tl.constexpr,
    VOLUME: tl.constexpr,
    PITCH: tl.constexpr,
    BC: tl.constexpr,
    BP: tl.constexpr,
):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    p = tl.program_id(1) * BP + tl.arange(0, BP)
    values = tl.load(
        packed + p[:, None] * PITCH + c[None, :], p[:, None] < VOLUME, other=0
    )
    tl.store(
        grad + c[:, None] * VOLUME + p[None, :],
        tl.trans(values),
        (c[:, None] < NC) & (p[None, :] < VOLUME),
    )


@triton.jit
def _load_stride_two_row(
    grad,
    c,
    d,
    h,
    live,
    NC: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    PITCH: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
    SCALE: tl.constexpr,
    PACKED: tl.constexpr,
    BW: tl.constexpr,
):
    w = tl.arange(0, BW)
    if PACKED:
        w = w[:, None]
        offset = ((d * OH + h) * OW + w) * PITCH + c[None, :]
        step: tl.constexpr = PITCH
    else:
        w = w[None, :]
        offset = ((c[:, None] * OD + d) * OH + h) * OW + w
        live = live & (c[:, None] < NC)
        step: tl.constexpr = 1

    left = tl.load(grad + offset, live & (w < OW), other=0).to(tl.float32)
    right = tl.load(grad + offset + step, live & (w + 1 < OW), other=0).to(tl.float32)
    if not PACKED and SCALE is None:
        left /= tl.maximum(_stride_two_divisor(d, h, w, ID, IH, IW, INCLUDE_PAD), 1)
        right /= tl.maximum(
            _stride_two_divisor(d, h, w + 1, ID, IH, IW, INCLUDE_PAD), 1
        )
    elif SCALE != 1.0:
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
    NC: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    PITCH: tl.constexpr,
    PACKED: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
):
    w = tl.arange(0, 2 * BW)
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


@libentry()
@triton.jit
def _stride_two_rows(
    grad,
    out,
    NC: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    PITCH: tl.constexpr,
    INCLUDE_PAD: tl.constexpr,
    SCALE: tl.constexpr,
    PACKED: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
    ROW_PAIRS: tl.constexpr,
):
    height_tiles: tl.constexpr = tl.cdiv(tl.cdiv(IH, 2), ROW_PAIRS)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    tile = tl.program_id(1)
    d = tile // height_tiles
    first = (tile % height_tiles) * ROW_PAIRS
    a0, a1 = _load_stride_two_row(
        grad,
        c,
        d,
        first,
        True,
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
    )
    b0, b1 = _load_stride_two_row(
        grad,
        c,
        d + 1,
        first,
        d + 1 < OD,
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
    )
    for i in range(ROW_PAIRS):
        h = first + i
        a2, a3 = _load_stride_two_row(
            grad,
            c,
            d,
            h + 1,
            h + 1 < OH,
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
        )
        b2, b3 = _load_stride_two_row(
            grad,
            c,
            d + 1,
            h + 1,
            (d + 1 < OD) & (h + 1 < OH),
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
        )
        even_h, odd_h = h * 2 < IH, h * 2 + 1 < IH
        odd_d = d * 2 + 1 < ID
        _store_stride_two_row(
            out, c, d * 2, h * 2, a0, a1, even_h, NC, ID, IH, IW, PITCH, PACKED, BC, BW
        )
        _store_stride_two_row(
            out,
            c,
            d * 2,
            h * 2 + 1,
            a0 + a2,
            a1 + a3,
            odd_h,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
        )
        _store_stride_two_row(
            out,
            c,
            d * 2 + 1,
            h * 2,
            a0 + b0,
            a1 + b1,
            even_h & odd_d,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
        )
        _store_stride_two_row(
            out,
            c,
            d * 2 + 1,
            h * 2 + 1,
            (a0 + a2) + (b0 + b2),
            (a1 + a3) + (b1 + b3),
            odd_h & odd_d,
            NC,
            ID,
            IH,
            IW,
            PITCH,
            PACKED,
            BC,
            BW,
        )
        a0, a1 = a2, a3
        b0, b1 = b2, b3


@triton.jit
def _load_stride_one_row(
    grad,
    c,
    d,
    h,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    PITCH: tl.constexpr,
    SCALE: tl.constexpr,
    BW: tl.constexpr,
    BC: tl.constexpr,
):
    w = tl.arange(0, BW)
    accum = tl.full((BW, BC), 0.0, tl.float32)
    if (d >= 0) & (d < OD) & (h >= 0) & (h < OH):
        off = ((d * OH + h) * OW + w[:, None]) * PITCH + c[None, :]
        a = tl.load(grad + off - PITCH, (w[:, None] > 0) & (w[:, None] <= OW), other=0)
        b = tl.load(grad + off, w[:, None] < OW, other=0)
        accum = a.to(tl.float32) * SCALE + b.to(tl.float32) * SCALE
    return accum


@libentry()
@triton.jit
def _stride_one_rows(
    grad,
    expanded,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    PITCH: tl.constexpr,
    SCALE: tl.constexpr,
    BC: tl.constexpr,
    BW: tl.constexpr,
    ROWS: tl.constexpr,
):
    ht: tl.constexpr = tl.cdiv(IH, ROWS)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    tile = tl.program_id(1)
    d = tile // ht
    first = (tile % ht) * ROWS
    above = _load_stride_one_row(
        grad, c, d - 1, first - 1, OD, OH, OW, PITCH, SCALE, BW, BC
    )
    above += _load_stride_one_row(
        grad, c, d, first - 1, OD, OH, OW, PITCH, SCALE, BW, BC
    )
    w = tl.arange(0, BW)
    for i in range(ROWS):
        h = first + i
        row = _load_stride_one_row(grad, c, d - 1, h, OD, OH, OW, PITCH, SCALE, BW, BC)
        row += _load_stride_one_row(grad, c, d, h, OD, OH, OW, PITCH, SCALE, BW, BC)
        off = ((d * IH + h) * IW + w[:, None]) * PITCH + c[None, :]
        tl.store(expanded + off, above + row, (h < IH) & (w[:, None] < IW))
        above = row


def launch_fast_backward(grad, out, kernel, stride, pad, count_include_pad, scale):
    """Launch a row kernel for the common overlapping pools on dense tensors."""
    if grad.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    stride_two = (kernel, stride, pad) == ((3, 3, 3), (2, 2, 2), (1, 1, 1))
    stride_one = (kernel, stride, pad) == ((2, 2, 2), (1, 1, 1), (0, 0, 0))
    if not stride_two and not stride_one:
        return False

    spatial, pooled = out.shape[-3:], grad.shape[-3:]
    depth, height, width = spatial
    _, pooled_height, pooled_width = pooled
    nc = out.shape[0] * out.shape[1]
    if stride_two and nc <= 32 and pooled_width <= 32:
        cblock, pairs = 16, 2
        grid = (
            triton.cdiv(nc, cblock),
            triton.cdiv(depth, 2) * triton.cdiv(height, 2 * pairs),
        )
        if max(grid) <= 65535:
            _stride_two_rows[grid](
                grad,
                out,
                nc,
                *spatial,
                *pooled,
                nc,
                count_include_pad,
                scale,
                False,
                cblock,
                triton.next_power_of_2(pooled_width),
                pairs,
            )
            return True
    if stride_two and (dsa is None or not hasattr(dsa, "alloc") or pooled_width > 16):
        return False
    if stride_one and (scale is None or width > 64):
        return False

    rows = 2
    if stride_two and pooled_height <= 4 and pooled_width <= 4 and nc >= 1024:
        # A shallow tile can retain more channels and roll over the whole height.
        cblock, rows = 256, 4
    elif stride_one and width > 16:
        cblock = 64 if width <= 32 else 32
    else:
        cblock = 128
    cb = triton.cdiv(nc, cblock)
    pitch = cb * cblock
    io_cblock = min(128, cblock)
    io_cb = pitch // io_cblock
    volume, pooled_volume = math.prod(spatial), math.prod(pooled)
    pack_block = min(128, triton.next_power_of_2(pooled_volume))
    if max(volume, pooled_volume) * pitch >= 2**31:
        return False
    if stride_two:
        row_grid = (cb, triton.cdiv(depth, 2) * triton.cdiv(height, 2 * rows))
    else:
        row_grid = (cb, depth * triton.cdiv(height, rows))
    if (
        max(*row_grid, triton.cdiv(volume, 128), triton.cdiv(pooled_volume, pack_block))
        > 65535
    ):
        return False

    normalized = scale is None
    packed = torch.empty(
        (pooled_volume, pitch),
        dtype=torch.float32 if normalized else grad.dtype,
        device=grad.device,
    )
    expanded = torch.empty((volume, pitch), dtype=out.dtype, device=out.device)
    _pack_grad[(io_cb, triton.cdiv(pooled_volume, pack_block))](
        grad,
        packed,
        nc,
        *pooled,
        *spatial,
        pitch,
        count_include_pad,
        normalized,
        io_cblock,
        pack_block,
    )
    if stride_two:
        _stride_two_rows[row_grid](
            packed,
            expanded,
            nc,
            *spatial,
            *pooled,
            pitch,
            count_include_pad,
            1.0 if normalized else scale,
            True,
            cblock,
            triton.next_power_of_2(pooled_width),
            rows,
        )
    else:
        _stride_one_rows[row_grid](
            packed,
            expanded,
            *spatial,
            *pooled,
            pitch,
            scale,
            cblock,
            triton.next_power_of_2(width),
            rows,
        )
    _unpack_grad[(io_cb, triton.cdiv(volume, 128))](
        expanded, out, nc, volume, pitch, io_cblock, 128
    )
    return True
