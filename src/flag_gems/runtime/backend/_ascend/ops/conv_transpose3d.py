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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.device_info import get_device_properties

from ._conv_transpose3d_affine import _pack_operands, _phase_dot

logger = logging.getLogger(__name__)
_MAX_GRID = 65535
_MAX_WORKSPACE_BYTES = 64 << 20


@triton.jit
def _fold_row(
    z, channel, kd, pad, count, po, last_rows, FOLD: tl.constexpr, WINDOW: tl.constexpr
):
    if WINDOW:
        step = FOLD + 1 - kd
        tail = z - (FOLD - pad)
        # The final window owns the remaining padded outputs as well.
        bank = tl.minimum(1 + tl.maximum(tail, 0) // step, count - 1)
        slot = tl.where(tail < 0, z, tail - (bank - 1) * step)
        bank = tl.where(tail < 0, 0, bank)
    else:
        bank, slot = z // FOLD, z % FOLD
    rows = tl.where(bank == count - 1, last_rows, FOLD)
    return bank * po * FOLD + channel * rows + slot


@libentry()
@triton.jit(
    do_not_specialize=[
        "TILES",
        "ID",
        "IH",
        "IW",
        "VOLUME",
        "OUTPUT_PLANE",
        "SPATIAL_TILES",
        "OH",
        "OW",
        "KD",
        "KH",
        "KW",
        "SD",
        "SH",
        "SW",
        "PD",
        "PH",
        "PW",
        "DD",
        "DH",
        "DW",
        "CIN",
        "COUT",
        "GROUPS",
        "XN",
        "XC",
        "XD",
        "XH",
        "XW",
        "WI",
        "WO",
        "WD",
        "WH",
        "WW",
        "BIAS_STRIDE",
        "PHASES",
        "PO",
        "Q",
        "LAST_ROWS",
        "WP",
        "DP",
        "FLAG_COUNT",
        "OD",
    ]
)
def _store_output(
    X,
    W,
    Bias,
    Raw,
    Flags,
    Y,
    TILES,
    ID,
    IH,
    IW,
    VOLUME,
    OUTPUT_PLANE,
    SPATIAL_TILES,
    OH,
    OW,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    DD,
    DH,
    DW,
    CIN,
    COUT,
    GROUPS,
    XN,
    XC,
    XD,
    XH,
    XW,
    WI,
    WO,
    WD,
    WH,
    WW,
    BIAS_STRIDE,
    PHASES,
    PO,
    Q,
    LAST_ROWS,
    WP,
    DP,
    FLAG_COUNT,
    OD,
    FOLD: tl.constexpr,
    MERGED: tl.constexpr,
    DIRECT: tl.constexpr,
    POINTWISE: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    WINDOW: tl.constexpr,
    STREAM: tl.constexpr,
    FULL_ROWS: tl.constexpr,
    CROP: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    FLAG_BLOCK: tl.constexpr = 1024 if FOLD > 1 else 256
    taps = KD * KH * KW
    if POINTWISE:
        # With one spatial tap and no resampling each channel contributes
        # a contiguous span. Keep the same grid-stride traversal at any size.
        for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
            channel = tile // SPATIAL_TILES
            image = channel // COUT
            pos = (tile % SPATIAL_TILES).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
            valid = pos < VOLUME
            acc = tl.zeros((BLOCK_P,), tl.float32)
            for ic in range(CIN):
                c = image.to(tl.int64) * CIN + ic
                x = tl.load(X + c * VOLUME + pos, valid, 0)
                weight = tl.load(
                    W
                    + ((image % GROUPS).to(tl.int64) * CIN + ic) * COUT
                    + channel % COUT
                )
                acc += x.to(tl.float32) * weight.to(tl.float32)
            if HAS_BIAS:
                acc += tl.load(
                    Bias + (channel % (COUT * GROUPS)).to(tl.int64) * BIAS_STRIDE
                ).to(tl.float32)
            tl.store(Y + channel.to(tl.int64) * VOLUME + pos, acc, valid)
    elif FULL_ROWS:
        # Use four contiguous reads at the true input pitch. A guard
        # tile after Raw protects unused lanes of the last strip.
        lane = tl.arange(0, 1024)
        r = tl.floor((lane.to(tl.float32) + 0.25) / OW).to(tl.int32)
        c = lane - r * OW
        per_strip = 256 // WP
        strip_size = 2 * per_strip * OW
        strips = tl.cdiv(OH, 2 * per_strip)
        parity = ((r & 1) * 2 + (c & 1)) * 256
        slot = tl.where(lane < strip_size, (r >> 1) * WP + (c >> 1), 0)
        for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
            plane = tile // strips
            z = plane % OD
            channel = plane // OD
            strip = tile % strips
            first = z // SD * DP + strip * per_strip * WP
            base = ((channel // COUT * PHASES + z % SD * 4) * PO + channel % COUT) * Q
            origin = Raw + base + first
            indices = tl.arange(0, 4)[:, None] * (PO * Q) + tl.arange(0, 256)[None, :]
            data = tl.load(origin + indices)
            values = tl.gather(
                data.reshape((1024,)).to(tl.float32), parity + slot, axis=0
            )
            if HAS_BIAS:
                values = values.to(tl.float32) + tl.load(
                    Bias + channel % (COUT * GROUPS) * BIAS_STRIDE
                ).to(tl.float32)
            offset = strip * strip_size + lane
            valid = (offset < OUTPUT_PLANE) & (lane < strip_size)
            tl.store(Y + plane * OUTPUT_PLANE + offset, values, valid)
    elif INTERLEAVE:
        # A wide phase row spans multiple strips. Read both horizontal
        # phases together and mask the tail of the interleaved output.
        col = tl.arange(0, 256)
        blocks = tl.cdiv(WP, 256)
        for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
            block = tile % blocks
            row = tile // blocks % OH
            plane = tile // blocks // OH
            z = plane % OD
            channel = plane // OD
            base = (
                (channel // COUT * PHASES + z % SD * 4 + 2 * (row % 2)) * PO
                + channel % COUT
            ) * Q
            offset = z // SD * DP + row // 2 * WP + block * 256
            even = tl.load(Raw + base + offset + col)
            odd = tl.load(Raw + base + offset + PO * Q + col)
            values = tl.interleave(even, odd)
            if HAS_BIAS:
                values = values.to(tl.float32) + tl.load(
                    Bias + channel % (COUT * GROUPS) * BIAS_STRIDE
                ).to(tl.float32)
            lane = block * 512 + tl.arange(0, 512)
            tl.store(Y + (plane * OH + row) * OW + lane, values, lane < OW)
    else:
        # A synthetic zero times infinity must not pollute the convolution.
        # Only exceptional operands require a second pass over valid terms.
        if MERGED:
            bad = 0
            for part in range(tl.cdiv(FLAG_COUNT, FLAG_BLOCK)):
                idx = part * FLAG_BLOCK + tl.arange(0, FLAG_BLOCK)
                bad = tl.maximum(
                    bad, tl.max(tl.load(Flags + idx, idx < FLAG_COUNT, 0), 0)
                )
            if FOLD > 1 and not CROP:
                # In a wide plane each output window gathers at most
                # 1024 valid elements from a 2048-element raw window.
                lane = tl.arange(0, 1024)
                ext = tl.arange(0, 2048)
                blocks = tl.cdiv(OUTPUT_PLANE, 1024)
                planes = OD * (TILES // SPATIAL_TILES)
                if bad == 0:
                    for task in range(
                        tl.program_id(0), planes * blocks, tl.num_programs(0)
                    ):
                        plane = task // blocks
                        first = task % blocks * 1024
                        offset = first + lane
                        row = tl.floor(
                            ((lane + first % OW).to(tl.float32) + 0.25) / OW
                        ).to(tl.int32)
                        begin = first + (first // OW) * (WP - OW)
                        local = tl.where(
                            offset < OUTPUT_PLANE, row * (WP - OW) + lane, 0
                        )
                        ch = plane // OD
                        z = plane % OD
                        line = _fold_row(
                            z, ch % COUT, KD, PD, PHASES, PO, LAST_ROWS, FOLD, WINDOW
                        )
                        src = Raw + (ch // COUT * PHASES * PO * FOLD + line) * Q
                        data = tl.load(src + begin + ext, ext + begin < Q, 0)
                        value = tl.gather(data, local, axis=0)
                        if HAS_BIAS:
                            value = value.to(tl.float32) + tl.load(
                                Bias + ch % (COUT * GROUPS) * BIAS_STRIDE
                            ).to(tl.float32)
                        tl.store(
                            Y + plane * OUTPUT_PLANE + offset,
                            value,
                            offset < OUTPUT_PLANE,
                        )
            elif FOLD > 1:
                lane = tl.arange(0, BLOCK_OUT)
                row = tl.floor((lane.to(tl.float32) + 0.25) / OW).to(tl.int32)
                positions = tl.where(lane < OUTPUT_PLANE, row * (WP - OW) + lane, 0)
                planes = OD * (TILES // SPATIAL_TILES)
                if bad == 0:
                    for issued in range(tl.program_id(0), planes, tl.num_programs(0)):
                        if STREAM:
                            # Consume overlapping raw strips of neighbouring
                            # images together while they are resident in L2.
                            images = TILES // SPATIAL_TILES // COUT
                            plane = (issued % images) * COUT * OD + issued // images
                        else:
                            plane = issued
                        ch = plane // OD
                        line = _fold_row(
                            plane % OD,
                            ch % COUT,
                            KD,
                            PD,
                            PHASES,
                            PO,
                            LAST_ROWS,
                            FOLD,
                            WINDOW,
                        )
                        if STREAM:
                            # Consecutive images occupy neighboring column ranges.
                            src = Raw + line * Q + (ch // COUT) * DP
                        elif (COUT == PO) & (OD == FOLD) & (PHASES == 1):
                            src = Raw + plane * Q
                        else:
                            src = Raw + (ch // COUT * PHASES * PO * FOLD + line) * Q
                        ext = tl.arange(0, 2048)
                        strip = tl.load(src + ext)
                        value = tl.gather(strip, positions, axis=0)
                        if HAS_BIAS:
                            value = value.to(tl.float32) + tl.load(
                                Bias + ch % (COUT * GROUPS) * BIAS_STRIDE
                            ).to(tl.float32)
                        dst = Y + plane * OUTPUT_PLANE + lane
                        if OUTPUT_PLANE % BLOCK_OUT == 0:
                            tl.store(dst, value)
                        else:
                            tl.store(dst, value, lane < OUTPUT_PLANE)
            elif CROP:
                lane = tl.arange(0, 4096)
                z = tl.floor((lane.to(tl.float32) + 0.25) / OUTPUT_PLANE).to(tl.int32)
                row = tl.floor(
                    ((lane - z * OUTPUT_PLANE).to(tl.float32) + 0.25) / OW
                ).to(tl.int32)
                orig = z * DP + row * (WP - OW) + lane - z * OUTPUT_PLANE
                span = 4096 // DP
                chunks = tl.cdiv(OD, span)
                local = tl.where(lane < span * OUTPUT_PLANE, orig, 0)
                if bad == 0:
                    for piece in range(
                        tl.program_id(0),
                        chunks * (TILES // SPATIAL_TILES),
                        tl.num_programs(0),
                    ):
                        ch = piece // chunks
                        first = piece % chunks * span
                        src = Raw + (ch // COUT * PO + ch % COUT) * Q
                        index = first * DP + lane
                        raw = tl.load(src + index, index < Q, 0)
                        value = tl.gather(raw.to(tl.float32), local, axis=0)
                        if HAS_BIAS:
                            value += tl.load(
                                Bias + ch % (COUT * GROUPS) * BIAS_STRIDE
                            ).to(tl.float32)
                        dest = Y + ch * VOLUME + first * OUTPUT_PLANE
                        tl.store(
                            dest + lane,
                            value,
                            lane < tl.minimum(span, OD - first) * OUTPUT_PLANE,
                        )
            elif not DIRECT:
                for rect in range(
                    tl.program_id(0),
                    OD * (TILES // SPATIAL_TILES) * tl.cdiv(OH, 16) * tl.cdiv(OW, 32),
                    tl.num_programs(0),
                ):
                    cols = tl.cdiv(OW, 32)
                    rows = tl.cdiv(OH, 16)
                    col = rect % cols * 32
                    row = rect // cols % rows * 16
                    plane = rect // (cols * rows)
                    ch = plane // OD
                    src = Raw + (ch // COUT * PO + ch % COUT) * Q + plane % OD * DP
                    block = tl.make_block_ptr(
                        src, (OH, OW), (WP, 1), (row, col), (16, 32), (1, 0)
                    )
                    value = tl.load(block, boundary_check=(0, 1), padding_option="zero")
                    if HAS_BIAS:
                        value = value.to(tl.float32) + tl.load(
                            Bias + ch % (COUT * GROUPS) * BIAS_STRIDE
                        ).to(tl.float32)
                    dest = tl.make_block_ptr(
                        Y + plane * OUTPUT_PLANE,
                        (OH, OW),
                        (OW, 1),
                        (row, col),
                        (16, 32),
                        (1, 0),
                    )
                    if bad == 0:
                        tl.store(
                            dest, value.to(Y.dtype.element_ty), boundary_check=(0, 1)
                        )
        else:
            bad = 1
        if bad != 0:
            for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
                channel = tile // SPATIAL_TILES
                group = channel // COUT % GROUPS
                batch = channel // (COUT * GROUPS)
                oc = channel % COUT
                spatial_tile = tile % SPATIAL_TILES
                if WIDE_INDEX:
                    spatial_tile = spatial_tile.to(tl.int64)
                pos = spatial_tile * BLOCK_P + tl.arange(0, BLOCK_P)
                inside = pos < VOLUME
                od = pos // OUTPUT_PLANE
                oh = pos // OW % OH
                ow = pos % OW
                acc = tl.zeros((BLOCK_P,), tl.float32)
                for chunk in range(tl.cdiv(CIN * taps, BLOCK_K)):
                    k = chunk * BLOCK_K + tl.arange(0, BLOCK_K)
                    ic = k // taps
                    kd = k // (KH * KW) % KD
                    kh = k // KW % KH
                    kw = k % KW
                    zd = od[None, :] + PD - kd[:, None] * DD
                    zh = oh[None, :] + PH - kh[:, None] * DH
                    zw = ow[None, :] + PW - kw[:, None] * DW
                    d, h, w = zd // SD, zh // SH, zw // SW
                    valid = (
                        (ic < CIN)[:, None]
                        & inside[None, :]
                        & (d >= 0)
                        & (d < ID)
                        & (h >= 0)
                        & (h < IH)
                        & (w >= 0)
                        & (w < IW)
                        & (zd % SD == 0)
                        & (zh % SH == 0)
                        & (zw % SW == 0)
                    )
                    c = group.to(tl.int64) * CIN + ic
                    x_base = batch.to(tl.int64) * XN + c * XC
                    x_offset = (
                        x_base[:, None]
                        + d.to(tl.int64) * XD
                        + h.to(tl.int64) * XH
                        + w.to(tl.int64) * XW
                    )
                    w_offset = (
                        c * WI + oc.to(tl.int64) * WO + kd * WD + kh * WH + kw * WW
                    )
                    if WIDE_INDEX:
                        x_offset = tl.where(valid, x_offset, 0)
                        w_offset = tl.where(ic < CIN, w_offset, 0)
                    x = tl.load(X + x_offset, valid, 0)
                    f = tl.load(W + w_offset, ic < CIN, 0)
                    product = x.to(tl.float32) * f[:, None].to(tl.float32)
                    acc += tl.sum(tl.where(valid, product, 0.0), 0)
                if HAS_BIAS:
                    bias = tl.load(
                        Bias + (channel % (COUT * GROUPS)).to(tl.int64) * BIAS_STRIDE
                    )
                    acc += bias.to(tl.float32)
                output_offset = channel.to(tl.int64) * VOLUME + pos
                if WIDE_INDEX:
                    output_offset = tl.where(inside, output_offset, 0)
                tl.store(Y + output_offset, acc, inside)


def _axis_halo(length, out, kernel, stride, pad):
    phases = min(out, stride)
    # A residue visits taps beginning at (residue + pad) % stride.
    # Within that residue, each higher tap shifts the source by one input element.
    lo = 0
    stop = length
    # A phase whose first tap lies outside the filter contributes nothing.
    for index in range(min(phases, kernel)):
        residue = index if phases <= kernel else (index - pad) % stride
        if residue >= phases:
            continue
        first = (residue + pad) % stride
        if first < kernel:
            shift = (residue + pad - first) // stride
            lo = max(lo, (kernel - 1 - first) // stride - shift)
            stop = max(stop, (out - 1 - residue) // stride + shift + 1)
    return phases, lo, stop + lo


def _launch_grid(tiles, cube=False):
    if tiles <= _MAX_GRID:
        return (tiles,)
    properties = get_device_properties()
    workers = properties.cube_core_num if cube else properties.vector_core_num
    return (min(tiles, workers),)


def _spatial_triple(value):
    if not isinstance(value, (tuple, list)):
        return (value,) * 3
    if len(value) == 1:
        return tuple(value) * 3
    if len(value) != 3:
        raise RuntimeError("Expected a single integer or three spatial parameters")
    return tuple(value)


def conv_transpose3d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    """Compute grouped 3D transposed convolution on Ascend.

    Accepts CDHW or NCDHW input, weights of shape (Cin, Cout/groups,
    kD, kH, kW), and optional per-output-channel bias. Spatial parameters
    may be scalars or triples. Returns a fresh contiguous tensor with the
    input dtype, device and rank.
    """
    logger.debug("GEMS_ASCEND CONV_TRANSPOSE3D")
    if input.ndim not in (4, 5) or weight.ndim != 5:
        raise RuntimeError("Expected 4D or 5D input and 5D weight")
    if input.dtype != weight.dtype or input.device != weight.device:
        raise RuntimeError("Input and weight must have the same dtype and device")

    stride = _spatial_triple(stride)
    padding = _spatial_triple(padding)
    output_padding = _spatial_triple(output_padding)
    dilation = _spatial_triple(dilation)
    if min(*stride, *dilation) <= 0 or min(*padding, *output_padding) < 0:
        raise RuntimeError("Invalid stride, padding, output_padding or dilation")
    if any(op >= s and op >= d for op, s, d in zip(output_padding, stride, dilation)):
        raise RuntimeError("Output padding must be smaller than stride or dilation")

    batched = input.ndim == 5
    batch = input.shape[0] if batched else 1
    input_channels, *input_shape = input.shape[-4:]
    w_channels, c_out, *kernel_shape = weight.shape
    if groups <= 0 or w_channels != input_channels or w_channels % groups:
        raise RuntimeError("Invalid input channels, weight channels or groups")
    if min(input_channels, c_out, *input_shape, *kernel_shape) <= 0:
        raise RuntimeError("Expected positive channel and spatial dimensions")
    out_channels = groups * c_out
    if bias is not None and (
        bias.shape != (out_channels,)
        or bias.dtype != input.dtype
        or bias.device != input.device
    ):
        raise RuntimeError("Bias must match the output channels, dtype and device")
    output_shape = tuple(
        (i - 1) * s - 2 * p + d * (k - 1) + op + 1
        for i, k, s, p, op, d in zip(
            input_shape, kernel_shape, stride, padding, output_padding, dilation
        )
    )
    if min(output_shape) <= 0:
        raise RuntimeError("Calculated output size is too small")

    shape = (
        (batch, out_channels, *output_shape)
        if batched
        else (out_channels, *output_shape)
    )
    output = torch.empty(shape, device=input.device, dtype=input.dtype)
    if not batch:
        return output

    cin = input_channels // groups
    batch_groups = batch * groups
    input_strides = input.stride() if batched else (0, *input.stride())

    volume = math.prod(output_shape)
    od, oh, ow = output_shape
    depth, height, width = input_shape
    taps = math.prod(kernel_shape)
    axes = [
        _axis_halo(i, o, k, s, p)
        for i, o, k, s, p in zip(
            input_shape, output_shape, kernel_shape, stride, padding
        )
    ]
    phases, low, padded = zip(*axes)
    count = math.prod(phases)
    # Cube channel tiles, in elements.
    pc = triton.cdiv(cin, 16) * 16
    po = triton.cdiv(c_out, 16) * 16
    # In the compact layout the right halo wraps to the zero prefix of
    # the next row. A final zero tail also covers the padded Cube tile.
    merged = stride == (1, 1, 1)
    compact = merged and not any(padding) and bias is None
    paired = (
        phases[1:] == (2, 2)
        and stride[1:] == (2, 2)
        and tuple(input_shape) == padded
        and all(
            triton.cdiv(o, s) <= i for o, s, i in zip(output_shape, stride, input_shape)
        )
    )
    hp, wp = output_shape[1:] if compact else padded[1:]
    strips = paired and wp <= 256
    if paired:
        pc = triton.cdiv(cin, 32) * 32
    dp = hp * wp
    start = low[0] * dp + low[1] * wp + low[2]
    shift = start + padding[0] * dp + padding[1] * wp + padding[2]
    bm = 32 if po % 32 == 0 else 16
    zp = triton.cdiv(depth * cin, 64) * 4
    # Compare the cost of expanding and reading the filter to the
    # output and the input traffic over which its cost can be shared.
    # The first input is always packed, even without filter reuse.
    filter_width = zp * 16 * kernel_shape[1] * kernel_shape[2]
    filter_traffic = 2 * filter_width * triton.cdiv(od, 8) * 8
    wide_slab = (
        merged
        and not compact
        and input.dtype == torch.float16
        and bm == 16
        and cin <= 16
        and dp <= 4096
        and volume > 4096
        and filter_traffic > batch * volume + (batch - 1) * depth * height * width
    )
    # Amortize tap addressing across larger output tiles. Bound the
    # reduction panel to 32 KiB and the accumulator to 16K elements.
    bn = 256
    if merged and dp <= 65536:
        if compact and volume > 4096:
            bn = min(32768 // (16 * input.element_size()), 16384 // bm)
        elif wide_slab:
            bn = 1024
        elif not compact and volume > 2048:
            bn = 512
    bk = 64 if merged else 32
    qd, qh, qw = (triton.cdiv(o, s) for o, s in zip(output_shape, stride))
    q = triton.cdiv((qd - 1) * dp + (qh - 1) * wp + qw, bn) * bn
    if paired:
        q = triton.cdiv(qd * dp, bn) * bn
        reach = [(s - 1 + p) // s for s, p in zip(stride, padding)]
        shift = reach[0] * dp + reach[1] * wp + reach[2]
    sp = (
        max(q + shift, start + (depth - 1) * dp + (height - 1) * wp + width)
        if merged
        else max(q + shift, depth * dp)
    )
    sp = triton.cdiv(sp, 32) * 32
    # Gather consecutive positions, including halo, in vector tiles.
    # Compute tile-relative coordinates for planes with a 16-bit pitch range.
    slab = merged and dp <= 65536
    if slab:
        bk = 16
    alignment = bk // math.gcd(pc, bk)
    rt = triton.cdiv(taps, alignment) * alignment
    # Flatten input channels and depth into runs of 64. ZP counts
    # 16-element rows, so ZP * PC is the padded reduction width.
    # Avoid expanding both channel axes of a small grouped filter
    # when a whole output plane already fits the vector crop.
    fold = 1
    kd, kh, kw = kernel_shape
    window = False
    # One row's right padding also serves as the next row's left
    # padding. The final image still needs its own guard.
    pitch = width + kw - 1 - padding[2]
    plane = triton.cdiv((oh - 1) * pitch + ow, 256) * 256
    if (
        merged
        and not compact
        and input.dtype == torch.float16
        and cin <= 16
        and not wide_slab
        and (cin >= 16 or c_out >= 16 or dp > 4096)
        and taps <= 64
        and kh * kw <= 32
        and all(p < k for p, k in zip(padding, kernel_shape))
        and oh * ow >= 256
        and (plane <= 2048 or (2 * pitch <= 3 * ow and pitch <= 2048))
        # Keep each folded filter tile (128 rows, FP16) within 1 MiB.
        and triton.cdiv(zp, 8) * 8 * kh * kw <= 256
        and dilation == (1, 1, 1)
    ):
        slab = False
        fold = 8
        # A full reduction block avoids a second partial K transfer.
        if zp > 8:
            zp = triton.cdiv(zp, 8) * 8
        bm, bn, bk = 128, 256, 128 if zp % 8 == 0 else 64
        # Require a complete channel panel and less than half a
        # window of overlap between consecutive depth intervals.
        window = depth > fold and 8 * depth <= 256 and kd <= fold // 2 and cin > 8
        if window:
            count = 1 + triton.cdiv(depth - fold, fold + 1 - kd)
            zp = 8
        else:
            count = triton.cdiv(od, fold)
        rt = zp * kh * kw
        wp = pitch
        start = (kh - 1 - padding[1]) * wp + kw - 1 - padding[2]
        q = plane
        sp = (
            triton.cdiv(
                max(q + (kh - 1) * wp + kw - 1, start + (height - 1) * wp + width), 32
            )
            * 32
        )
    # Within each reduction panel, consecutive images can share
    # a zero border and one Cube tail. Keep every valid tap of each image
    # clear of the next image, including asymmetric padding.
    stream = fold > 1 and groups == 1 and q <= 2048
    last_rows = fold
    if fold > 1 and count > 1:
        # A final bank with at most half its rows live can use a
        # half-height Cube tile without specializing on the depth.
        begin = (
            (count - 2) * (fold + 1 - kd) + fold - padding[0]
            if window
            else (count - 1) * fold
        )
        if od - begin <= fold // 2:
            last_rows = fold // 2
    x_tail = y_tail = 0
    if stream:
        extent = (oh - 1) * wp + ow
        halo = (kh - 1) * wp + kw - 1
        sp = (
            triton.cdiv(
                max(start + (height - 1) * wp + width, extent + halo - start, extent),
                16,
            )
            * 16
        )
        # Protect speculative reads of the final partial tile.
        x_tail = (halo + bn) * bk
        y_tail = bn * po * fold * count
    bd, bh, bw = 8, 16, 16
    nt, nh, nw = triton.cdiv(depth, bd), triton.cdiv(height, bh), triton.cdiv(width, bw)
    # With no exterior halo, mask the final K block in the dot
    # instead of copying and padding each channel group.
    if paired:
        nt = 0
        sp = depth * dp
    xt = batch * input_channels * nt * nh * nw
    # A long channel would need several 32K pages. If a plane can
    # fill a Cube tile, pack by depth and omit the empty end slices.
    planar = (
        compact and slab and input.dtype == torch.float16 and q > 32768 and dp >= bn
    )
    pages = triton.cdiv(q, 32768) if slab else 1
    paged = pages > 1
    page_size = triton.cdiv(q, pages * bn) * bn
    if planar:
        pages, count = depth, od
        paged = False
        start = shift = (kh - 1) * wp + kw - 1
        q = triton.cdiv(dp, bn) * bn
        sp = triton.cdiv(q + shift, 32) * 32
        bh, bw = 32, 256
        # Schedule only tiles with source columns. If they do not cover
        # the entire padded row, initialize the workspace before packing.
        nh, nw = triton.cdiv(height, bh), triton.cdiv(width, bw)
        xt = batch * input_channels * depth * nh * nw
    elif slab:
        # The general layout duplicates the halo of each page.
        nt, nw = pages, page_size
        sp = sp - q + page_size
        xt = batch_groups * pc * pages * triton.cdiv(sp, 4096)
    if fold > 1:
        # Minimize the number of partially occupied 128-element rectangles.
        # Both layouts transfer at least a 32-byte burst per row.
        bh, bw = 4, 32
        if triton.cdiv(height, 8) * triton.cdiv(width, 16) < triton.cdiv(
            height, 4
        ) * triton.cdiv(width, 32):
            bh, bw = 8, 16
        nh, nw = triton.cdiv(height, bh), triton.cdiv(width, bw)
        if window:
            # A 16K source block holds 256 depth-channel rows and 64
            # spatial positions. Split the channels if all planes do not fit.
            # BD gives the number of channels in each input tile here.
            bh //= 2
            nh = triton.cdiv(height, bh)
            bd = 16 if 16 * depth <= 256 else 8
            parts = 16 // bd
        else:
            parts = zp // (bk // 16)
            # Use linear strips when the rectangular cover
            # adds more than a quarter of a packed span in extra loads.
            if stream and 4 * nh * nw * 128 > 5 * sp:
                bh, bw = 1, 64
                nh, nw = 1, triton.cdiv(sp, 64)
        xt = batch_groups * parts * nh * nw
    total = xt + groups * (pc // 8) * (po // 4)
    xsize = 0 if paired else batch_groups * pc * pages * sp
    wsize = groups * po * rt * pc
    ysize = 0 if compact else batch_groups * count * po * q
    tap_block = 32 if fold > 1 and kh * kw > 16 else 16
    if fold > 1:
        xsize *= zp * (count if window else 1)
        wsize *= fold * count
        ysize *= fold
        filter_rows = 64 // tap_block
        total = xt + groups * po * (zp // 4) * (fold // filter_rows) * count
    # Each short folded plane reads one contiguous 2048-element window.
    # Only indices below Q can be gathered. Reserve the final overhang.
    tail = 256 if paired else 0
    if fold > 1:
        tail = max(2048 - q, 0)
        if stream:
            ysize = batch * po * fold * count * sp
            tail = max(2048 - sp, 0) + y_tail
    # Only a bias epilogue needs a full-precision temporary.
    raw_bytes = input.element_size() if bias is None else 4
    fixed = (
        tail * raw_bytes + (wsize + x_tail) * input.element_size() + 4 * (total - xt)
    )
    per_batch = (xsize * input.element_size() + raw_bytes * ysize + 4 * xt) // batch
    capacity = (_MAX_WORKSPACE_BYTES - fixed) // per_batch
    pointwise = (
        merged
        and taps == 1
        and not any(padding)
        and not any(output_padding)
        and input.is_contiguous()
        and weight.is_contiguous()
        and cin < 16  # below the minimum Cube reduction tile
    )

    cube = (
        dilation == (1, 1, 1)
        and (merged or paired)
        and input.is_contiguous()
        and weight.is_contiguous()
        and (fold > 1 or rt <= 64)
        and capacity > 0
        and not pointwise
    )
    # Bound peak scratch without sending a large batch to the direct reduction.
    # Share the tail across segments instead of launching a tiny final slice.
    step = triton.cdiv(batch, triton.cdiv(batch, capacity)) if cube else batch
    with torch_device_fn.device(input.device):
        for first in range(0, batch, step):
            if step < batch:
                current = min(step, batch - first)
                x_view = input.narrow(0, first, current)
                y_view = output.narrow(0, first, current)
            else:
                current = batch
                x_view, y_view = input, output
            raw = y_view
            width_total = triton.cdiv(current * sp, bn) * bn if stream else q
            if cube:
                x_tiles = xt // batch * current
                pack_tiles = total - xt + x_tiles
                if paired:
                    px = x_view
                elif (
                    (stream and bw == 64)
                    or (slab and not planar)
                    or (planar and pc == cin and nw * bw >= wp)
                ):
                    # These packers initialize all values, including the
                    # final strip guard or the tail after the last plane.
                    px = torch.empty(
                        (xsize // batch * current + x_tail,),
                        device=input.device,
                        dtype=input.dtype,
                    )
                else:
                    px = torch.zeros(
                        (xsize // batch * current + x_tail,),
                        device=input.device,
                        dtype=input.dtype,
                    )
                # Folded filter jobs occupy the first flag slots. Reuse
                # this prefix and its weights for later image segments.
                skip = total - xt if first and fold > 1 else 0
                if not skip:
                    pw = torch.empty((wsize,), device=input.device, dtype=input.dtype)
                    flags = torch.empty(
                        (pack_tiles,), device=input.device, dtype=torch.int32
                    )
                if not compact:
                    raw = torch.empty(
                        (ysize // batch * current + tail,),
                        device=input.device,
                        dtype=input.dtype if bias is None else torch.float32,
                    )
                pack_grid = (
                    (min(pack_tiles - skip, get_device_properties().vector_core_num),)
                    if fold > 1 or planar
                    else _launch_grid(pack_tiles - skip)
                )
                _pack_operands[pack_grid](
                    x_view,
                    weight,
                    px,
                    pw,
                    flags,
                    pack_tiles,
                    last_rows,
                    skip,
                    x_tail,
                    kh * kw,
                    zp,
                    padding[0],
                    count,
                    x_tiles,
                    depth,
                    height,
                    width,
                    start,
                    dp,
                    wp,
                    sp,
                    cin,
                    c_out,
                    pc,
                    po,
                    groups,
                    taps,
                    rt,
                    current if stream else nt,
                    nh,
                    nw,
                    bk,
                    bd,
                    bh,
                    bw,
                    64 if fold > 1 else triton.next_power_of_2(max(taps, rt)),
                    tap_block,
                    merged,
                    slab,
                    window,
                    planar,
                    stream,
                    paged,
                    fold,
                )
                dot_tiles = (
                    (1 if stream else current)
                    * groups
                    * count
                    * (po * fold // bm)
                    * (width_total // bn)
                )
                dot_grid = (
                    (min(dot_tiles, get_device_properties().cube_core_num),)
                    if planar or fold > 1
                    else _launch_grid(dot_tiles, True)
                )
                _phase_dot[dot_grid](
                    px,
                    pw,
                    raw,
                    dot_tiles,
                    cin,
                    groups,
                    pc,
                    po * fold,
                    c_out,
                    current * sp if stream else sp,
                    width_total,
                    last_rows,
                    wp,
                    zp if fold > 1 else dp,
                    shift,
                    *kernel_shape,
                    *stride,
                    *padding,
                    rt,
                    volume,
                    count,
                    pages,
                    page_size,
                    *phases[1:],
                    bm,
                    bn,
                    bk,
                    merged,
                    compact,
                    paired,
                    fold,
                    slab,
                    window,
                    planar,
                    paged,
                )
            else:
                flags = y_view
            block_p = 256 if pointwise else 128
            block_k = triton.next_power_of_2(min(16, cin * taps))
            spatial = triton.cdiv(volume, block_p)
            tiles = current * out_channels * spatial
            if cube and paired:
                units = (
                    triton.cdiv(oh, 2 * (256 // wp))
                    if strips
                    else oh * triton.cdiv(wp, 256)
                )
                tiles = current * out_channels * od * units
            grid = (
                (min(tiles, get_device_properties().vector_core_num),)
                if cube
                else _launch_grid(tiles)
            )
            _store_output[grid](
                x_view,
                weight,
                x_view if bias is None else bias,
                raw,
                flags,
                y_view,
                tiles,
                *input_shape,
                volume,
                oh * ow,
                spatial,
                oh,
                ow,
                *kernel_shape,
                *stride,
                *padding,
                *dilation,
                cin,
                c_out,
                groups,
                *input_strides,
                *weight.stride(),
                0 if bias is None else bias.stride(0),
                count,
                po,
                width_total,
                last_rows,
                wp,
                sp if stream else dp,
                (pack_tiles - x_tiles if planar else pack_tiles) if cube else 0,
                od,
                fold if cube else 1,
                cube and merged,
                cube and compact,
                pointwise,
                cube and paired,
                cube and window,
                cube and stream,
                cube and strips,
                cube
                and merged
                and not compact
                and ((fold == 1 and dp <= 4096) or (fold > 1 and q <= 2048)),
                1024 if cube and fold > 1 and oh * ow <= 1024 else 2048,
                volume > 1 << 24,
                bias is not None,
                block_p,
                block_k,
            )
    return output
