# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Rectangular halo packing and affine Cube contraction for dense operands."""

import triton
import triton.language as tl

from flag_gems.utils import libentry


@triton.jit
def _nonfinite(values):
    if values.dtype == tl.float16:
        word = values.to(tl.int16, bitcast=True)
        return (tl.max((word & 32767), 0) >= 31744).to(tl.int32)
    bits = values.to(tl.float32).to(tl.uint32, bitcast=True)
    return tl.max(((bits & 0x7F800000) == 0x7F800000).to(tl.int32), 0)


@libentry()
@triton.jit(
    do_not_specialize=[
        "TOTAL",
        "LAST_ROWS",
        "SKIP",
        "GUARD_SIZE",
        "KHW",
        "ZP",
        "PZ",
        "STACKS",
        "XT",
        "ID",
        "IH",
        "IW",
        "START",
        "DP",
        "WP",
        "SP",
        "CI",
        "OC",
        "PC",
        "PO",
        "G",
        "TAPS",
        "ROW_TAPS",
        "DEPTH_TILES",
        "HEIGHT_TILES",
        "WIDTH_TILES",
    ]
)
def _pack_operands(
    X,
    W,
    PackedX,
    PackedW,
    Flags,
    TOTAL,
    LAST_ROWS,
    SKIP,
    GUARD_SIZE,
    KHW,
    ZP,
    PZ,
    STACKS,
    XT,
    ID,
    IH,
    IW,
    START,
    DP,
    WP,
    SP,
    CI,
    OC,
    PC,
    PO,
    G,
    TAPS,
    ROW_TAPS,
    DEPTH_TILES,
    HEIGHT_TILES,
    WIDTH_TILES,
    BK: tl.constexpr,
    BD: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    BT: tl.constexpr,
    TAP_BLOCK: tl.constexpr,
    MERGED: tl.constexpr,
    SLAB: tl.constexpr,
    WINDOW: tl.constexpr,
    PLANAR: tl.constexpr,
    STREAM: tl.constexpr,
    PAGED: tl.constexpr,
    FOLD: tl.constexpr,
):
    ROWS: tl.constexpr = 64 // TAP_BLOCK
    # Each row covers 64 channel-depth pairs and 16 or 32 spatial taps.
    # Filter jobs come first for both layouts. Their flag prefix can
    # be kept when only the input image segment changes.
    for work in range(tl.program_id(0) + SKIP, TOTAL, tl.num_programs(0)):
        tile = (work + XT) % TOTAL if FOLD > 1 or PLANAR else work
        if tile < XT:
            if PLANAR:
                # Leave each plane contiguous. All input channels use real
                # filter taps here. Only nonfinite weights can meet a
                # synthetic spatial zero, so only the filter needs flags.
                plane = tile // (HEIGHT_TILES * WIDTH_TILES)
                row = tile // WIDTH_TILES % HEIGHT_TILES * BH
                col = tile % WIDTH_TILES * BW
                channel = plane // ID
                packed = (channel // CI * ID + plane % ID) * PC + channel % CI
                origin = tl.make_block_ptr(
                    X + plane * IH * IW, (IH, IW), (IW, 1), (row, col), (BH, BW), (1, 0)
                )
                panel = tl.load(origin, boundary_check=(0, 1), padding_option="zero")
                target = tl.make_block_ptr(
                    PackedX + packed * SP + START,
                    (IH, WP),
                    (WP, 1),
                    (row, col),
                    (BH, BW),
                    (1, 0),
                )
                tl.store(target, panel, boundary_check=(0, 1))
                # Horizontal padding was included in the rectangle.
                # Only its exterior rows and the aligned tail remain.
                if (row == 0) & (col == 0):
                    gap = START + IH * WP
                    tail = SP - gap
                    lo = tl.arange(0, 1024)
                    for chunk in range(tl.cdiv(tl.maximum(START, tail), 1024)):
                        idx = lo + chunk * 1024
                        tl.store(PackedX + packed * SP + idx, 0.0, idx < START)
                        tl.store(PackedX + packed * SP + gap + idx, 0.0, idx < tail)
            elif WINDOW:
                # Each load holds 16K elements. Pack as many channels
                # as fit, reusing the source for every overlapping window.
                AREA: tl.constexpr = BH * BW
                SOURCE: tl.constexpr = 16384 // AREA
                LANES: tl.constexpr = BD * FOLD
                PARTS: tl.constexpr = 128 // LANES
                w0 = tile % WIDTH_TILES * BW
                h0 = tile // WIDTH_TILES % HEIGHT_TILES * BH
                slot = tile // (WIDTH_TILES * HEIGHT_TILES)
                image = slot // PARTS
                part = slot % PARTS
                # Do not fetch the next channel panel when the current
                # one is shorter than a 16K transfer.
                if PARTS > 1:
                    panel_end = tl.minimum(CI, (part + 1) * BD) * ID
                else:
                    panel_end = CI * ID
                source_x = tl.make_block_ptr(
                    X + image * CI * ID * IH * IW,
                    (panel_end, IH, IW),
                    (IH * IW, IW, 1),
                    (part * BD * ID, h0, w0),
                    (SOURCE, BH, BW),
                    (2, 1, 0),
                )
                raw_x = tl.load(
                    source_x, boundary_check=(0, 1, 2), padding_option="zero"
                ).reshape((16384,))
                # Map the flattened index to a channel and a window lane.
                k = tl.arange(0, LANES * AREA)
                # Each channel contributes 8 planes of 64 positions. Keep
                # index extraction in shifts and masks on the vector unit.
                local = (k >> 9) * ID * AREA + (k & 511)
                for index_z in range(STACKS):
                    shift = tl.minimum(index_z * (FOLD + 1 - TAPS // KHW), ID - FOLD)
                    gathered = tl.gather(raw_x, local + shift * AREA, axis=0)
                    base = (
                        index_z * DEPTH_TILES + image
                        if STREAM
                        else image * STACKS + index_z
                    )
                    target_x = tl.make_block_ptr(
                        PackedX + (base * SP + START) * BK,
                        (IH, IW, BK),
                        (WP * BK, BK, 1),
                        (h0, w0, part * LANES),
                        (BH, BW, LANES),
                        (2, 1, 0),
                    )
                    tl.store(
                        target_x,
                        tl.trans(gathered.reshape((LANES, AREA))).reshape(
                            (BH, BW, LANES)
                        ),
                        boundary_check=(0, 1),
                    )
                tl.store(Flags + work, _nonfinite(raw_x))
            elif FOLD > 1 and BW == 64:
                # The final image cannot borrow zeros from the next
                # image. Reserve and initialize its entire Cube overhang.
                if tile == 0:
                    guard = PackedX + (XT // WIDTH_TILES) * SP * BK
                    for border_idx in range(tl.cdiv(GUARD_SIZE, 8192)):
                        elements = border_idx * 8192 + tl.arange(0, 8192)
                        tl.store(guard + elements, 0.0, elements < GUARD_SIZE)
                # Gather the halo into a contiguous strip of 64 positions.
                # Every valid source position lies within the same span
                # since the input contains no gaps between rows.
                strip_first = tile % WIDTH_TILES * 64
                strip_slab = tile // WIDTH_TILES
                strip_group = strip_slab // (ZP // (BK // 16))
                strip_bank = strip_slab % (ZP // (BK // 16))
                strip_panel = strip_bank * DEPTH_TILES + strip_group
                strip_offset = tl.maximum(strip_first - START, 0)
                strip_origin = strip_offset // WP * IW + tl.minimum(
                    strip_offset % WP, IW
                )
                strip_source = tl.make_block_ptr(
                    X + strip_group * CI * ID * IH * IW,
                    (CI * ID, IH * IW),
                    (IH * IW, 1),
                    (strip_bank * BK, strip_origin),
                    (BK, 64),
                    (1, 0),
                )
                strip_source_x = tl.load(
                    strip_source, boundary_check=(0, 1), padding_option="zero"
                )
                strip_pos = strip_first + tl.arange(0, 64) - START
                strip_seq = tl.maximum(0, strip_pos)
                strip_row = strip_seq // WP
                strip_col = strip_seq % WP
                strip_valid = (strip_pos >= 0) & (strip_row < IH) & (strip_col < IW)
                strip_delta = tl.where(
                    strip_valid, strip_row * IW + strip_col - strip_origin, 0
                )
                strip_outer = tl.arange(0, BK)
                strip_raw_x = tl.trans(strip_source_x).reshape((BK * 64,))
                strip_local = (
                    strip_delta[:, None] * BK + strip_outer[None, :]
                ).reshape((BK * 64,))
                strip_gathered = tl.gather(strip_raw_x, strip_local, axis=0)
                strip_values = strip_gathered.reshape((64, BK))
                strip_target = tl.make_block_ptr(
                    PackedX + strip_panel * SP * BK,
                    (SP, BK),
                    (BK, 1),
                    (strip_first, 0),
                    (64, BK),
                    (1, 0),
                )
                tl.store(
                    strip_target,
                    tl.where(strip_valid[:, None], strip_values, 0.0).to(
                        strip_values.dtype
                    ),
                    boundary_check=(0,),
                )
                tl.store(Flags + work, _nonfinite(strip_raw_x))
            elif FOLD > 1:
                # Flatten channel and depth together. Each K block can
                # now be read as a rectangle and transposed once.
                w0 = tile % WIDTH_TILES * BW
                h0 = tile // WIDTH_TILES % HEIGHT_TILES * BH
                slab = tile // (WIDTH_TILES * HEIGHT_TILES)
                first = slab % (ZP // (BK // 16)) * BK
                group = slab // (ZP // (BK // 16))
                from_x = tl.make_block_ptr(
                    X + group * CI * ID * IH * IW,
                    (CI * ID, IH, IW),
                    (IH * IW, IW, 1),
                    (first, h0, w0),
                    (BK, BH, BW),
                    (2, 1, 0),
                )
                vals = tl.load(from_x, boundary_check=(0, 1, 2), padding_option="zero")
                # Keep all images in a continuous run for each K panel.
                panel = (first // BK * DEPTH_TILES + group) if STREAM else slab
                to_x = tl.make_block_ptr(
                    PackedX + (panel * SP + START) * BK,
                    (IH, IW, BK),
                    (WP * BK, BK, 1),
                    (h0, w0, 0),
                    (BH, BW, BK),
                    (2, 1, 0),
                )
                tl.store(
                    to_x,
                    tl.trans(vals.reshape((BK, 128))).reshape((BH, BW, BK)),
                    boundary_check=(0, 1),
                )
                tl.store(Flags + work, _nonfinite(vals.reshape((BK * 128,))))
            elif SLAB:
                # A tile of padded elements spans at most one tile of
                # the source. Clamp a start inside the halo to the
                # first real source element that follows it.
                count = tl.cdiv(SP, 4096)
                packed = tile // count
                lane = tl.arange(0, 4096)
                offset = tile % count * 4096
                if PAGED:
                    # Every output page contains the same input halo.
                    page = packed // PC % DEPTH_TILES
                    channel = packed // (PC * DEPTH_TILES) * PC + packed % PC
                    start = page * WIDTH_TILES + offset
                else:
                    channel = packed
                    start = offset
                anchor = tl.maximum(start - START, 0)
                zbase = anchor // DP
                ybase = anchor % DP // WP
                xbase = anchor % WP
                base = (zbase * IH + tl.minimum(ybase, IH)) * IW + tl.where(
                    ybase < IH, tl.minimum(xbase, IW), 0
                )
                pos = tl.maximum(start + lane - START, 0) - zbase * DP
                z0 = tl.floor((pos.to(tl.float32) + 0.25) / DP).to(tl.int32)
                y0 = tl.floor(((pos - z0 * DP).to(tl.float32) + 0.25) / WP).to(tl.int32)
                x0 = pos - z0 * DP - y0 * WP
                z0 += zbase
                keep = (start + lane >= START) & (z0 < ID) & (y0 < IH) & (x0 < IW)
                idx = tl.where(keep, (z0 * IH + y0) * IW + x0 - base, 0)
                size = ID * IH * IW
                src_c = channel // PC * CI + channel % PC
                vals = tl.load(
                    X + src_c * size + base + lane,
                    (lane + base < size) & (channel % PC < CI),
                    0,
                )
                flat = tl.gather(vals.to(tl.float32), idx, axis=0)
                tl.store(
                    PackedX + packed * SP + offset + lane,
                    tl.where(keep, flat, 0),
                    offset + lane < SP,
                )
                tl.store(Flags + work, _nonfinite(vals))
            else:
                w = tile % WIDTH_TILES * BW
                h = tile // WIDTH_TILES % HEIGHT_TILES * BH
                d = tile // (WIDTH_TILES * HEIGHT_TILES) % DEPTH_TILES * BD
                c = tile // (WIDTH_TILES * HEIGHT_TILES * DEPTH_TILES)
                dst_c = c // CI * PC + c % CI
                src = tl.make_block_ptr(
                    X + c * ID * IH * IW,
                    (ID, IH, IW),
                    (IH * IW, IW, 1),
                    (d, h, w),
                    (BD, BH, BW),
                    (2, 1, 0),
                )
                dst = tl.make_block_ptr(
                    PackedX + dst_c * SP + START,
                    (ID, IH, IW),
                    (DP, WP, 1),
                    (d, h, w),
                    (BD, BH, BW),
                    (2, 1, 0),
                )
                x = tl.load(src, boundary_check=(0, 1, 2), padding_option="zero")
                tl.store(dst, x, boundary_check=(0, 1, 2))
                if MERGED:
                    tl.store(Flags + work, _nonfinite(x.reshape((BD * BH * BW,))))
        elif FOLD > 1:
            # Reuse one input filter across neighboring output depths.
            # Wide spatial filters use fewer rows at the same tile size.
            task = tile - XT
            phase = task % (FOLD // ROWS) * ROWS
            c_tile = task // (FOLD // ROWS) % (ZP // 4)
            out_ch = task // ((FOLD // ROWS) * (ZP // 4)) % PO
            bank = task // ((FOLD // ROWS) * (ZP // 4) * PO)
            group = bank // STACKS
            # A packed filter row maps 64 channel-depth pairs per tile.
            # For output depth z and input depth i, the only weight
            # depth that contributes is z + padding - i.
            orig = tl.make_block_ptr(
                W + group * CI * OC * TAPS,
                (CI, OC, TAPS),
                (OC * TAPS, TAPS, 1),
                (0, out_ch, 0),
                (16, 1, BT),
                (2, 1, 0),
            )
            data = tl.load(
                orig, boundary_check=(0, 1, 2), padding_option="zero"
            ).reshape((16 * BT,))
            # Form one vector of channel-depth pairs, then broadcast it
            # across taps instead of dividing every expanded weight.
            pair = c_tile * 64 + tl.arange(0, 64)
            if WINDOW:
                step = FOLD + 1 - TAPS // KHW
                # The leading window covers FOLD - PZ outputs. Interior
                # windows advance by FOLD - KD + 1 to retain every tap.
                window = bank % STACKS
                origin = tl.minimum(window * step, ID - FOLD)
                first_out = tl.where(window == 0, 0, FOLD - PZ + (window - 1) * step)
                ci = pair >> 3
                src_z = origin + (pair & 7)
            else:
                ci = tl.floor((pair.to(tl.float32) + 0.25) / ID).to(tl.int32)
                first_out = bank % STACKS * FOLD
                src_z = pair - ci * ID
            tap_origin = first_out + phase + PZ - src_z
            row_d = tl.arange(0, ROWS)[:, None] + tap_origin[None, :]
            valid_k = (ci < CI)[None, :] & (row_d >= 0) & (row_d < TAPS // KHW)
            index = (ci[None, :] * BT + row_d * KHW)[:, None, :] + tl.arange(
                0, TAP_BLOCK
            )[None, :, None]
            ok = (
                valid_k[:, None, :] & (tl.arange(0, TAP_BLOCK) < KHW)[None, :, None]
            ).reshape((4096,))
            off = tl.where(ok, index.reshape((4096,)), 0)
            values = tl.gather(data, off, axis=0)
            # Stack live groups of four rows at the front of a short bank.
            short = (bank % STACKS == STACKS - 1) & (LAST_ROWS < FOLD)
            compact_row = (phase // 4 * PO + out_ch) * 4 + phase % 4
            line = tl.where(short, compact_row, out_ch * FOLD + phase)
            row = (bank * PO * FOLD + line) * KHW * (PC * ZP)
            dest = tl.make_block_ptr(
                PackedW + row,
                (ROWS, KHW, PC * ZP),
                (KHW * PC * ZP, PC * ZP, 1),
                (0, 0, c_tile * 64),
                (ROWS, TAP_BLOCK, 64),
                (2, 1, 0),
            )
            tl.store(
                dest,
                tl.where(ok, values, 0)
                .to(PackedW.dtype.element_ty)
                .reshape((ROWS, TAP_BLOCK, 64)),
                boundary_check=(1,),
            )
            tl.store(Flags + work, _nonfinite(data))
        else:
            index = tile - XT
            i = index % (PC // 8) * 8
            o = index // (PC // 8) % (PO // 4) * 4
            group = index // ((PC // 8) * (PO // 4))
            source = tl.make_block_ptr(
                W + group * CI * OC * TAPS,
                (CI, OC, TAPS),
                (OC * TAPS, TAPS, 1),
                (i, o, 0),
                (8, 4, BT),
                (2, 1, 0),
            )
            v = tl.load(source, boundary_check=(0, 1, 2), padding_option="zero")
            if MERGED:
                tl.store(Flags + work, _nonfinite(v.reshape((8 * 4 * BT,))))
                dest = tl.make_block_ptr(
                    PackedW + (group * PO + o) * ROW_TAPS * PC,
                    (4, ROW_TAPS, PC),
                    (ROW_TAPS * PC, PC, 1),
                    (0, 0, i),
                    (4, BT, 8),
                    (2, 1, 0),
                )
                tl.store(dest, tl.permute(v, (1, 2, 0)), boundary_check=(1,))
            else:
                target = tl.make_block_ptr(
                    PackedW + group * PO * PC,
                    (TAPS, PO, PC),
                    (G * PO * PC, PC, 1),
                    (0, o, i),
                    (BT, 4, 8),
                    (2, 1, 0),
                )
                tl.store(target, tl.permute(v, (2, 1, 0)), boundary_check=(0,))


@triton.jit
def _contract_bank(
    X,
    W,
    Y,
    bank,
    image,
    image_phase,
    first,
    pos,
    DP,
    PC,
    PO,
    SP,
    Q,
    WP,
    KH,
    KW,
    ROW_TAPS,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    oc = first * BM + tl.arange(0, BM)
    lanes = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    span = ROW_TAPS // (KH * KW) * PC
    for block in range(ROW_TAPS * PC // BK):
        tap = block // (span // BK)
        dz = block % (span // BK) * BK
        shift = (KH - 1 - tap // KW) * WP + (KW - 1 - tap % KW)
        a = tl.load(
            W
            + ((bank * PO + oc[:, None]) * ROW_TAPS * PC + block * BK + lanes[None, :])
        )
        segment = image_phase if WINDOW else (image * DP * PC + dz) // BK
        b = tl.load(X + ((segment * SP + shift + pos[:, None]) * BK + lanes[None, :]))
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
    tl.store(
        Y + (image_phase * PO + oc[:, None]) * Q + pos[None, :],
        acc.to(Y.dtype.element_ty),
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "CI",
        "G",
        "PC",
        "PO",
        "OC",
        "SP",
        "Q",
        "LAST_ROWS",
        "WP",
        "DP",
        "START",
        "KD",
        "KH",
        "KW",
        "SD",
        "SH",
        "SW",
        "PD",
        "PH",
        "PW",
        "ROW_TAPS",
        "VOLUME",
        "PHASES",
        "PAGES",
        "PAGE_SIZE",
        "FH",
        "FW",
    ]
)
def _phase_dot(
    X,
    W,
    Y,
    N,
    CI,
    G,
    PC,
    PO,
    OC,
    SP,
    Q,
    LAST_ROWS,
    WP,
    DP,
    START,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    ROW_TAPS,
    VOLUME,
    PHASES,
    PAGES,
    PAGE_SIZE,
    FH,
    FW,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MERGED: tl.constexpr,
    DIRECT: tl.constexpr,
    BORROW: tl.constexpr,
    FOLD: tl.constexpr,
    SLAB: tl.constexpr,
    WINDOW: tl.constexpr,
    PLANAR: tl.constexpr,
    PAGED: tl.constexpr,
):
    for tile in range(tl.program_id(0), N, tl.num_programs(0)):
        pos = tile % (Q // BN) * BN + tl.arange(0, BN)
        oc = tile // (Q // BN) % (PO // BM) * BM + tl.arange(0, BM)
        image_phase = tile // ((Q // BN) * (PO // BM))
        image = image_phase // PHASES
        group = image % G
        lanes = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        if FOLD > 1:
            bank = group * PHASES + image_phase % PHASES
            first = tile // (Q // BN) % (PO // BM)
            if (image_phase % PHASES == PHASES - 1) & (LAST_ROWS < FOLD):
                _contract_bank(
                    X,
                    W,
                    Y,
                    bank,
                    image,
                    image_phase,
                    first,
                    pos,
                    DP,
                    PC,
                    PO,
                    SP,
                    Q,
                    WP,
                    KH,
                    KW,
                    ROW_TAPS,
                    WINDOW,
                    BM // 2,
                    BN,
                    BK,
                )
            else:
                _contract_bank(
                    X,
                    W,
                    Y,
                    bank,
                    image,
                    image_phase,
                    first,
                    pos,
                    DP,
                    PC,
                    PO,
                    SP,
                    Q,
                    WP,
                    KH,
                    KW,
                    ROW_TAPS,
                    WINDOW,
                    BM,
                    BN,
                    BK,
                )
        elif PLANAR:
            # Schedule both short edges before the full interior so that
            # the first wave of work contains both clipped reductions.
            order = image_phase % PHASES
            out_z = tl.where(order % 2 == 0, order // 2, PHASES - 1 - order // 2)
            # Only visit filter planes intersecting the source volume.
            first_z = tl.maximum(0, out_z + 1 - PAGES)
            last_z = tl.minimum(KD, out_z + 1)
            slice_k = KH * KW * (PC // BK)
            for block in range(first_z * slice_k, last_z * slice_k):
                tap = block // (PC // BK)
                shift = tap // KW % KH * WP + tap % KW
                z = out_z - block // slice_k
                ic = block % (PC // BK) * BK + lanes
                a = tl.load(
                    W
                    + (
                        (group * PO + oc[:, None]) * ROW_TAPS * PC
                        + block * BK
                        + lanes[None, :]
                    )
                )
                b = tl.load(
                    X
                    + ((image * PAGES + z) * PC + ic[:, None]) * SP
                    + START
                    - shift
                    + pos[None, :]
                )
                acc = tl.dot(a, b, acc, input_precision="ieee")
        elif SLAB:
            if PAGED:
                page = (tile % (Q // BN) * BN) // PAGE_SIZE
                source = image * PAGES + page
                local_pos = pos - page * PAGE_SIZE
            else:
                source = image
                local_pos = pos
            # A single tap gives each Cube read a uniform row pitch.
            for block in range(ROW_TAPS * PC // BK):
                tap = block // (PC // BK)
                ic = block % (PC // BK) * BK + lanes
                shift = tap // (KH * KW) * DP + tap // KW % KH * WP + tap % KW
                a = tl.load(
                    W
                    + (
                        (group * PO + oc[:, None]) * ROW_TAPS * PC
                        + block * BK
                        + lanes[None, :]
                    )
                )
                b = tl.load(
                    X
                    + (source * PC + ic[:, None]) * SP
                    + START
                    - shift
                    + local_pos[None, :]
                )
                acc = tl.dot(a, b, acc, input_precision="ieee")
        elif MERGED:
            # Pack successive taps into K. The zero tail of each input row
            # permits an unmasked rectangular read through the final tile.
            for block in range(ROW_TAPS * PC // BK):
                k = block * BK + lanes
                tap = tl.minimum(k // PC, KD * KH * KW - 1)
                shift = tap // (KH * KW) * DP + tap // KW % KH * WP + tap % KW
                xrow = (image * PC + k % PC) * SP + START - shift
                a = tl.load(
                    W + ((group * PO + oc[:, None]) * ROW_TAPS * PC + k[None, :])
                )
                b = tl.load(X + xrow[:, None] + pos[None, :])
                acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            phase = image_phase % PHASES
            rd, rh, rw = phase // (FH * FW), phase // FW % FH, phase % FW
            fd, fh, fw = (rd + PD) % SD, (rh + PH) % SH, (rw + PW) % SW
            td = tl.maximum(0, tl.cdiv(KD - fd, SD))
            th = tl.maximum(0, tl.cdiv(KH - fh, SH))
            tw = tl.maximum(0, tl.cdiv(KW - fw, SW))
            for step in range(td * th * tw * (PC // BK)):
                tap = step // (PC // BK)
                kd = tap // (th * tw) * SD + fd
                kh = tap // tw % th * SH + fh
                kw = tap % tw * SW + fw
                offset = (
                    pos
                    + (rd + PD - kd) // SD * DP
                    + (rh + PH - kh) // SH * WP
                    + (rw + PW - kw) // SW
                )
                tap_id = (kd * KH + kh) * KW + kw
                ic = step % (PC // BK) * BK + lanes
                a = tl.load(
                    W + ((tap_id * G + group) * PO + oc[:, None]) * PC + ic[None, :]
                )
                if BORROW:
                    ptr = X + (image * CI + ic[:, None]) * SP + offset[None, :]
                    b = tl.load(ptr, (ic < CI)[:, None] & (offset[None, :] < SP), 0)
                else:
                    ptr = X + (image * PC + ic[:, None]) * SP + offset[None, :]
                    b = tl.load(ptr)
                acc = tl.dot(a, b, acc, input_precision="ieee")
        if PLANAR:
            out = (image * OC + oc[:, None]) * VOLUME + out_z * DP + pos[None, :]
            tl.store(
                Y + out,
                acc.to(Y.dtype.element_ty),
                (oc < OC)[:, None] & (pos < DP)[None, :],
            )
        elif DIRECT:
            out = (image * OC + oc[:, None]) * VOLUME + pos[None, :]
            tl.store(
                Y + out,
                acc.to(Y.dtype.element_ty),
                (oc < OC)[:, None] & (pos < VOLUME)[None, :],
            )
        elif FOLD == 1:
            tl.store(
                Y + (image_phase * PO + oc[:, None]) * Q + pos[None, :],
                acc.to(Y.dtype.element_ty),
            )
