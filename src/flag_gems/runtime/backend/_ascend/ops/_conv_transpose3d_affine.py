# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .cudnn_convolution import _memset_kernel


@libentry()
@triton.jit(
    do_not_specialize=["ID", "IH", "IW", "LD", "LH", "LW", "DP", "WP", "SP", "CI", "PC"]
)
def _copy_halo_interior(
    Source,
    Dest,
    Flags,
    ID,
    IH,
    IW,
    LD,
    LH,
    LW,
    DP,
    WP,
    SP,
    CI,
    PC,
    BD: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    CLEAN: tl.constexpr,
    CHECK_FINITE: tl.constexpr,
):
    depth = tl.program_id(0) * BD
    channel = tl.program_id(1)
    dst_channel = channel // CI * PC + channel % CI
    src = tl.make_block_ptr(
        Source + channel * ID * IH * IW,
        (ID, IH, IW),
        (IH * IW, IW, 1),
        (depth, 0, 0),
        (BD, BH, BW),
        (2, 1, 0),
    )
    dst = tl.make_block_ptr(
        Dest + dst_channel * SP + LD * DP + LH * WP + LW,
        (ID, IH, IW),
        (DP, WP, 1),
        (depth, 0, 0),
        (BD, BH, BW),
        (2, 1, 0),
    )
    if CLEAN:
        values = tl.load(src)
        tl.store(dst, values)
    else:
        values = tl.load(src, boundary_check=(0, 1, 2), padding_option="zero")
        tl.store(dst, values, boundary_check=(0, 1, 2))
    if CHECK_FINITE:
        flag = channel * tl.num_programs(0) + tl.program_id(0)
        tl.store(Flags + flag, _contains_nonfinite(values.reshape((BD * BH * BW,))))


@libentry()
@triton.jit(do_not_specialize=["SIZE"])
def _cast_dense_input(X, Y, SIZE, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = pos < SIZE
    tl.store(Y + pos, tl.load(X + pos, mask=keep, other=0).to(tl.float32), mask=keep)


@triton.jit
def _contains_nonfinite(values):
    if values.dtype == tl.float32:
        bits = values.to(tl.uint32, bitcast=True)
        exponent = 0x7F800000
    elif values.dtype == tl.float16:
        bits = values.to(tl.uint16, bitcast=True)
        exponent = 0x7C00
    else:
        bits = values.to(tl.uint16, bitcast=True)
        exponent = 0x7F80
    return tl.max(((bits & exponent) == exponent).to(tl.int32), 0)


@libentry()
@triton.jit(do_not_specialize=["INPUT", "SP"])
def _extend_dense_input(X, Y, Flags, INPUT, SP, BLOCK: tl.constexpr):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.program_id(1)
    values = tl.load(
        X + channel * INPUT + position,
        mask=position < INPUT,
        other=0,
    )
    tl.store(
        Y + channel * SP + position,
        values.to(Y.dtype.element_ty),
        mask=position < SP,
    )
    flag = channel * tl.cdiv(SP, BLOCK) + tl.program_id(0)
    tl.store(Flags + flag, _contains_nonfinite(values))


@libentry()
@triton.jit(do_not_specialize=["CI", "OC", "PC", "PO", "G", "TAPS", "ROW_TAPS"])
def _pack_weights(
    W,
    Packed,
    Flags,
    CI,
    OC,
    PC,
    PO,
    G,
    TAPS,
    BLOCK_I: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ROW_TAPS,
    MERGED: tl.constexpr,
    CHECK_FINITE: tl.constexpr,
):
    block_i = tl.program_id(0) * BLOCK_I
    block_o = tl.program_id(1) * BLOCK_O
    group = tl.program_id(2)
    source = tl.make_block_ptr(
        base=W + group * CI * OC * TAPS,
        shape=(CI, OC, TAPS),
        strides=(OC * TAPS, TAPS, 1),
        offsets=(block_i, block_o, 0),
        block_shape=(BLOCK_I, BLOCK_O, BLOCK_T),
        order=(2, 1, 0),
    )
    value = tl.load(source, boundary_check=(0, 1, 2), padding_option="zero")
    if CHECK_FINITE:
        flag = (group * (PC // BLOCK_I) + tl.program_id(0)) * (PO // BLOCK_O)
        flag += tl.program_id(1)
        tl.store(
            Flags + flag,
            _contains_nonfinite(value.reshape((BLOCK_I * BLOCK_O * BLOCK_T,))),
        )
    value = value.to(Packed.dtype.element_ty)
    # The two packed layouts require different block pointer types.
    if MERGED:
        dest = tl.make_block_ptr(
            base=Packed + (group * PO + block_o) * ROW_TAPS * PC,
            shape=(BLOCK_O, ROW_TAPS, PC),
            strides=(ROW_TAPS * PC, PC, 1),
            offsets=(0, 0, block_i),
            block_shape=(BLOCK_O, BLOCK_T, BLOCK_I),
            order=(2, 1, 0),
        )
        tl.store(dest, tl.permute(value, (1, 2, 0)), boundary_check=(1,))
    else:
        dest = tl.make_block_ptr(
            base=Packed + group * PO * PC,
            shape=(TAPS, PO, PC),
            strides=(G * PO * PC, PC, 1),
            offsets=(0, block_o, block_i),
            block_shape=(BLOCK_T, BLOCK_O, BLOCK_I),
            order=(2, 1, 0),
        )
        tl.store(dest, tl.permute(value, (2, 1, 0)), boundary_check=(0,))


@libentry()
@triton.jit(
    do_not_specialize=[
        "G",
        "PC",
        "PO",
        "Q",
        "SP",
        "XP",
        "XD",
        "LD",
        "LH",
        "LW",
        "OC",
        "OD",
        "OH",
        "OW",
    ]
)
def _affine_dot(
    X,
    W,
    Y,
    G,
    PC,
    PO,
    Q,
    SP,
    XP,
    XD,
    LD,
    LH,
    LW,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    FD: tl.constexpr,
    FH: tl.constexpr,
    FW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHECK_X_TAIL: tl.constexpr,
    DIRECT: tl.constexpr,
    OC,
    OD,
    OH,
    OW,
):
    position = tl.program_id(0) * BN + tl.arange(0, BN)
    oc = tl.program_id(1) * BM + tl.arange(0, BM)
    index = tl.program_id(2)
    phase = index % (FD * FH * FW)
    group = index // (FD * FH * FW) % G
    batch_group = index // (FD * FH * FW)
    rd = phase // (FH * FW)
    rh = phase // FW % FH
    rw = phase % FW
    first_d = (rd + PD) % SD
    first_h = (rh + PH) % SH
    first_w = (rw + PW) % SW
    taps_d = (KD - first_d + SD - 1) // SD
    taps_h = (KH - first_h + SH - 1) // SH
    taps_w = (KW - first_w + SW - 1) // SW
    c = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    # Each tap adds a scalar displacement to an otherwise contiguous spatial tile.
    for tap in range(taps_d * taps_h * taps_w):
        kd = tap // (taps_h * taps_w) * SD + first_d
        kh = tap // taps_w % taps_h * SH + first_h
        kw = tap % taps_w * SW + first_w
        d = (rd + PD - kd) // SD + LD
        h = (rh + PH - kh) // SH + LH
        w = (rw + PW - kw) // SW + LW
        offset = position + d * XD + h * XP + w
        tap_id = (kd * KH + kh) * KW + kw
        for block in range(tl.cdiv(PC, BK)):
            ic = block * BK + c
            wp = ((tap_id * G + group) * PO + oc[:, None]) * PC + ic[None, :]
            xp = (batch_group * PC + ic[:, None]) * SP + offset[None, :]
            a = tl.load(W + wp)
            if CHECK_X_TAIL:
                b = tl.load(X + xp, mask=(offset < SP)[None, :], other=0)
            else:
                b = tl.load(X + xp)
            acc = tl.dot(a, b, acc, input_precision="ieee")
    if DIRECT == 2:
        output_channel = batch_group * OC + oc
        volume = OD * OH * OW
        tl.store(
            Y + output_channel[:, None] * volume + position[None, :],
            acc.to(Y.dtype.element_ty),
            mask=(oc < OC)[:, None] & (position < volume)[None, :],
        )
    else:
        tl.store(
            Y + (index * PO + oc[:, None]) * Q + position[None, :],
            acc.to(Y.dtype.element_ty),
        )


@libentry()
@triton.jit
def _pack_shared_phases(
    W, Shared, CI: tl.constexpr, OC: tl.constexpr, PO: tl.constexpr, G: tl.constexpr
):
    anchor = tl.program_id(0)
    phase = tl.program_id(1)
    group = tl.program_id(2)
    ad, ah, aw = anchor // 4, anchor // 2 % 2, anchor % 2
    rd, rh, rw = phase // 4, phase // 2 % 2, phase % 2
    lanes = tl.arange(0, OC * CI)
    if (ad <= rd) & (ah <= rh) & (aw <= rw):
        kd, kh, kw = 1 + rd - 2 * ad, 1 + rh - 2 * ah, 1 + rw - 2 * aw
        tap = (kd * 3 + kh) * 3 + kw
        values = tl.load(W + ((tap * G + group) * PO) * CI + lanes)
    else:
        values = tl.full((OC * CI,), 0, Shared.dtype.element_ty)
    target = ((anchor * G + group) * 8 + phase) * OC * CI
    tl.store(Shared + target + lanes, values)


@libentry()
@triton.jit(do_not_specialize=["G", "SP", "Q", "WP", "DP"])
def _shared_phase_dot(
    X,
    W,
    Y,
    CI: tl.constexpr,
    OC: tl.constexpr,
    G,
    SP,
    Q,
    WP,
    DP,
    BN: tl.constexpr,
):
    position = tl.program_id(0) * BN + tl.arange(0, BN)
    image_group = tl.program_id(1)
    group = image_group % G
    out = tl.arange(0, 8 * OC)
    channel = tl.arange(0, CI)
    acc = tl.zeros((8 * OC, BN), tl.float32)
    # The eight input anchors are shared by all output phases.
    for i in range(8):
        delta = (i // 4) * DP + (i // 2 % 2) * WP + i % 2
        off = position + delta
        a = tl.load(
            W + ((i * G + group) * (8 * OC) + out[:, None]) * CI + channel[None, :]
        )
        b = tl.load(X + (image_group * CI + channel[:, None]) * SP + off[None, :])
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(
        Y + (image_group * 8 * OC + out[:, None]) * Q + position[None, :],
        acc.to(Y.dtype.element_ty),
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "OC",
        "PO",
        "G",
        "Q",
        "OH",
        "OW",
        "OD",
        "XP",
        "XD",
        "BIAS_STRIDE",
    ]
)
def _extract_output(
    X,
    Bias,
    Y,
    OC,
    PO,
    G,
    Q,
    OH,
    OW,
    OD,
    XP,
    XD,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    FD: tl.constexpr,
    FH: tl.constexpr,
    FW: tl.constexpr,
    BIAS_STRIDE,
    HAS_BIAS: tl.constexpr,
    BR: tl.constexpr,
    BW: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    channel = tl.program_id(1)
    batch_group = channel // OC
    ch = channel % OC
    d = row // OH
    h = row % OH
    w = tl.arange(0, BW)
    valid = (d < OD)[:, None] & (w < OW)[None, :]
    phase = ((d % SD * FH + h % SH) * FW)[:, None] + (w % SW)[None, :]
    spatial = (d // SD * XD + h // SH * XP)[:, None] + (w // SW)[None, :]
    value = tl.load(
        X + ((batch_group * FD * FH * FW + phase) * PO + ch) * Q + spatial,
        mask=valid,
        other=0,
    )
    if HAS_BIAS:
        bias = tl.load(Bias + (channel % (G * OC)) * BIAS_STRIDE)
        value = value.to(tl.float32) + bias.to(tl.float32)
    tl.store(
        Y + ((channel * OD * OH + row[:, None]) * OW + w[None, :]),
        value.to(Y.dtype.element_ty),
        mask=valid,
    )


@libentry()
@triton.jit(do_not_specialize=["ID", "OC", "PAD_OC", "GROUPS", "Q", "BIAS_STRIDE"])
def _write_stride_two(
    Phases,
    Bias,
    Output,
    OC,
    PAD_OC,
    GROUPS,
    Q,
    ID,
    IH: tl.constexpr,
    IW: tl.constexpr,
    BIAS_STRIDE,
    HAS_BIAS: tl.constexpr,
):
    OD = 2 * ID - 1
    OH: tl.constexpr = 2 * IH - 1
    OW: tl.constexpr = 2 * IW - 1
    od = tl.program_id(0)
    output_channel = tl.program_id(1)
    group_image = output_channel // OC
    phase = od % 2 * 4
    lane = tl.arange(0, IH * IW)
    plane = od // 2 * (IH * IW)
    source = Phases + ((group_image * 8 + phase) * PAD_OC + output_channel % OC) * Q
    phase_offset = PAD_OC * Q
    a = tl.load(source + plane + lane).reshape((IH, IW))
    b = tl.load(source + phase_offset + plane + lane).reshape((IH, IW))
    c = tl.load(source + 2 * phase_offset + plane + lane).reshape((IH, IW))
    d = tl.load(source + 3 * phase_offset + plane + lane).reshape((IH, IW))
    even = tl.interleave(a, b)
    odd = tl.interleave(c, d)
    if HAS_BIAS:
        bias = tl.load(Bias + output_channel % (OC * GROUPS) * BIAS_STRIDE).to(
            tl.float32
        )
        even = even.to(tl.float32) + bias
        odd = odd.to(tl.float32) + bias
    dest = Output + (output_channel * OD + od) * OH * OW
    # The two stores own alternating rows in one output plane. Keeping the
    # interleave on width avoids a second layout conversion for odd dimensions.
    even_rows = tl.make_block_ptr(
        dest,
        ((OH + 1) // 2, OW),
        (2 * OW, 1),
        (0, 0),
        (IH, 2 * IW),
        (1, 0),
    )
    odd_rows = tl.make_block_ptr(
        dest + OW,
        (OH // 2, OW),
        (2 * OW, 1),
        (0, 0),
        (IH, 2 * IW),
        (1, 0),
    )
    tl.store(even_rows, even.to(Output.dtype.element_ty), boundary_check=(0, 1))
    tl.store(odd_rows, odd.to(Output.dtype.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit(
    do_not_specialize=[
        "G",
        "PC",
        "PO",
        "OC",
        "SP",
        "Q",
        "XP",
        "XD",
        "LD",
        "LH",
        "LW",
        "OUT_VOLUME",
    ]
)
def _merged_taps(
    X,
    W,
    Y,
    G,
    PC,
    PO,
    OC,
    SP,
    Q,
    XP,
    XD,
    LD,
    LH,
    LW,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    TAPS: tl.constexpr,
    PAD_TAPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    OUT_VOLUME,
    DIRECT: tl.constexpr,
):
    p = tl.program_id(0) * BN + tl.arange(0, BN)
    oc = tl.program_id(1) * BM + tl.arange(0, BM)
    image_group = tl.program_id(2)
    grp = image_group % G
    r = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(PAD_TAPS * PC // BK):
        k = block * BK + r
        tap = tl.minimum(k // PC, TAPS - 1)
        d = LD + PD - tap // (KH * KW)
        h = LH + PH - tap // KW % KH
        w = LW + PW - tap % KW
        xrow = (image_group * PC + k % PC) * SP + (d * XD + h * XP + w)
        a = tl.load(W + ((grp * PO + oc[:, None]) * PAD_TAPS * PC + k[None, :]))
        b = tl.load(X + xrow[:, None] + p[None, :])
        acc = tl.dot(a, b, acc, input_precision="ieee")
    if DIRECT:
        index = (image_group * OC + oc[:, None]) * OUT_VOLUME + p[None, :]
        tl.store(
            Y + index,
            acc.to(Y.dtype.element_ty),
            mask=(oc < OC)[:, None] & (p < OUT_VOLUME)[None, :],
        )
    else:
        tl.store(
            Y + (image_group * PO + oc[:, None]) * Q + p[None, :],
            acc.to(Y.dtype.element_ty),
        )


def _axis_geometry(length, out, kernel, stride, pad):
    phases = min(out, stride)
    extent = triton.cdiv(out, stride)
    shifts = [
        (r + pad - tap) // stride
        for r in range(phases)
        for tap in range((r + pad) % stride, kernel, stride)
    ]
    if not shifts:
        return phases, extent, 0, length, 0, False
    low = max(0, -min(shifts))
    high = max(shifts)
    last = max(
        (out - 1 - r) // stride + (r + pad - tap) // stride
        for r in range(phases)
        for tap in range((r + pad) % stride, kernel, stride)
    )
    return (
        phases,
        extent,
        low,
        max(length + low, last + low + 1),
        high + low,
        (min(shifts) >= 0 and last < length),
    )


def launch_affine(
    input,
    weight,
    bias,
    output,
    input_shape,
    output_shape,
    kernel_shape,
    stride,
    padding,
    groups,
    cin,
    cout,
    batch,
):
    compact = stride == (1, 1, 1) and padding == (0, 0, 0) and bias is None
    axes = [
        _axis_geometry(length, out, k, s, p)
        for length, out, k, s, p in zip(
            input_shape, output_shape, kernel_shape, stride, padding
        )
    ]
    phases, extent, low, padded_shape, high, no_padding = zip(*axes)
    pc = triton.cdiv(cin, 16) * 16
    po = triton.cdiv(cout, 16) * 16
    bm, bn, bk = (32 if po % 32 == 0 else 16), 128, (32 if pc % 32 == 0 else 16)
    if compact and cin == 16 and cout == 32 and input.dtype != torch.float32:
        bn = 256
    use_input = pc == cin and all(no_padding)
    promote = (
        use_input
        and stride == (2, 2, 2)
        and groups > 1
        and cin == 16
        and input.dtype in (torch.float16, torch.bfloat16)
    )
    operand_dtype = torch.float32 if promote else input.dtype
    if compact:
        # Right-width/height overflow wraps into the next row/plane's zero prefix.
        # The only overflow that reaches beyond the volume uses the zero tail.
        _, hp, wp = output_shape
    else:
        _, hp, wp = input_shape if use_input else padded_shape
    dp = hp * wp
    qd, qh, qw = extent
    q = triton.cdiv((qd - 1) * dp + (qh - 1) * wp + qw, bn) * bn
    last_tap = high[0] * dp + high[1] * wp + high[2]
    taps = math.prod(kernel_shape)
    merge = stride == (1, 1, 1) and not use_input
    merged_k = 64
    padded_taps = triton.cdiv(taps, merged_k // pc) * (merged_k // pc) if merge else 0
    weight_shape = (groups, po, padded_taps, pc) if merge else (taps, groups, po, pc)
    packed_weight = torch.empty(weight_shape, dtype=operand_dtype, device=weight.device)
    od, oh, ow = output_shape
    row_tile = 8
    stride_two = (
        stride == (2, 2, 2)
        and padding == (1, 1, 1)
        and tuple(kernel_shape) == (3, 3, 3)
        and all(o == 2 * i - 1 for o, i in zip(output_shape, input_shape))
        and all(f == 2 for f in phases)
        and wp == input_shape[2]
        and hp == input_shape[1]
        and wp == triton.next_power_of_2(wp)
        and hp == triton.next_power_of_2(hp)
    )
    direct = 2 if compact else 0
    shared_phases = stride_two and use_input and cout == 8
    raw_space = math.prod(input_shape)
    sp = (
        raw_space
        if use_input and not shared_phases
        else triton.cdiv(q + last_tap, 32) * 32
    )
    depth, height, width = input_shape
    bd = min(8, triton.next_power_of_2(depth))
    bh, bw = triton.next_power_of_2(height), triton.next_power_of_2(width)
    halo_tiles = triton.cdiv(depth, bd)
    check_halo_input = merge and padded_taps != taps
    input_tiles = triton.cdiv(sp, 1024) if shared_phases else halo_tiles
    check_finite = not stride_two or shared_phases
    weight_flags = (
        torch.empty(
            (groups, (pc // 8) * (po // 4)), device=input.device, dtype=torch.int32
        )
        if check_finite
        else None
    )
    input_flags = (
        torch.empty(
            (batch * groups, cin * input_tiles),
            device=input.device,
            dtype=torch.int32,
        )
        if shared_phases or check_halo_input
        else None
    )
    if not use_input or shared_phases:
        packed = torch.empty(
            (batch, groups, pc, sp), dtype=operand_dtype, device=input.device
        )
    elif promote:
        packed = torch.empty(input.shape, dtype=operand_dtype, device=input.device)
    else:
        packed = input
    tmp_channels = cout if shared_phases else po
    tmp = (
        output
        if compact
        else torch.empty(
            (batch, groups, math.prod(phases), tmp_channels, q),
            dtype=torch.float32 if bias is not None else output.dtype,
            device=output.device,
        )
    )
    with torch_device_fn.device(input.device):
        if shared_phases:
            _extend_dense_input[(triton.cdiv(sp, 1024), batch * groups * cin)](
                input,
                packed,
                input_flags,
                raw_space,
                sp,
                1024,
            )
        elif not use_input:
            _memset_kernel[(triton.cdiv(packed.numel(), 4096),)](
                packed,
                packed.numel(),
                BLOCK=4096,
            )
            _copy_halo_interior[(halo_tiles, batch * groups * cin)](
                input,
                packed,
                input_flags if check_halo_input else output,
                depth,
                height,
                width,
                *low,
                dp,
                wp,
                sp,
                cin,
                pc,
                bd,
                bh,
                bw,
                depth % bd == 0 and height == bh and width == bw,
                check_halo_input,
            )
        elif promote:
            _cast_dense_input[(triton.cdiv(input.numel(), 4096),)](
                input,
                packed,
                input.numel(),
                4096,
            )
        _pack_weights[(pc // 8, po // 4, groups)](
            weight,
            packed_weight,
            weight_flags if check_finite else output,
            cin,
            cout,
            pc,
            po,
            groups,
            taps,
            8,
            4,
            triton.next_power_of_2(max(taps, padded_taps)),
            padded_taps,
            merge,
            check_finite,
        )
        if shared_phases:
            shared = torch.empty(
                (8, groups, 8 * cout, cin),
                dtype=operand_dtype,
                device=weight.device,
            )
            _pack_shared_phases[(8, 8, groups)](
                packed_weight, shared, cin, cout, po, groups
            )
            _shared_phase_dot[(q // bn, batch * groups)](
                packed,
                shared,
                tmp,
                cin,
                cout,
                groups,
                sp,
                q,
                wp,
                dp,
                bn,
            )
        elif merge:
            _merged_taps[(q // bn, po // bm, batch * groups)](
                packed,
                packed_weight,
                tmp,
                groups,
                pc,
                po,
                cout,
                sp,
                q,
                wp,
                dp,
                *low,
                *padding,
                *kernel_shape,
                taps,
                padded_taps,
                bm,
                bn,
                merged_k,
                od * oh * ow,
                compact,
            )
        else:
            _affine_dot[(q // bn, po // bm, batch * groups * math.prod(phases))](
                packed,
                packed_weight,
                tmp,
                groups,
                pc,
                po,
                q,
                sp,
                wp,
                dp,
                *low,
                *stride,
                *padding,
                *kernel_shape,
                *phases,
                bm,
                bn,
                bk,
                use_input,
                direct,
                cout,
                od,
                oh,
                ow,
            )
        if compact:
            return weight_flags, input_flags
        bias_pointer = output if bias is None else bias
        bias_stride = 0 if bias is None else bias.stride(0)
        if stride_two:
            _write_stride_two[(od, batch * groups * cout)](
                tmp,
                bias_pointer,
                output,
                cout,
                tmp_channels,
                groups,
                q,
                *input_shape,
                bias_stride,
                bias is not None,
            )
        else:
            _extract_output[(triton.cdiv(od * oh, row_tile), batch * groups * cout)](
                tmp,
                bias_pointer,
                output,
                cout,
                po,
                groups,
                q,
                oh,
                ow,
                od,
                wp,
                dp,
                *stride,
                *phases,
                bias_stride,
                bias is not None,
                row_tile,
                triton.next_power_of_2(ow),
            )
    return weight_flags, input_flags
