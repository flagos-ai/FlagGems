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

from ._conv_transpose3d_affine import launch_affine

logger = logging.getLogger(__name__)
_MAX_GRID = 65535
_MAX_COLUMN_BYTES = 64 << 20


@libentry()
@triton.jit(
    do_not_specialize=[
        "ID",
        "IH",
        "IW",
        "CIN",
        "COUT",
        "GROUPS",
        "WI",
        "WO",
        "WD",
        "WH",
        "WW",
        "XN",
        "XC",
        "XD",
        "XH",
        "XW",
    ]
)
def _conv_transpose3d_columns(
    X,
    W,
    Columns,
    ID,
    IH,
    IW,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    X_DENSE: tl.constexpr,
    W_DENSE: tl.constexpr,
):
    SPACE = ID * IH * IW
    TAPS: tl.constexpr = KD * KH * KW
    FILTERS = COUT * TAPS
    SP_TILES = tl.cdiv(SPACE, BN)
    pid = tl.program_id(0)
    batch_group = tl.program_id(1)
    batch = batch_group // GROUPS
    group = batch_group % GROUPS
    p = pid % SP_TILES * BN + tl.arange(0, BN)
    f = pid // SP_TILES * BM + tl.arange(0, BM)

    if X_DENSE:
        input_offset = p
    else:
        input_offset = p // (IH * IW) * XD + p // IW % IH * XH + p % IW * XW
    if W_DENSE:
        weight_offset = f
    else:
        weight_offset = (
            f // TAPS * WO + f // (KH * KW) % KD * WD + f // KW % KH * WH + f % KW * WW
        )
    acc = tl.zeros((BM, BN), tl.float32)
    for tile_k in range(tl.cdiv(CIN, BK)):
        c = tile_k * BK + tl.arange(0, BK)
        ic = group * CIN + c
        a = tl.load(
            W + ic[None, :] * WI + weight_offset[:, None],
            mask=(f < FILTERS)[:, None] & (c < CIN)[None, :],
            other=0,
        )
        b = tl.load(
            X + batch * XN + ic[:, None] * XC + input_offset[None, :],
            mask=(c < CIN)[:, None] & (p < SPACE)[None, :],
            other=0,
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    destination = Columns + (batch_group * FILTERS + f[:, None]) * SPACE + p[None, :]
    tl.store(destination, acc, mask=(f < FILTERS)[:, None] & (p < SPACE)[None, :])


@libentry()
@triton.jit(
    do_not_specialize=[
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
        "COUT",
        "GROUPS",
        "BIAS_STRIDE",
    ]
)
def _conv_transpose3d_fold(
    Columns,
    Bias,
    Y,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DD: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    COUT,
    GROUPS,
    BIAS_STRIDE,
    HAS_BIAS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    VOLUME = OD * OH * OW
    TAPS: tl.constexpr = KD * KH * KW
    SPACE = ID * IH * IW
    spatial_tile = tl.program_id(0)
    output_channel = tl.program_id(1)
    out = spatial_tile * BLOCK_P + tl.arange(0, BLOCK_P)
    tap = tl.arange(0, BLOCK_T)
    od = out // (OH * OW)
    oh = out // OW % OH
    ow = out % OW
    kd = tap // (KH * KW)
    kh = tap // KW % KH
    kw = tap % KW
    zd = od[None, :] + PD - kd[:, None] * DD
    zh = oh[None, :] + PH - kh[:, None] * DH
    zw = ow[None, :] + PW - kw[:, None] * DW
    d, h, w = zd // SD, zh // SH, zw // SW
    valid = (
        (tap < TAPS)[:, None]
        & (out < VOLUME)[None, :]
        & (d >= 0)
        & (d < ID)
        & (h >= 0)
        & (h < IH)
        & (w >= 0)
        & (w < IW)
    )
    if SD > 1 or SH > 1 or SW > 1:
        valid &= (zd % SD == 0) & (zh % SH == 0) & (zw % SW == 0)
    offset = (output_channel * TAPS + tap[:, None]) * SPACE + (d * IH + h) * IW + w
    values = tl.load(Columns + offset, mask=valid, other=0)
    out_value = tl.sum(values, 0)
    if HAS_BIAS:
        bias = tl.load(Bias + (output_channel % (COUT * GROUPS)) * BIAS_STRIDE)
        out_value += bias.to(tl.float32)
    tl.store(Y + output_channel * VOLUME + out, out_value, mask=out < VOLUME)


@libentry()
@triton.jit(
    do_not_specialize=[
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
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
        "BATCH",
        "CIN",
        "COUT",
        "GROUPS",
        "BIAS_STRIDE",
    ]
)
def _conv_transpose3d_bounded(
    X,
    W,
    Bias,
    Y,
    WeightFlags,
    InputFlags,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DD: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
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
    BATCH,
    CIN,
    COUT,
    GROUPS,
    BIAS_STRIDE,
    HAS_BIAS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WEIGHT_TILES: tl.constexpr,
    INPUT_TILES: tl.constexpr,
    INPUT_FLAG_BLOCK: tl.constexpr,
):
    VOLUME = OD * OH * OW
    SPATIAL_TILES = tl.cdiv(VOLUME, BLOCK_P)
    TAPS: tl.constexpr = KD * KH * KW
    if WEIGHT_TILES:
        image_group = tl.program_id(1)
        group = image_group % GROUPS
        wf = tl.load(WeightFlags + group * WEIGHT_TILES + tl.arange(0, WEIGHT_TILES))
        needs_work = tl.max(wf, 0) != 0
        if INPUT_TILES:
            offset = tl.arange(0, INPUT_FLAG_BLOCK)
            flags = tl.load(
                InputFlags + image_group * INPUT_TILES + offset,
                offset < INPUT_TILES,
                other=0,
            )
            needs_work |= tl.max(flags, 0) != 0
        first = image_group * COUT * SPATIAL_TILES + tl.program_id(0)
        stop = (image_group + 1) * COUT * SPATIAL_TILES
    else:
        needs_work = True
        first = tl.program_id(0)
        stop = BATCH * GROUPS * COUT * SPATIAL_TILES
    if needs_work:
        for tile in range(first, stop, tl.num_programs(0)):
            pos = (tile % SPATIAL_TILES).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
            channel = tile // SPATIAL_TILES
            batch = channel // (COUT * GROUPS)
            group = channel // COUT % GROUPS
            oc = channel % COUT
            od = pos // (OH * OW)
            oh = pos // OW % OH
            ow = pos % OW
            acc = tl.zeros((BLOCK_P,), tl.float32)
            for chunk in range(tl.cdiv(CIN * TAPS, BLOCK_K)):
                reduction = chunk * BLOCK_K + tl.arange(0, BLOCK_K)
                ic = reduction // TAPS
                kd = reduction // (KH * KW) % KD
                kh = reduction // KW % KH
                kw = reduction % KW
                zd = od[None, :] + PD - kd[:, None] * DD
                zh = oh[None, :] + PH - kh[:, None] * DH
                zw = ow[None, :] + PW - kw[:, None] * DW
                d, h, w = zd // SD, zh // SH, zw // SW
                valid = (
                    (ic < CIN)[:, None]
                    & (pos < VOLUME)[None, :]
                    & (d >= 0)
                    & (d < ID)
                    & (h >= 0)
                    & (h < IH)
                    & (w >= 0)
                    & (w < IW)
                )
                if SD > 1 or SH > 1 or SW > 1:
                    valid &= (zd % SD == 0) & (zh % SH == 0) & (zw % SW == 0)
                c = group.to(tl.int64) * CIN + ic
                address = (
                    batch.to(tl.int64) * XN + c[:, None] * XC + d * XD + h * XH + w * XW
                )
                x = tl.load(X + address, mask=valid, other=0).to(tl.float32)
                filter_offset = (
                    c * WI + oc.to(tl.int64) * WO + kd * WD + kh * WH + kw * WW
                )
                f = tl.load(W + filter_offset, mask=ic < CIN, other=0).to(tl.float32)
                acc += tl.sum(tl.where(valid, x * f[:, None], 0.0), 0)
            if HAS_BIAS:
                acc += tl.load(Bias + (channel % (COUT * GROUPS)) * BIAS_STRIDE).to(
                    tl.float32
                )
            tl.store(
                Y + channel.to(tl.int64) * VOLUME + pos,
                acc.to(Y.dtype.element_ty),
                mask=pos < VOLUME,
            )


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
    """Apply grouped 3D transposed convolution on Ascend."""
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
    stride_one = stride == (1, 1, 1)
    kernel_3 = tuple(kernel_shape) == (3, 3, 3)
    compact = stride_one and padding == (0, 0, 0) and min(cin, c_out) >= 16
    grouped = (
        stride_one
        and padding == (1, 1, 1)
        and kernel_3
        and cin == c_out == 8
        and groups > 1
    )
    phase_aligned = (
        stride == (2, 2, 2)
        and padding == (1, 1, 1)
        and output_padding == (0, 0, 0)
        and kernel_3
        and cin in (16, 32)
        and c_out in (8, 16)
        and all(s == triton.next_power_of_2(s) for s in input_shape[1:])
    )
    fast = (
        (compact or grouped or phase_aligned)
        and input.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and bias is None
        and input.is_contiguous()
        and weight.is_contiguous()
        and dilation == (1, 1, 1)
        and max(kernel_shape) <= 3
        and min(input_shape) >= 8
        and max(*input_shape, *output_shape) <= 32
        and cin <= 32
        and c_out <= 32
        and batch * out_channels <= 512
    )
    weight_flags = input_flags = None
    if fast:
        weight_flags, input_flags = launch_affine(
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
            c_out,
            batch,
        )
        if weight_flags is None:
            return output
    input_volume = math.prod(input_shape)
    out_volume = math.prod(output_shape)
    taps = math.prod(kernel_shape)
    input_strides = input.stride() if batched else (0, *input.stride())
    bm, bn, bk = 16, 128, 32
    block_p = 64
    columns_tiles = triton.cdiv(c_out * taps, bm) * triton.cdiv(input_volume, bn)
    fold_tiles = triton.cdiv(out_volume, block_p)
    bias_pointer = input if bias is None else bias
    bias_stride = 0 if bias is None else bias.stride(0)
    with torch_device_fn.device(input.device):
        if (
            fast
            or batch * out_channels * taps * input_volume * 4 > _MAX_COLUMN_BYTES
            or max(columns_tiles * batch * groups, fold_tiles * batch * out_channels)
            > _MAX_GRID
        ):
            # Nonfinite operands can interact with synthetic padding in a Cube tile.
            # The fallback recomputes the affected image-group using valid terms.
            weight_tiles = weight_flags.shape[1] if weight_flags is not None else 0
            input_tiles = input_flags.shape[1] if input_flags is not None else 0
            grid = (
                (min(8, fold_tiles * c_out), batch * groups)
                if fast
                else (min(fold_tiles * batch * out_channels, _MAX_GRID),)
            )
            _conv_transpose3d_bounded[grid](
                input,
                weight,
                bias_pointer,
                output,
                weight_flags if weight_tiles else input,
                input_flags if input_tiles else input,
                *input_shape,
                *output_shape,
                *kernel_shape,
                *stride,
                *padding,
                *dilation,
                *input_strides,
                *weight.stride(),
                batch,
                cin,
                c_out,
                groups,
                bias_stride,
                bias is not None,
                block_p,
                16,
                weight_tiles,
                input_tiles,
                triton.next_power_of_2(max(input_tiles, 1)),
            )
            return output
        columns = torch.empty(
            (batch, out_channels, taps, input_volume),
            device=input.device,
            dtype=torch.float32,
        )
        _conv_transpose3d_columns[(columns_tiles, batch * groups)](
            input,
            weight,
            columns,
            *input_shape,
            *kernel_shape,
            cin,
            c_out,
            groups,
            *input_strides,
            *weight.stride(),
            bm,
            bn,
            bk,
            input.is_contiguous(),
            weight.is_contiguous(),
        )
        _conv_transpose3d_fold[(fold_tiles, batch * out_channels)](
            columns,
            bias_pointer,
            output,
            *input_shape,
            *output_shape,
            *kernel_shape,
            *stride,
            *padding,
            *dilation,
            c_out,
            groups,
            bias_stride,
            bias is not None,
            block_p,
            triton.next_power_of_2(taps),
        )
    return output
