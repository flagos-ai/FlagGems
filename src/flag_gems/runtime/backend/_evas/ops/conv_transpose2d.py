"""Phase-split tiled tl.dot transposed 2D convolution for EVAS.

Splits output width by stride phase (ow = q_w * SW + phase) so that:
- Spatial validity ((oh + PH - kh * DH) % SH == 0 and phase modulo SW == 0)
  is checked once as scalar control flow, skipping invalid (kh, kw) taps.
- Input X tiles [BLOCK_CI, BLOCK_QW] and pre-packed weight tiles
  [BLOCK_CO, BLOCK_CI] are 100% unit-stride 2D DMA loads (zero GATHER_MD).
- Accumulation runs on the EPOCH100 MMU via tl.dot(..., allow_tf32=False).
- Batch dimension N is placed on the outermost grid axis pid(2) to unlock
  FlagTree automatic local dual-die execution when N > 1.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.conv_transpose2d import _pair
from flag_gems.runtime import torch_device_fn

from ..utils.double_die import copy_to_die, is_double_die_enabled
from ..utils.entry import libentry

logger = logging.getLogger(__name__)

_GENERAL_TRITON_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@libentry()
@triton.jit
def _pad_left_w_kernel(
    X,
    X_PAD,
    CI,
    IH,
    IW,
    PAD_LEFT: tl.constexpr,
    BLOCK_PAD: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_ch = tl.program_id(1)
    pid_n = tl.program_id(2)

    iw_pad = IW + PAD_LEFT
    in_row = X + (pid_n * (CI * IH) + pid_ch) * IW
    out_row = X_PAD + (pid_n * (CI * IH) + pid_ch) * iw_pad

    if pid_w == 0:
        pad_offs = tl.arange(0, BLOCK_PAD)
        tl.store(
            out_row + pad_offs,
            tl.zeros((BLOCK_PAD,), dtype=X.dtype.element_ty),
            mask=pad_offs < PAD_LEFT,
        )

    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w_offs < IW
    vals = tl.load(in_row + w_offs, mask=mask, other=0.0)
    tl.store(out_row + PAD_LEFT + w_offs, vals, mask=mask)


@libentry()
@triton.jit
def _conv_transpose2d_sw1_kernel(
    X,
    W_PACKED,
    B,
    Y,
    CI,
    CIG,
    IH,
    IW_PAD,
    COG,
    CO,
    OH,
    OW,
    KH,
    KW,
    SH,
    PH,
    PW,
    DH,
    DW,
    PAD_LEFT,
    NUM_CO_BLOCKS,
    NUM_QW_BLOCKS,
    HAS_BIAS: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_QW: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    oh = tl.program_id(1)
    n = tl.program_id(2)

    qw_blk = pid_0 % NUM_QW_BLOCKS
    tmp = pid_0 // NUM_QW_BLOCKS
    co_blk = tmp % NUM_CO_BLOCKS
    group = tmp // NUM_CO_BLOCKS

    co_offs = co_blk * BLOCK_CO + tl.arange(0, BLOCK_CO)
    co_mask = co_offs < COG
    q_base = qw_blk * BLOCK_QW
    ow_offs = q_base + tl.arange(0, BLOCK_QW)
    ow_mask = ow_offs < OW

    acc = tl.zeros((BLOCK_CO, BLOCK_QW), dtype=tl.float32)
    x_ci_stride = IH * IW_PAD
    x_group_base = X + (n * CI + group * CIG) * x_ci_stride

    for kh in range(KH):
        src_h = oh + PH - kh * DH
        if src_h >= 0:
            if src_h % SH == 0:
                ih = src_h // SH
                if ih < IH:
                    x_ih_ptr = x_group_base + ih * IW_PAD
                    for kw in range(KW):
                        iw_pad_start = q_base + PW - kw * DW + PAD_LEFT
                        if iw_pad_start < IW_PAD:
                            if iw_pad_start + BLOCK_QW > PAD_LEFT:
                                iw_pad_offs = iw_pad_start + tl.arange(0, BLOCK_QW)
                                iw_mask = iw_pad_offs < IW_PAD
                                w_khkw_ptr = W_PACKED + (
                                    (group * KH + kh) * KW + kw
                                ) * (COG * CIG)
                                for ci_start in range(0, CIG, BLOCK_CI):
                                    ci_offs = ci_start + tl.arange(0, BLOCK_CI)
                                    ci_mask = ci_offs < CIG
                                    w_blk = tl.load(
                                        w_khkw_ptr
                                        + co_offs[:, None] * CIG
                                        + ci_offs[None, :],
                                        mask=co_mask[:, None] & ci_mask[None, :],
                                        other=0.0,
                                    )
                                    x_blk = tl.load(
                                        x_ih_ptr
                                        + ci_offs[:, None] * x_ci_stride
                                        + iw_pad_offs[None, :],
                                        mask=ci_mask[:, None] & iw_mask[None, :],
                                        other=0.0,
                                    )
                                    acc += tl.dot(
                                        w_blk,
                                        x_blk,
                                        out_dtype=tl.float32,
                                        allow_tf32=False,
                                    )

    if HAS_BIAS:
        bias_vals = tl.load(B + group * COG + co_offs, mask=co_mask, other=0.0).to(
            tl.float32
        )
        acc += bias_vals[:, None]

    y_oh_ptr = Y + ((n * CO + group * COG) * OH + oh) * OW
    tl.store(
        y_oh_ptr + co_offs[:, None] * (OH * OW) + ow_offs[None, :],
        acc.to(Y.dtype.element_ty),
        mask=co_mask[:, None] & ow_mask[None, :],
    )


@libentry()
@triton.jit
def _conv_transpose2d_sw2_kernel(
    X,
    W_PACKED,
    B,
    Y,
    CI,
    CIG,
    IH,
    IW_PAD,
    COG,
    CO,
    OH,
    OW,
    KH,
    KW,
    SH,
    PH,
    PW,
    DH,
    DW,
    PAD_LEFT,
    W_SHIFT_BLOCKS,
    NUM_CO_BLOCKS,
    NUM_QW_BLOCKS,
    HAS_BIAS: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_QW: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    oh = tl.program_id(1)
    n = tl.program_id(2)

    qw_blk = pid_0 % NUM_QW_BLOCKS
    tmp = pid_0 // NUM_QW_BLOCKS
    co_blk = tmp % NUM_CO_BLOCKS
    group = tmp // NUM_CO_BLOCKS

    co_offs = co_blk * BLOCK_CO + tl.arange(0, BLOCK_CO)
    co_mask = co_offs < COG
    q_base = qw_blk * BLOCK_QW

    acc0 = tl.zeros((BLOCK_CO, BLOCK_QW), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_CO, BLOCK_QW), dtype=tl.float32)
    x_ci_stride = IH * IW_PAD
    x_group_base = X + (n * CI + group * CIG) * x_ci_stride

    for kh in range(KH):
        src_h = oh + PH - kh * DH
        if src_h >= 0:
            if src_h % SH == 0:
                ih = src_h // SH
                if ih < IH:
                    x_ih_ptr = x_group_base + ih * IW_PAD
                    for kw in range(KW):
                        shifted0 = PW - kw * DW + W_SHIFT_BLOCKS * 2
                        is_phase0 = (shifted0 % 2) == 0
                        iw_delta = (
                            (shifted0 // 2 - W_SHIFT_BLOCKS)
                            if is_phase0
                            else ((shifted0 + 1) // 2 - W_SHIFT_BLOCKS)
                        )
                        iw_pad_start = q_base + iw_delta + PAD_LEFT
                        if iw_pad_start < IW_PAD:
                            if iw_pad_start + BLOCK_QW > PAD_LEFT:
                                iw_pad_offs = iw_pad_start + tl.arange(0, BLOCK_QW)
                                iw_mask = iw_pad_offs < IW_PAD
                                w_khkw_ptr = W_PACKED + (
                                    (group * KH + kh) * KW + kw
                                ) * (COG * CIG)
                                for ci_start in range(0, CIG, BLOCK_CI):
                                    ci_offs = ci_start + tl.arange(0, BLOCK_CI)
                                    ci_mask = ci_offs < CIG
                                    w_blk = tl.load(
                                        w_khkw_ptr
                                        + co_offs[:, None] * CIG
                                        + ci_offs[None, :],
                                        mask=co_mask[:, None] & ci_mask[None, :],
                                        other=0.0,
                                    )
                                    x_blk = tl.load(
                                        x_ih_ptr
                                        + ci_offs[:, None] * x_ci_stride
                                        + iw_pad_offs[None, :],
                                        mask=ci_mask[:, None] & iw_mask[None, :],
                                        other=0.0,
                                    )
                                    prod = tl.dot(
                                        w_blk,
                                        x_blk,
                                        out_dtype=tl.float32,
                                        allow_tf32=False,
                                    )
                                    if is_phase0:
                                        acc0 += prod
                                    else:
                                        acc1 += prod

    out = tl.reshape(tl.join(acc0, acc1), (BLOCK_CO, 2 * BLOCK_QW))
    if HAS_BIAS:
        bias_vals = tl.load(B + group * COG + co_offs, mask=co_mask, other=0.0).to(
            tl.float32
        )
        out += bias_vals[:, None]

    ow_offs = 2 * q_base + tl.arange(0, 2 * BLOCK_QW)
    ow_mask = ow_offs < OW
    y_oh_ptr = Y + ((n * CO + group * COG) * OH + oh) * OW
    tl.store(
        y_oh_ptr + co_offs[:, None] * (OH * OW) + ow_offs[None, :],
        out.to(Y.dtype.element_ty),
        mask=co_mask[:, None] & ow_mask[None, :],
    )


@libentry()
@triton.jit
def _conv_transpose2d_phase_kernel(
    X,
    W_PACKED,
    B,
    Y_PHASE,
    CI,
    CIG,
    IH,
    IW_PAD,
    COG,
    CO,
    OH,
    QW_LEN,
    KH,
    KW,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    PAD_LEFT,
    W_SHIFT_BLOCKS,
    NUM_CO_BLOCKS,
    NUM_QW_BLOCKS,
    HAS_BIAS: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_QW: tl.constexpr,
    BLOCK_CI: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    oh = tl.program_id(1)
    n = tl.program_id(2)

    qw_blk = pid_0 % NUM_QW_BLOCKS
    tmp = pid_0 // NUM_QW_BLOCKS
    pw_phase = tmp % SW
    tmp = tmp // SW
    co_blk = tmp % NUM_CO_BLOCKS
    group = tmp // NUM_CO_BLOCKS

    co_offs = co_blk * BLOCK_CO + tl.arange(0, BLOCK_CO)
    co_mask = co_offs < COG
    q_base = qw_blk * BLOCK_QW
    qw_offs = q_base + tl.arange(0, BLOCK_QW)
    qw_mask = qw_offs < QW_LEN

    acc = tl.zeros((BLOCK_CO, BLOCK_QW), dtype=tl.float32)
    x_ci_stride = IH * IW_PAD
    x_group_base = X + (n * CI + group * CIG) * x_ci_stride

    for kh in range(KH):
        src_h = oh + PH - kh * DH
        if src_h >= 0:
            if src_h % SH == 0:
                ih = src_h // SH
                if ih < IH:
                    x_ih_ptr = x_group_base + ih * IW_PAD
                    for kw in range(KW):
                        shifted = pw_phase + PW - kw * DW + W_SHIFT_BLOCKS * SW
                        if (shifted % SW) == 0:
                            iw_delta = shifted // SW - W_SHIFT_BLOCKS
                            iw_pad_start = q_base + iw_delta + PAD_LEFT
                            if iw_pad_start < IW_PAD:
                                if iw_pad_start + BLOCK_QW > PAD_LEFT:
                                    iw_pad_offs = iw_pad_start + tl.arange(0, BLOCK_QW)
                                    iw_mask = iw_pad_offs < IW_PAD
                                    w_khkw_ptr = W_PACKED + (
                                        (group * KH + kh) * KW + kw
                                    ) * (COG * CIG)
                                    for ci_start in range(0, CIG, BLOCK_CI):
                                        ci_offs = ci_start + tl.arange(0, BLOCK_CI)
                                        ci_mask = ci_offs < CIG
                                        w_blk = tl.load(
                                            w_khkw_ptr
                                            + co_offs[:, None] * CIG
                                            + ci_offs[None, :],
                                            mask=co_mask[:, None] & ci_mask[None, :],
                                            other=0.0,
                                        )
                                        x_blk = tl.load(
                                            x_ih_ptr
                                            + ci_offs[:, None] * x_ci_stride
                                            + iw_pad_offs[None, :],
                                            mask=ci_mask[:, None] & iw_mask[None, :],
                                            other=0.0,
                                        )
                                        acc += tl.dot(
                                            w_blk,
                                            x_blk,
                                            out_dtype=tl.float32,
                                            allow_tf32=False,
                                        )

    if HAS_BIAS:
        bias_vals = tl.load(B + group * COG + co_offs, mask=co_mask, other=0.0).to(
            tl.float32
        )
        acc += bias_vals[:, None]

    # Y_PHASE shape: (N, CO, OH, SW, QW_LEN)
    y_co_stride = OH * SW * QW_LEN
    y_base = (
        Y_PHASE + (n * CO + group * COG) * y_co_stride + (oh * SW + pw_phase) * QW_LEN
    )
    tl.store(
        y_base + co_offs[:, None] * y_co_stride + qw_offs[None, :],
        acc.to(Y_PHASE.dtype.element_ty),
        mask=co_mask[:, None] & qw_mask[None, :],
    )


def _validate_conv_transpose2d_args(
    input,
    weight,
    bias,
    stride_h,
    stride_w,
    padding_h,
    padding_w,
    output_padding_h,
    output_padding_w,
    groups,
    dilation_h,
    dilation_w,
):
    if input.device.type != "lpu" or weight.device != input.device:
        return False
    if input.dim() != 4 or weight.dim() != 4:
        return False
    if not input.is_contiguous() or not weight.is_contiguous():
        return False
    if input.dtype not in _GENERAL_TRITON_DTYPES or weight.dtype != input.dtype:
        return False
    if bias is not None:
        if bias.device != input.device or bias.dtype != input.dtype:
            return False
        if bias.dim() != 1 or not bias.is_contiguous():
            return False
    if groups <= 0:
        raise RuntimeError("groups must be a positive integer")
    if stride_h <= 0 or stride_w <= 0:
        raise RuntimeError("non-positive stride is not supported")
    if dilation_h <= 0 or dilation_w <= 0:
        raise RuntimeError("dilation should be greater than zero")
    if padding_h < 0 or padding_w < 0:
        raise RuntimeError("negative padding is not supported")
    if output_padding_h < 0 or output_padding_w < 0:
        raise RuntimeError("negative output_padding is not supported")
    if output_padding_h >= stride_h and output_padding_h >= dilation_h:
        raise RuntimeError(
            "output padding must be smaller than either stride or dilation"
        )
    if output_padding_w >= stride_w and output_padding_w >= dilation_w:
        raise RuntimeError(
            "output padding must be smaller than either stride or dilation"
        )
    input_channels = input.shape[1]
    weight_input_channels = weight.shape[0]
    output_channels_per_group = weight.shape[1]
    weight_height = weight.shape[2]
    weight_width = weight.shape[3]
    if (
        input_channels <= 0
        or output_channels_per_group <= 0
        or weight_height <= 0
        or (weight_width <= 0)
    ):
        raise RuntimeError(
            "non-empty input channels and weight dimensions are required"
        )
    if input_channels != weight_input_channels:
        raise RuntimeError(
            "expected input channel dimension to match weight input channels"
        )
    if input_channels % groups != 0:
        raise RuntimeError("input channels must be divisible by groups")
    output_channels = output_channels_per_group * groups
    if bias is not None and bias.numel() != output_channels:
        raise RuntimeError("expected bias to have one element per output channel")
    input_height = input.shape[2]
    input_width = input.shape[3]
    output_height = (
        (input_height - 1) * stride_h
        - 2 * padding_h
        + dilation_h * (weight_height - 1)
        + output_padding_h
        + 1
    )
    output_width = (
        (input_width - 1) * stride_w
        - 2 * padding_w
        + dilation_w * (weight_width - 1)
        + output_padding_w
        + 1
    )
    if output_height <= 0 or output_width <= 0:
        raise RuntimeError("calculated output size is too small")
    return True


def _pad_left_width(x, pad_left, dual, double):
    n, ci, ih, iw = x.shape
    iw_pad = iw + pad_left
    if double:
        x_pad = torch.ops.lpu.empty_with_format(
            [n, ci, ih, iw_pad],
            dtype=x.dtype,
            device=x.device,
            split_dim=0 if dual else None,
            die_affinity=0,
        )
    else:
        x_pad = torch.empty((n, ci, ih, iw_pad), dtype=x.dtype, device=x.device)
    block_w = min(256, max(16, triton.next_power_of_2(iw)))
    block_pad = max(16, triton.next_power_of_2(pad_left))
    _pad_left_w_kernel[(triton.cdiv(iw, block_w), ci * ih, n)](
        x,
        x_pad,
        ci,
        ih,
        iw,
        PAD_LEFT=pad_left,
        BLOCK_PAD=block_pad,
        BLOCK_W=block_w,
        num_warps=1,
        num_stages=1,
    )
    return x_pad


def conv_transpose2d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    logger.debug("GEMS_EVAS CONV_TRANSPOSE2D")
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    oph, opw = _pair(output_padding)
    dh, dw = _pair(dilation)
    unbatched = input.dim() == 3
    double = is_double_die_enabled()
    if unbatched:
        # A 3D owner's split descriptor must not survive the unsqueeze as
        # stale 4D shard metadata. An unbatched input belongs to one die.
        if double:
            input = copy_to_die(input, 0)
        input = input.unsqueeze(0)
    input = input.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    valid = _validate_conv_transpose2d_args(
        input,
        weight,
        bias,
        sh,
        sw,
        ph,
        pw,
        oph,
        opw,
        groups,
        dh,
        dw,
    )
    if not valid:
        raise NotImplementedError(
            "Evas conv_transpose2d requires 3D or 4D LPU input and 4D LPU "
            "weight with matching float32, float16, or bfloat16 dtype"
        )
    n, ci, ih, iw = input.shape
    _, cog, kh, kw = weight.shape
    cig = ci // groups
    co = cog * groups
    oh = (ih - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    ow = (iw - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    dual = double and n > 1

    if n == 0:
        if double:
            output = torch.ops.lpu.empty_with_format(
                [n, co, oh, ow],
                dtype=input.dtype,
                device=input.device,
                split_dim=None,
                die_affinity=0,
            )
        else:
            output = torch.empty(
                (n, co, oh, ow), dtype=input.dtype, device=input.device
            )
        return output.squeeze(0) if unbatched else output

    # Pre-pack weight to [GROUPS, KH, KW, COG, CIG] so inner CIG loads are
    # unit-stride 2D DMA tiles. Pin small broadcast weights/bias to unsplit
    # single-die format so FlagTree local dual-die broadcasts them cleanly.
    w_packed = (
        weight.reshape(groups, cig, cog, kh, kw).permute(0, 3, 4, 2, 1).contiguous()
    )
    if double and w_packed.split_dim() != -1:
        w_packed = copy_to_die(w_packed, 0)
    if bias is not None and double and bias.split_dim() != -1:
        bias = copy_to_die(bias, 0)

    # Compute exact left padding along IW needed so all valid iw_pad >= 0.
    min_iw_delta = 0
    for kw_i in range(kw):
        for p_i in range(sw):
            src_w0 = p_i + pw - kw_i * dw
            if src_w0 % sw == 0:
                min_iw_delta = min(min_iw_delta, src_w0 // sw)
    pad_left = -min_iw_delta

    with torch_device_fn.device(input.device):
        x_buf = (
            _pad_left_width(input, pad_left, dual, double) if pad_left > 0 else input
        )
        iw_pad = iw + pad_left

        qw_len = triton.cdiv(ow, sw)
        block_co = min(64, max(16, triton.next_power_of_2(cog)))
        block_qw = min(64, max(16, triton.next_power_of_2(qw_len)))
        block_ci = min(64, max(16, triton.next_power_of_2(cig)))
        num_co_blocks = triton.cdiv(cog, block_co)
        num_qw_blocks = triton.cdiv(qw_len, block_qw)

        if sw == 1:
            if double:
                output = torch.ops.lpu.empty_with_format(
                    [n, co, oh, ow],
                    dtype=input.dtype,
                    device=input.device,
                    split_dim=0 if dual else None,
                    die_affinity=0,
                )
            else:
                output = torch.empty(
                    (n, co, oh, ow), dtype=input.dtype, device=input.device
                )
            _conv_transpose2d_sw1_kernel[
                (groups * num_co_blocks * num_qw_blocks, oh, n)
            ](
                x_buf,
                w_packed,
                bias,
                output,
                ci,
                cig,
                ih,
                iw_pad,
                cog,
                co,
                oh,
                ow,
                kh,
                kw,
                sh,
                ph,
                pw,
                dh,
                dw,
                pad_left,
                num_co_blocks,
                num_qw_blocks,
                HAS_BIAS=bias is not None,
                BLOCK_CO=block_co,
                BLOCK_QW=block_qw,
                BLOCK_CI=block_ci,
                num_warps=1,
                num_stages=1,
            )
        elif sw == 2:
            if double:
                output = torch.ops.lpu.empty_with_format(
                    [n, co, oh, ow],
                    dtype=input.dtype,
                    device=input.device,
                    split_dim=0 if dual else None,
                    die_affinity=0,
                )
            else:
                output = torch.empty(
                    (n, co, oh, ow), dtype=input.dtype, device=input.device
                )
            w_shift_blocks = (kw * dw + 1) // 2
            _conv_transpose2d_sw2_kernel[
                (groups * num_co_blocks * num_qw_blocks, oh, n)
            ](
                x_buf,
                w_packed,
                bias,
                output,
                ci,
                cig,
                ih,
                iw_pad,
                cog,
                co,
                oh,
                ow,
                kh,
                kw,
                sh,
                ph,
                pw,
                dh,
                dw,
                pad_left,
                w_shift_blocks,
                num_co_blocks,
                num_qw_blocks,
                HAS_BIAS=bias is not None,
                BLOCK_CO=block_co,
                BLOCK_QW=block_qw,
                BLOCK_CI=block_ci,
                num_warps=1,
                num_stages=1,
            )
        else:
            if double:
                y_phase = torch.ops.lpu.empty_with_format(
                    [n, co, oh, sw, qw_len],
                    dtype=input.dtype,
                    device=input.device,
                    split_dim=0 if dual else None,
                    die_affinity=0,
                )
            else:
                y_phase = torch.empty(
                    (n, co, oh, sw, qw_len), dtype=input.dtype, device=input.device
                )
            w_shift_blocks = (kw * dw + sw - 1) // sw
            _conv_transpose2d_phase_kernel[
                (groups * num_co_blocks * sw * num_qw_blocks, oh, n)
            ](
                x_buf,
                w_packed,
                bias,
                y_phase,
                ci,
                cig,
                ih,
                iw_pad,
                cog,
                co,
                oh,
                qw_len,
                kh,
                kw,
                sh,
                sw,
                ph,
                pw,
                dh,
                dw,
                pad_left,
                w_shift_blocks,
                num_co_blocks,
                num_qw_blocks,
                HAS_BIAS=bias is not None,
                BLOCK_CO=block_co,
                BLOCK_QW=block_qw,
                BLOCK_CI=block_ci,
                num_warps=1,
                num_stages=1,
            )
            output = (
                y_phase.transpose(3, 4)
                .contiguous()
                .reshape(n, co, oh, qw_len * sw)[:, :, :, :ow]
                .contiguous()
            )
    return output.squeeze(0) if unbatched else output
