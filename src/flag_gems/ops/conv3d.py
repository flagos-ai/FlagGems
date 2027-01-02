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

from flag_gems import runtime
from flag_gems.ops.conv2d import conv2d_output_size
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def conv3d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    """
    Determines the output size of a 3D convolution operation.

    Args:
        in_size: Input size.
        kernel_size: Kernel size.
        stride: Stride.
        padding: Padding.
        dilation: Dilation.

    Returns:
        Output size of 3D convolution.
    """
    return conv2d_output_size(in_size, kernel_size, stride, padding, dilation)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv3d_forward"),
    key=[
        "in_n",
        "weight_c",
        "input_depth",
        "input_height",
        "input_width",
        "out_c",
        "out_depth",
        "out_height",
        "out_width",
        "weight_depth",
        "weight_height",
        "weight_width",
        "stride_depth",
        "stride_height",
        "stride_width",
        "padding_depth",
        "padding_height",
        "padding_width",
        "groups",
    ],
)
@triton.jit
def conv3d_forward_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n,
    input_depth,
    input_height,
    input_width,
    out_c,
    out_depth,
    out_height,
    out_width,
    input_n_stride,
    input_c_stride,
    input_depth_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_depth_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_depth_stride,
    output_height_stride,
    output_width_stride,
    weight_c: tl.constexpr,
    weight_depth: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_depth: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_depth: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_depth: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_DO_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_ni_do_ho_wo = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_group = tl.program_id(2)

    # Load the input and weight pointers. input and weight are of shape
    # [in_n, groups, in_c, input_height, input_width] and [groups, out_c, in_c, weight_height, weight_width]
    out_per_group_c = out_c // groups
    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    BLOCK_CI_COUNT = (weight_c + BLOCK_CI - 1) // BLOCK_CI
    total_blocks = (
        in_n * out_depth * out_height * out_width + BLOCK_NI_DO_HO_WO - 1
    ) // BLOCK_NI_DO_HO_WO
    for pid in range(pid_ni_do_ho_wo, total_blocks, tl.num_programs(0)):
        # caculate in_n out_depth out_height out_weight value in kernel
        ni_do_ho_wo_offset = pid * BLOCK_NI_DO_HO_WO + tl.arange(0, BLOCK_NI_DO_HO_WO)
        ni_do_ho_offset = ni_do_ho_wo_offset // out_width
        ni_do_offset = ni_do_ho_offset // out_height
        in_n_point_value = ni_do_offset // out_depth
        output_depth_point_value = ni_do_offset % out_depth
        output_height_point_value = ni_do_ho_offset % out_height
        output_width_point_value = ni_do_ho_wo_offset % out_width

        safe_n = tl.minimum(in_n_point_value, in_n - 1)
        safe_oc = tl.minimum(output_c_offset, out_per_group_c - 1)
        input_base_pointer = (
            input_pointer
            + (input_n_stride * safe_n + input_c_stride * pid_group * weight_c)[:, None]
        )
        weight_base_pointer = (
            weight_pointer
            + (
                weight_n_stride * safe_oc
                + weight_n_stride * pid_group * out_per_group_c
            )[None, :]
        )

        accum = tl.zeros((BLOCK_NI_DO_HO_WO, BLOCK_CO), dtype=tl.float32)
        for dhwc in range(weight_depth * weight_height * weight_width * BLOCK_CI_COUNT):
            c = (dhwc % BLOCK_CI_COUNT) * BLOCK_CI
            dhw = dhwc // BLOCK_CI_COUNT
            dh = dhw // weight_width
            d = dh // weight_height
            h = dh % weight_height
            w = dhw % weight_width

            input_c_offset = c + tl.arange(0, BLOCK_CI)
            input_depth_offset = (
                d * dilation_depth
                - padding_depth
                + stride_depth * output_depth_point_value
            )
            input_height_offset = (
                h * dilation_height
                - padding_height
                + stride_height * output_height_point_value
            )
            input_width_offset = (
                w * dilation_width
                - padding_width
                + stride_width * output_width_point_value
            )

            safe_ic = tl.where(input_c_offset < weight_c, input_c_offset, 0)
            safe_d = tl.minimum(tl.maximum(input_depth_offset, 0), input_depth - 1)
            safe_h = tl.minimum(tl.maximum(input_height_offset, 0), input_height - 1)
            safe_w = tl.minimum(tl.maximum(input_width_offset, 0), input_width - 1)
            curr_input_pointer = (
                input_base_pointer
                + (input_c_stride * safe_ic)[None, :]
                + (input_depth_stride * safe_d)[:, None]
                + (input_height_stride * safe_h)[:, None]
                + (input_width_stride * safe_w)[:, None]
            )
            curr_weight_pointer = (
                weight_base_pointer
                + (weight_c_stride * safe_ic)[:, None]
                + (weight_depth_stride * d)
                + (weight_height_stride * h)
                + (weight_width_stride * w)
            )

            input_mask = (
                (in_n_point_value < in_n)[:, None]
                & (input_c_offset < weight_c)[None, :]
                & (0 <= input_depth_offset)[:, None]
                & (input_depth_offset < input_depth)[:, None]
                & (0 <= input_height_offset)[:, None]
                & (input_height_offset < input_height)[:, None]
                & (0 <= input_width_offset)[:, None]
                & (input_width_offset < input_width)[:, None]
            )
            weight_mask = (input_c_offset < weight_c)[:, None] & (
                output_c_offset < out_per_group_c
            )[None, :]

            input_block = tl.load(curr_input_pointer, mask=input_mask)
            weight_block = tl.load(curr_weight_pointer, mask=weight_mask)

            accum += tl.dot(input_block, weight_block, allow_tf32=False)
        bias_pointer_cur = bias_pointer + (
            (pid_group[None] * out_per_group_c)[None, :] + output_c_offset[None, :]
        )
        mask_bias = (output_c_offset < out_per_group_c)[None, :]
        bias = tl.load(bias_pointer_cur, mask_bias).to(tl.float32)
        accum += bias
        output_pointer_cur = output_pointer + (
            (output_n_stride * safe_n)[:, None]
            + (output_c_stride * (pid_group * out_per_group_c + safe_oc))[None, :]
            + (output_depth_stride * output_depth_point_value)[:, None]
            + (output_height_stride * output_height_point_value)[:, None]
            + (output_width_stride * output_width_point_value)[:, None]
        )
        output_mask = (
            (in_n_point_value < in_n)[:, None]
            & (output_c_offset < out_per_group_c)[None, :]
            & (output_depth_point_value < out_depth)[:, None]
            & (output_height_point_value < out_height)[:, None]
            & (output_width_point_value < out_width)[:, None]
        )

        tl.store(output_pointer_cur, accum, mask=output_mask)


# class Conv3d(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
#         pass


# Pack [N, groups, C, D, H, W] into [N * groups, padded_volume, C].
# Padding is materialized once instead of checked on every dot product.
@triton.jit
def _pack_padded(
    X,
    Z,
    C: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    b = tl.program_id(1)
    c = tl.arange(0, C)
    hx = H + 2 * PH
    wx = W + 2 * PW
    area = (D + 2 * PD) * hx * wx
    z = p // (hx * wx) - PD
    h = p // wx % hx - PH
    w = p % wx - PW
    good = (z >= 0) & (h >= 0) & (w >= 0) & (z < D) & (h < H) & (w < W)
    off = (z * H + h) * W + w
    data = tl.load(
        X + (b * C + c[:, None]) * (D * H * W) + off[None, :], good[None, :], 0
    )
    tl.store(
        Z + (b * area + p[:, None]) * C + c[None, :], tl.trans(data), p[:, None] < area
    )


@triton.jit
def _padded_conv(
    Z,
    F,
    Y,
    C: tl.constexpr,
    CO: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    b = tl.program_id(1)
    c = tl.arange(0, BK)
    o = tl.arange(0, BO)
    area = OH * OW * OD
    spatial = ((p // (OH * OW) * IH + p // OW % OH) * IW + p % OW) * S
    spatial = tl.where(p < area, spatial, 0)
    off = (b * ID * IH * IW + spatial) * C
    # Consecutive width taps span K*C adjacent values. Pack the weights
    # as [K**3, C, groups, CO] so the output channels are contiguous.
    chunks: tl.constexpr = (K * C + BK - 1) // BK
    acc = tl.full((BO, B), 0, tl.float32)
    for t in range(0, K * K * chunks):
        tap = t // chunks
        k = t % chunks * BK + c
        ofs = (tap // K * IH + tap % K) * IW * C
        x = tl.load(Z + off[:, None] + ofs + k[None, :], k[None, :] < K * C, 0)
        f = tl.load(
            F + ((tap * K * C + k[None, :]) * G + b % G) * CO + o[:, None],
            (k[None, :] < K * C) & (o[:, None] < CO),
            0,
        )
        acc = tl.dot(f, tl.trans(x), acc, allow_tf32=False)
    tl.store(
        Y + (b * CO + o[:, None]) * area + p[None, :],
        acc,
        (o[:, None] < CO) & (p[None, :] < area),
    )


@triton.jit
def _pack_weights(W, F, CO: tl.constexpr, C: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    src = ((i % CO) * C + (i // CO) % C) * K + i // (CO * C)
    mask = i < CO * C * K
    tl.store(F + i, tl.load(W + src, mask, 0), mask)


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS CONV3D")
    assert weight.ndim == 5, "Weights must be 5D, received shape {weight.shape}"
    assert (
        bias is None or bias.ndim == 1
    ), "Bias must be 1D, received shape {bias.shape}"

    assert (
        input.shape[1] == groups * weight.shape[1]
    ), "Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
    assert (
        bias is None or weight.shape[0] == bias.shape[0]
    ), "Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

    if isinstance(stride, (list, tuple)):
        stride_depth, stride_height, stride_width = stride
    else:
        stride_depth = stride_height = stride_width = stride

    if isinstance(dilation, (list, tuple)):
        dilation_depth, dilation_height, dilation_width = dilation
    else:
        dilation_depth = dilation_height = dilation_width = dilation

    if isinstance(padding, str):
        if padding == "same":
            assert (
                stride_depth == 1 and stride_height == 1 and stride_width == 1
            ), "Doesn't support any stride values other than 1 in padding = 'same' mode, \
                received stride value {stride}"
            id = input.shape[-3]
            ih = input.shape[-2]
            iw = input.shape[-1]
            kernel_size_d = weight.shape[-3]
            kernel_size_h = weight.shape[-2]
            kernel_size_w = weight.shape[-1]
            padding_depth = math.ceil(
                (
                    stride_depth * (id - 1)
                    + 1
                    + dilation_depth * (kernel_size_d - 1)
                    - id
                )
                / 2
            )
            padding_height = math.ceil(
                (
                    stride_height * (ih - 1)
                    + 1
                    + dilation_height * (kernel_size_h - 1)
                    - ih
                )
                / 2
            )
            padding_width = math.ceil(
                (
                    stride_width * (iw - 1)
                    + 1
                    + dilation_width * (kernel_size_w - 1)
                    - iw
                )
                / 2
            )
            od = int(
                (id + 2 * padding_depth - dilation_depth * (kernel_size_d - 1) - 1)
                / stride_depth
                + 1
            )
            oh = int(
                (ih + 2 * padding_height - dilation_height * (kernel_size_h - 1) - 1)
                / stride_height
                + 1
            )
            ow = int(
                (iw + 2 * padding_width - dilation_width * (kernel_size_w - 1) - 1)
                / stride_width
                + 1
            )
        elif padding == "valid":
            padding_depth = padding_height = padding_width = 0
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only'valild'/'same' are allowed."
            )
    elif isinstance(padding, (list, tuple)):
        padding_depth, padding_height, padding_width = padding
    else:
        padding_depth = padding_height = padding_width = padding

    in_n, _, input_depth, input_height, input_width = input.shape
    out_c, weight_c, weight_depth, weight_height, weight_width = weight.shape

    # Triton tl.dot requires K >= 16. The K dimension in conv3d im2col matmul
    # is BLOCK_CI which tiles over weight_c. When weight_c < 16, AABS
    # (Auto-Adjusted Block Size) shrinks BLOCK_CI to next_power_of_2(weight_c)
    # which violates the K >= 16 constraint. Pad input/weight channels to 16.
    _MIN_DOT_K = 16
    if weight_c < _MIN_DOT_K and runtime.device.vendor_name != "iluvatar":
        pad_c = _MIN_DOT_K - weight_c
        if groups == 1:
            # Simple case: pad channel dim at the end (dim=1 for 5D input)
            input = torch.nn.functional.pad(input, (0, 0, 0, 0, 0, 0, 0, pad_c))
        else:
            # For grouped conv, must pad each group's channels independently.
            # Reshape to (N, groups, weight_c, D, H, W), pad weight_c dim, reshape back.
            N, C, D, H, W = input.shape
            input = input.reshape(N, groups, weight_c, D, H, W)
            input = torch.nn.functional.pad(input, (0, 0, 0, 0, 0, 0, 0, pad_c))
            input = input.reshape(N, groups * (weight_c + pad_c), D, H, W)
        # Pad weight: (out_c, weight_c, kD, kH, kW) -> (out_c, weight_c+pad_c, kD, kH, kW)
        weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, pad_c))
        weight_c = weight_c + pad_c

    out_depth = conv3d_output_size(
        input_depth, weight_depth, stride_depth, padding_depth, dilation_depth
    )

    out_height = conv3d_output_size(
        input_height, weight_height, stride_height, padding_height, dilation_height
    )
    out_width = conv3d_output_size(
        input_width, weight_width, stride_width, padding_width, dilation_width
    )

    output_dtype = input.dtype
    output = torch.empty(
        (in_n, out_c, out_depth, out_height, out_width),
        device=input.device,
        dtype=output_dtype,
    )

    if (
        runtime.device.vendor_name == "iluvatar"
        and input.dtype == weight.dtype
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and input.is_contiguous()
        and weight.is_contiguous()
        and not (input.is_neg() or weight.is_neg())
        and not isinstance(padding, str)
        and bias is None
        and dilation_depth == dilation_height == dilation_width == 1
        and weight_c in (16, 32, 64)
        and 0 < out_c // groups <= 32
        and input.shape[1] == weight_c * groups
        and out_c % groups == 0
        and 0 < output.numel() < 2**31
        and weight.numel() < 2**31
        and weight_depth == weight_height == weight_width
        and weight_width in (3, 5)
        and stride_depth == stride_height == stride_width
        and stride_width in (1, 2)
        and 0 <= min(padding_depth, padding_height, padding_width)
        and max(padding_depth, padding_height, padding_width) <= weight_width
    ):
        z = input_depth + 2 * padding_depth
        h = input_height + 2 * padding_height
        w = input_width + 2 * padding_width
        volume = z * h * w
        ng = in_n * groups
        co = out_c // groups
        if (
            volume * ng * weight_c < 2**31
            and volume * ng * weight_c * input.element_size() <= 3 * 1024**3
            and ng <= 65535
        ):
            block, bk, warps = 128, 32, 8
            if weight_c == 16:
                bk = 16
                if input.dtype != torch.float32:
                    block, warps = 32, 1
            elif stride_width == 2:
                bk = 64
                if input.dtype != torch.float32:
                    block, warps = 64, 4
            packed = torch.empty_like(weight)
            buf = torch.empty(
                (ng, volume, weight_c), dtype=input.dtype, device=input.device
            )
            with runtime.torch_device_fn.device(input.device):
                _pack_weights[(triton.cdiv(weight.numel(), 512),)](
                    weight, packed, out_c, weight_c, weight_width**3
                )
                _pack_padded[(triton.cdiv(volume, 64), ng)](
                    input,
                    buf,
                    weight_c,
                    input_depth,
                    input_height,
                    input_width,
                    padding_depth,
                    padding_height,
                    padding_width,
                    64,
                    num_warps=4,
                )
                _padded_conv[
                    (triton.cdiv(out_depth * out_height * out_width, block), ng)
                ](
                    buf,
                    packed,
                    output,
                    weight_c,
                    co,
                    z,
                    h,
                    w,
                    out_depth,
                    out_height,
                    out_width,
                    weight_width,
                    stride_width,
                    groups,
                    block,
                    max(16, triton.next_power_of_2(co)),
                    bk,
                    num_warps=warps,
                    num_stages=1,
                )
            return output

    # BLOCK_NI_HO_WO along the in_n, out_height, and out_width dimensions,
    # BLOCK_CO along the out_c,
    # one group per cat
    def grid(META):
        blocks = triton.cdiv(
            in_n * out_depth * out_height * out_width, META["BLOCK_NI_DO_HO_WO"]
        )
        if input.device.type == "npu":
            blocks = min(blocks, 8192)
        return (
            blocks,
            triton.cdiv(out_c // groups, META["BLOCK_CO"]),
            groups,
        )

    if bias is None:
        bias_pointer = torch.zeros(out_c, device=input.device, dtype=output_dtype)
    else:
        bias_pointer = bias

    conv3d_forward_kernel[grid](
        input,
        weight,
        output,
        bias_pointer,
        in_n,
        input_depth,
        input_height,
        input_width,
        out_c,
        out_depth,
        out_height,
        out_width,
        *input.stride(),
        *weight.stride(),
        *output.stride(),
        weight_c,
        weight_depth,
        weight_height,
        weight_width,
        stride_depth,
        stride_height,
        stride_width,
        padding_depth,
        padding_height,
        padding_width,
        dilation_depth,
        dilation_height,
        dilation_width,
        groups=groups,
    )

    if padding == "same":
        output = output[..., (od - id) :, (oh - ih) :, (ow - iw) :]

    return output
