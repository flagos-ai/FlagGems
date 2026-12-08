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
#
# kunlunxin (XPU) conv_transpose1d.
#
# A dedicated Triton kernel that gathers each output position from the input
# positions that contribute to it.  Accumulation is carried in fp32 so a single
# pass matches the fp32 reference within one rounding for fp16 inputs.  Input
# indices are clamped into range before the load, and the contribution is
# zeroed with an explicit select, so out-of-range taps never read past the
# buffer.
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def conv_transpose1d_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    in_n_stride,
    in_c_stride,
    in_w_stride,
    w_ic_stride,
    w_oc_stride,
    w_w_stride,
    out_n_stride,
    out_c_stride,
    out_w_stride,
    bias_stride,
    IW: tl.constexpr,
    OW: tl.constexpr,
    KW: tl.constexpr,
    ICG: tl.constexpr,
    OCG: tl.constexpr,
    GROUPS: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid0 = tl.program_id(0).to(tl.int32)
    pid_ow = tl.program_id(1).to(tl.int32)
    pid_oc = tl.program_id(2).to(tl.int32)
    pid_n = pid0 // GROUPS
    pid_g = pid0 % GROUPS

    ow = pid_ow * BLOCK_OW + tl.arange(0, BLOCK_OW)
    occ = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    ow_mask = ow < OW
    oc_mask = occ < OCG

    acc = tl.zeros((BLOCK_OW, BLOCK_OC), dtype=tl.float32)

    in_base = input_ptr + pid_n * in_n_stride + pid_g * ICG * in_c_stride
    w_base = weight_ptr + pid_g * ICG * w_ic_stride

    for k in tl.static_range(KW):
        num = ow + padding - k * dilation
        iw = num // stride
        div_ok = (num - iw * stride) == 0
        valid = div_ok & (iw >= 0) & (iw < IW) & ow_mask
        iw_safe = tl.where(valid, iw, 0)
        xrow = in_base + iw_safe * in_w_stride
        wcol = w_base + occ * w_oc_stride + k * w_w_stride
        for ic in range(ICG):
            x = tl.load(xrow + ic * in_c_stride, mask=valid, other=0.0)
            x = tl.where(valid, x, 0.0)
            wv = tl.load(wcol + ic * w_ic_stride, mask=oc_mask, other=0.0)
            acc += x[:, None] * wv[None, :]

    out_c_idx = pid_g * OCG + occ
    if HAS_BIAS:
        b = tl.load(bias_ptr + out_c_idx * bias_stride, mask=oc_mask, other=0.0).to(
            tl.float32
        )
        acc += b[None, :]

    store_ptr = (
        out_ptr
        + pid_n * out_n_stride
        + out_c_idx[None, :] * out_c_stride
        + ow[:, None] * out_w_stride
    )
    tl.store(
        store_ptr,
        acc.to(out_ptr.dtype.element_ty),
        mask=ow_mask[:, None] & oc_mask[None, :],
    )


def _one(v):
    # the aten schemas pass the spatial args as length-1 lists
    if isinstance(v, (list, tuple)):
        return int(v[0])
    return v


def conv_transpose1d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    logger.debug("GEMS_KUNLUNXIN CONV_TRANSPOSE1D")
    stride = _one(stride)
    padding = _one(padding)
    output_padding = _one(output_padding)
    dilation = _one(dilation)

    unbatched = input.dim() == 2
    if unbatched:
        input = input.unsqueeze(0)

    batch, in_channels, input_width = input.shape
    in_channels_w, out_channels_per_group, kernel_width = weight.shape
    if in_channels != in_channels_w:
        raise RuntimeError(
            f"conv_transpose1d: input channels ({in_channels}) must match "
            f"weight in_channels ({in_channels_w})"
        )
    if in_channels % groups != 0:
        raise RuntimeError(
            f"conv_transpose1d: in_channels ({in_channels}) must be divisible "
            f"by groups ({groups})"
        )

    in_channels_per_group = in_channels // groups
    out_channels = out_channels_per_group * groups

    out_width = (
        (input_width - 1) * stride
        - 2 * padding
        + dilation * (kernel_width - 1)
        + output_padding
        + 1
    )

    out = torch.empty(
        (batch, out_channels, out_width),
        device=input.device,
        dtype=input.dtype,
    )

    BLOCK_OW = 32
    BLOCK_OC = 32
    grid = (
        batch * groups,
        triton.cdiv(out_width, BLOCK_OW),
        triton.cdiv(out_channels_per_group, BLOCK_OC),
    )
    conv_transpose1d_kernel[grid](
        input,
        weight,
        bias if bias is not None else input,
        out,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        bias.stride(0) if bias is not None else 1,
        input_width,
        out_width,
        kernel_width,
        in_channels_per_group,
        out_channels_per_group,
        groups,
        stride,
        padding,
        dilation,
        HAS_BIAS=bias is not None,
        BLOCK_OW=BLOCK_OW,
        BLOCK_OC=BLOCK_OC,
    )

    if unbatched:
        out = out.squeeze(0)
    return out
