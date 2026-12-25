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

# from flag_gems import runtime
from flag_gems.utils import libentry

from .conv2d import conv2d, conv2d_output_size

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
@triton.jit
def conv3d_depth_slice_kernel(
    source,
    destination,
    total,
    input_depth,
    out_depth,
    input_height,
    input_width,
    in_c,
    source_n_stride,
    source_c_stride,
    source_d_stride,
    source_h_stride,
    source_w_stride,
    BLOCK: tl.constexpr,
    STRIDE_DEPTH: tl.constexpr,
    PADDING_DEPTH: tl.constexpr,
    DILATION_DEPTH: tl.constexpr,
    KERNEL_DEPTH_OFFSET: tl.constexpr,
):
    # Gather one kernel-depth slice into the (n * out_depth, in_c, H, W) layout
    # consumed by conv2d. Addresses are clamped and the load mask equals the
    # store mask: the XPU Triton backend drops stores for lanes whose preceding
    # load was masked out, which the previous masked-tile kernel tripped over.
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    w = offset % input_width
    q = offset // input_width
    h = q % input_height
    q = q // input_height
    c = q % in_c
    q = q // in_c
    od = q % out_depth
    n = q // out_depth
    id_ = od * STRIDE_DEPTH - PADDING_DEPTH + KERNEL_DEPTH_OFFSET * DILATION_DEPTH
    valid = mask & (id_ >= 0) & (id_ < input_depth)
    safe_id = tl.where(valid, id_, 0)
    value = tl.load(
        source
        + n * source_n_stride
        + c * source_c_stride
        + safe_id * source_d_stride
        + h * source_h_stride
        + w * source_w_stride,
        mask=mask,
        other=0.0,
    )
    value = tl.where(valid, value, 0.0)
    destination_offset = (
        ((n * out_depth + od) * in_c + c) * input_height * input_width
        + h * input_width
        + w
    )
    tl.store(destination + destination_offset, value, mask=mask)


@libentry()
@triton.jit
def conv3d_weight_slice_kernel(
    source,
    destination,
    total,
    out_c,
    in_c_per_group,
    kernel_height,
    kernel_width,
    source_co_stride,
    source_c_stride,
    source_h_stride,
    source_w_stride,
    source_d_offset,
    BLOCK: tl.constexpr,
):
    # Copy weight[:, :, kernel_depth] into a contiguous
    # (out_c, in_c_per_group, KH, KW) buffer so conv2d takes its contiguous
    # fast path (the non-contiguous slice falls back to a kernel that the XPU
    # compiler rejects with uni_sram for large channel counts).
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    kw = offset % kernel_width
    q = offset // kernel_width
    kh = q % kernel_height
    q = q // kernel_height
    c = q % in_c_per_group
    co = q // in_c_per_group
    value = tl.load(
        source
        + co * source_co_stride
        + c * source_c_stride
        + kh * source_h_stride
        + kw * source_w_stride
        + source_d_offset,
        mask=mask,
        other=0.0,
    )
    tl.store(
        destination
        + ((co * in_c_per_group + c) * kernel_height + kh) * kernel_width
        + kw,
        value,
        mask=mask,
    )


@libentry()
@triton.jit
def conv3d_accumulate_kernel(
    accumulator,
    partial,
    bias,
    total,
    out_c,
    out_depth,
    out_height,
    out_width,
    HAS_BIAS: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Add one conv2d partial (n * out_depth, out_c, OH, OW) into the
    # (n, out_c, out_depth, OH, OW) accumulator, with bias on the first slice.
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < total
    w = offset % out_width
    q = offset // out_width
    h = q % out_height
    q = q // out_height
    od = q % out_depth
    q = q // out_depth
    oc = q % out_c
    n = q // out_c
    plane = out_height * out_width
    partial_offset = ((n * out_depth + od) * out_c + oc) * plane + h * out_width + w
    value = tl.load(partial + partial_offset, mask=mask, other=0.0).to(tl.float32)
    if FIRST:
        if HAS_BIAS:
            value += tl.load(bias + oc, mask=mask, other=0.0).to(tl.float32)
    else:
        value += tl.load(accumulator + offset, mask=mask, other=0.0).to(tl.float32)
    tl.store(accumulator + offset, value)


# class Conv3d(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
#         pass


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_KUNLUNXIN CONV3D")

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

    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    if isinstance(stride, (list, tuple)):
        stride_depth, stride_height, stride_width = stride
    else:
        stride_depth = stride_height = stride_width = stride

    if isinstance(dilation, (list, tuple)):
        dilation_depth, dilation_height, dilation_width = dilation
    else:
        dilation_depth = dilation_height = dilation_width = dilation

    output_crop = None
    if isinstance(padding, str):
        if padding == "same":
            assert (stride_depth, stride_height, stride_width) == (1, 1, 1), (
                "Doesn't support any stride values other than 1 in "
                f"padding = 'same' mode, received stride value {stride}"
            )
            dilations = (dilation_depth, dilation_height, dilation_width)
            kernels = weight.shape[2:]
            padding_dims = [
                math.ceil(d * (k - 1) / 2) for d, k in zip(dilations, kernels)
            ]
            # Symmetric padding is one element too wide when the total pad is
            # odd; drop the extra leading slice to match torch's
            # floor-left/ceil-right split.
            output_crop = [
                max(0, 2 * p - d * (k - 1))
                for p, d, k in zip(padding_dims, dilations, kernels)
            ]
        elif padding == "valid":
            padding_dims = [0, 0, 0]
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, "
                "only 'valid'/'same' are allowed."
            )
        padding_depth, padding_height, padding_width = padding_dims
    elif isinstance(padding, (list, tuple)):
        padding_depth, padding_height, padding_width = padding
    else:
        padding_depth = padding_height = padding_width = padding

    in_n, in_c, input_depth, input_height, input_width = input.shape
    out_c, weight_c, weight_depth, weight_height, weight_width = weight.shape
    # Negative padding crops the border instead of zero-extending it; the
    # vendor conv2d rejects negative padding, so crop the input first and
    # continue with zero padding on the remaining axes.
    if padding_depth < 0:
        crop = -padding_depth
        if 2 * crop >= input_depth:
            raise RuntimeError("conv3d calculated output size is too small")
        input = input[:, :, crop : input_depth - crop]
        input_depth -= 2 * crop
        padding_depth = 0
    if padding_height < 0:
        crop = -padding_height
        if 2 * crop >= input_height:
            raise RuntimeError("conv3d calculated output size is too small")
        input = input[:, :, :, crop : input_height - crop]
        input_height -= 2 * crop
        padding_height = 0
    if padding_width < 0:
        crop = -padding_width
        if 2 * crop >= input_width:
            raise RuntimeError("conv3d calculated output size is too small")
        input = input[:, :, :, :, crop : input_width - crop]
        input_width -= 2 * crop
        padding_width = 0
    out_depth = conv3d_output_size(
        input_depth, weight_depth, stride_depth, padding_depth, dilation_depth
    )

    out_height = conv3d_output_size(
        input_height, weight_height, stride_height, padding_height, dilation_height
    )
    out_width = conv3d_output_size(
        input_width, weight_width, stride_width, padding_width, dilation_width
    )

    if (
        min(out_depth, out_height, out_width) == 0
        and min(out_depth, out_height, out_width) < 0
    ):
        raise RuntimeError("conv3d calculated output size is too small")
    if min(out_depth, out_height, out_width) == 0:
        empty = torch.empty(
            (in_n, out_c, max(out_depth, 0), max(out_height, 0), max(out_width, 0)),
            device=input.device,
            dtype=input.dtype,
        )
        return empty

    output_dtype = input.dtype

    # Promote low-precision inputs to float32: FP16 overflows with large
    # channels/kernels, and BF16 rounding once per kernel-depth slice loses
    # more than the reference tolerance (measured 0.05 absolute on values ~2).
    use_fp32_compute = input.dtype in (torch.float16, torch.bfloat16)
    if use_fp32_compute:
        input = input.to(torch.float32)
        weight = weight.to(torch.float32)
        if bias is not None:
            bias = bias.to(torch.float32)
        compute_dtype = torch.float32
    else:
        compute_dtype = output_dtype

    accumulator = torch.empty(
        (in_n, out_c, out_depth, out_height, out_width),
        device=input.device,
        dtype=torch.float32,
    )
    # One kernel-depth slice at a time: gather the depth-offset input slice
    # (unmasked, zero-padded) and run the validated conv2d kernel on the
    # (n * out_depth, in_c, H, W) planes, then fold the partial result back
    # into the NCDHW accumulator. The previous tiled kernel read out-of-bound
    # taps and produced garbage on XPU.
    slice_tensor = torch.empty(
        (in_n * out_depth, in_c, input_height, input_width),
        device=input.device,
        dtype=compute_dtype,
    )
    slice_block = 1024
    accumulate_block = 1024
    for kernel_depth in range(weight_depth):
        conv3d_depth_slice_kernel[(triton.cdiv(slice_tensor.numel(), slice_block),)](
            input,
            slice_tensor,
            slice_tensor.numel(),
            input_depth,
            out_depth,
            input_height,
            input_width,
            in_c,
            *input.stride(),
            BLOCK=slice_block,
            STRIDE_DEPTH=stride_depth,
            PADDING_DEPTH=padding_depth,
            DILATION_DEPTH=dilation_depth,
            KERNEL_DEPTH_OFFSET=kernel_depth,
        )
        weight_slice = torch.empty(
            (out_c, weight_c, weight_height, weight_width),
            device=input.device,
            dtype=compute_dtype,
        )
        weight_slice_block = 1024
        conv3d_weight_slice_kernel[
            (triton.cdiv(weight_slice.numel(), weight_slice_block),)
        ](
            weight,
            weight_slice,
            weight_slice.numel(),
            out_c,
            weight_c,
            weight_height,
            weight_width,
            weight.stride(0),
            weight.stride(1),
            weight.stride(3),
            weight.stride(4),
            kernel_depth * weight.stride(2),
            BLOCK=weight_slice_block,
        )
        partial = conv2d(
            slice_tensor,
            weight_slice,
            None,
            (stride_height, stride_width),
            (padding_height, padding_width),
            (dilation_height, dilation_width),
            groups,
        )
        conv3d_accumulate_kernel[(triton.cdiv(accumulator.numel(), accumulate_block),)](
            accumulator,
            partial,
            bias if bias is not None else accumulator,
            accumulator.numel(),
            out_c,
            out_depth,
            out_height,
            out_width,
            HAS_BIAS=bias is not None,
            FIRST=kernel_depth == 0,
            BLOCK=accumulate_block,
        )

    # Convert back to original dtype if we promoted to fp32
    if output_dtype != torch.float32:
        accumulator = accumulator.to(output_dtype)

    if output_crop is not None and any(output_crop):
        accumulator = accumulator.narrow(
            2, output_crop[0], accumulator.shape[2] - output_crop[0]
        )
        accumulator = accumulator.narrow(
            3, output_crop[1], accumulator.shape[3] - output_crop[1]
        )
        accumulator = accumulator.narrow(
            4, output_crop[2], accumulator.shape[4] - output_crop[2]
        )

    return accumulator
