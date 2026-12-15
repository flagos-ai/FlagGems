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

import torch

from ._conv_flat import fast_conv_flat
from ._conv_gemm import conv_nd_gemm
from .conv2d import conv2d_output_size

logger = logging.getLogger(__name__)

_CONV_GEMM_DTYPES = None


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


def _as_tuple3(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value, value, value)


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

    stride = _as_tuple3(stride)
    padding = _as_tuple3(padding)
    dilation = _as_tuple3(dilation)

    # Patch-matrix x weight-matrix GEMM: the tuned Gems GEMM is orders of
    # magnitude faster than the scalar-gather 3D kernel on this backend.
    if input.dtype == weight.dtype and input.is_cuda and weight.is_cuda:
        out = fast_conv_flat(
            input, weight, bias, stride, padding, dilation, groups
        )
        if out is not None:
            return out
        if bias is not None and input.dtype in (torch.float16, torch.bfloat16):
            # Accumulate bias in fp32 before the single cast back to the
            # low-precision dtype so the result matches a full-precision
            # reference (conv_nd_gemm adds bias after rounding its output).
            out = conv_nd_gemm(
                input.float(),
                weight.float(),
                bias.float(),
                stride,
                padding,
                dilation,
                groups,
            )
            if out is not None:
                return out.to(input.dtype)
        out = conv_nd_gemm(
            input, weight, bias, stride, padding, dilation, groups
        )
        if out is not None:
            return out

    # Anything the GEMM path cannot represent (e.g. fp64) keeps the generic
    # implementation.
    from flag_gems.ops.conv3d import conv3d as _generic_conv3d

    return _generic_conv3d(
        input,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )
