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
from .conv1d import conv1d
from .conv2d import conv2d
from .conv3d import conv3d

logger = logging.getLogger(__name__)

_CONV_GEMM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _spatial_tuple(value, dimensions, name):
    if isinstance(value, int):
        return (value,) * dimensions
    if isinstance(value, (list, tuple)) and len(value) == dimensions:
        return tuple(value)
    raise ValueError(f"{name} must have {dimensions} values, got {value}")


def cudnn_convolution(
    input,
    weight,
    padding,
    stride,
    dilation,
    groups,
    benchmark,
    deterministic,
    allow_tf32,
):
    """CUDNN-compatible no-bias convolution using native Kunlunxin kernels."""
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION")
    dimensions = input.ndim - 2
    if dimensions not in (1, 2, 3):
        raise ValueError(
            f"cudnn_convolution expects a 3D, 4D, or 5D input, got {input.ndim}D"
        )

    padding = _spatial_tuple(padding, dimensions, "padding")
    stride = _spatial_tuple(stride, dimensions, "stride")
    dilation = _spatial_tuple(dilation, dimensions, "dilation")

    # The scalar-gather conv kernels are two to four orders of magnitude below
    # the tuned GEMM on this backend, so route every supported float dtype
    # through the patch-matrix GEMM path and keep the scalar kernels only as a
    # fallback for shapes/dtypes that path cannot represent.
    if (
        input.dtype == weight.dtype
        and input.dtype in _CONV_GEMM_DTYPES
        and input.is_cuda
        and weight.is_cuda
    ):
        out = fast_conv_flat(
            input, weight, None, stride, padding, dilation, groups
        )
        if out is not None:
            return out
        out = conv_nd_gemm(
            input, weight, None, stride, padding, dilation, groups
        )
        if out is not None:
            return out

    if dimensions == 1:
        return conv1d(input, weight, None, stride, padding, dilation, groups)
    if dimensions == 2:
        return conv2d(input, weight, None, stride, padding, dilation, groups)
    return conv3d(input, weight, None, stride, padding, dilation, groups)
