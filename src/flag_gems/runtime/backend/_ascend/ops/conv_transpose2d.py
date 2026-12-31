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

from flag_gems.ops.conv_transpose2d import (
    _pair,
    _unsupported_conv_transpose2d,
    _validate_conv_transpose2d_args,
)

from .convolution import convolution
from .convolution_overrideable import convolution_overrideable

logger = logging.getLogger(__name__)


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
    logger.debug("GEMS_ASCEND CONV_TRANSPOSE2D")
    stride = _pair(stride)
    padding = _pair(padding)
    output_padding = _pair(output_padding)
    dilation = _pair(dilation)

    unbatched = input.dim() == 3
    if unbatched:
        input = input.unsqueeze(0)
    input = input.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()

    args = (input, weight, bias, *stride, *padding, *output_padding, groups, *dilation)
    if not _validate_conv_transpose2d_args(*args):
        _unsupported_conv_transpose2d(*args)

    # The Ascend convolution launcher bounds the grid and uses IEEE FP32 dot.
    # For low-precision tensors with bias, the row kernel adds the bias in
    # FP32 before the single output cast, as required by conv_transpose2d.
    impl = convolution
    if bias is not None and input.dtype != torch.float32:
        impl = convolution_overrideable
    output = impl(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed=True,
        output_padding=output_padding,
        groups=groups,
    )
    return output.squeeze(0) if unbatched else output
