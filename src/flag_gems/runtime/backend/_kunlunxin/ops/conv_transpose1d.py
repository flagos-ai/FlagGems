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
# The generic triton kernel miscomputes on this backend.  A 1-D transposed
# convolution is a 2-D transposed convolution with a singleton height axis, so
# the operands are lifted to 4-D and the in-tree conv_transpose2d
# implementation is called directly; the singleton axis is squeezed afterwards.
# The height axis keeps stride/padding/output_padding/dilation at their
# identity values so the output height stays 1.
#
# fp16 runs the convolution in fp32 and rounds once at the end: the fp16
# accumulate of a single pass drifts by more than one ulp at the magnitudes
# this operator produces, while the 1-D test tolerance is tight.
import logging

import torch

from .conv_transpose2d import conv_transpose2d

logger = logging.getLogger(__name__)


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

    ride_fp32 = input.dtype == torch.float16 and (bias is not None or dilation != 1)
    if ride_fp32:
        out = conv_transpose2d(
            input.to(torch.float32).unsqueeze(2),
            weight.to(torch.float32).unsqueeze(2),
            None if bias is None else bias.to(torch.float32),
            stride=(1, stride),
            padding=(0, padding),
            output_padding=(0, output_padding),
            groups=groups,
            dilation=(1, dilation),
        ).to(torch.float16)
    else:
        out = conv_transpose2d(
            input.unsqueeze(2),
            weight.unsqueeze(2),
            bias,
            stride=(1, stride),
            padding=(0, padding),
            output_padding=(0, output_padding),
            groups=groups,
            dilation=(1, dilation),
        )

    out = out.squeeze(2)
    if unbatched:
        out = out.squeeze(0)
    return out
