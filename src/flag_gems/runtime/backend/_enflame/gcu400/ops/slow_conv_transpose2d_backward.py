# Copyright 2026, The FlagOS Contributors.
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

"""Triton implementation of slow_conv_transpose2d_backward (groups=1, 2-D)."""

import logging

from .slow_conv_transpose2d import _backward

logger = logging.getLogger(__name__)


def slow_conv_transpose2d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride=None,
    padding=None,
    output_padding=None,
    dilation=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 SLOW_CONV_TRANSPOSE2D_BACKWARD")
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    kh, kw = kernel_size
    return _backward(
        grad_output,
        input,
        weight,
        (int(stride[0]), int(stride[1])),
        (int(padding[0]), int(padding[1])),
        (int(dilation[0]), int(dilation[1])),
        int(kh),
        int(kw),
    )
