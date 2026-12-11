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

from flag_gems.ops.im2col import im2col
from flag_gems.ops.slow_conv_transpose2d import slow_conv_transpose2d

logger = logging.getLogger(__name__)


def slow_conv_dilated2d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride,
    padding,
    dilation,
):
    """Backward of ``slow_conv_dilated2d`` (groups=1, 2-D dilated).

    Composed from FlagGems primitives: the input gradient is the transposed
    convolution of the output gradient by the weight, and the weight gradient
    is the im2col cross-product with the output gradient.
    """
    logger.debug("GEMS SLOW_CONV_DILATED2D_BACKWARD")
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    kh, kw = kernel_size
    # output padding that restores the forward input shape: the transpose
    # convolution's natural output is (do-1)*s - 2p + d*(k-1) + 1; the forward
    # input may be up to stride-1 elements larger, which the operator encodes
    # as output_padding.
    out_pad = [
        input.shape[2 + i]
        - ((grad_output.shape[2 + i] - 1) * st - 2 * p + dl * (k - 1) + 1)
        for i, (st, p, dl, k) in enumerate(zip((sh, sw), (ph, pw), (dh, dw), (kh, kw)))
    ]
    gi = slow_conv_transpose2d(
        grad_output,
        weight,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        output_padding=out_pad,
        dilation=list(dilation),
    )
    gw = im2col(
        input,
        list(kernel_size),
        dilation=list(dilation),
        padding=list(padding),
        stride=list(stride),
    )
    g_flat = grad_output.reshape(grad_output.size(0), grad_output.size(1), -1)
    gw = (g_flat @ gw.transpose(1, 2)).view(weight.shape)
    return gi, gw
