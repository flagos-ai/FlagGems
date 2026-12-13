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

from flag_gems.ops.im2col import im2col
from flag_gems.ops.slow_conv_transpose3d import slow_conv_transpose3d
from flag_gems.ops.stack import stack

logger = logging.getLogger(__name__)


def slow_conv_dilated3d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride,
    padding,
    dilation,
):
    """Backward of ``slow_conv_dilated3d`` (groups=1, 3-D dilated).

    Composed from FlagGems primitives: the input gradient is the transposed
    convolution of the output gradient by the weight; the weight gradient is
    the im2col cross-product with the output gradient, where the depth taps
    of the kernel are peeled one by one and each contributes a 2-D im2col of
    the correspondingly offset depth slice (zero-padded along depth).
    """
    logger.debug("GEMS SLOW_CONV_DILATED3D_BACKWARD")
    sh, sw, sd = stride
    ph, pw, pd = padding
    dh, dw, dd = dilation
    kd, kh, kw = kernel_size
    n, ci, d, h, w = input.shape
    do, ho, wo = grad_output.shape[2:]

    # output padding that restores the forward input shape: the transpose
    # convolution's natural output is (do-1)*s - 2p + d*(k-1) + 1; the forward
    # input may be up to stride-1 elements larger, which the operator encodes
    # as output_padding.
    out_pad = [
        (input.shape[2 + i] - ((do - 1) * st - 2 * p + dl * (k - 1) + 1))
        for i, (do, st, p, dl, k) in enumerate(
            zip(
                grad_output.shape[2:],
                (sh, sw, sd),
                (ph, pw, pd),
                (dh, dw, dd),
                kernel_size,
            )
        )
    ]
    gi = slow_conv_transpose3d(
        grad_output,
        weight,
        list(kernel_size),
        stride=list(stride),
        padding=list(padding),
        output_padding=out_pad,
        dilation=list(dilation),
    )

    # zero-pad the input along depth so every depth tap index is in range
    xp = torch.zeros(n, ci, d + 2 * pd, h, w, dtype=input.dtype, device=input.device)
    xp[:, :, pd : pd + d] = input

    # fp16/bf16 accumulate the cross-product in fp32; wider dtypes keep their
    # own precision.
    if input.dtype in (torch.float16, torch.bfloat16):
        acc_dtype = torch.float32
    else:
        acc_dtype = input.dtype
    g_flat = grad_output.reshape(n, grad_output.size(1), do * ho * wo).to(acc_dtype)

    # Accumulate one depth tap at a time instead of assembling a large
    # preallocated im2col buffer. Besides using less memory, this avoids
    # intermediate buffers whose contents depend on every strided copy having
    # completed before the matmul reads them.
    gw_taps = []
    for i in range(kd):
        # depth slice for tap i: positions do * sd + i * dd in the padded array
        sl = xp[:, :, i * dd : i * dd + sd * (do - 1) + 1 : sd]
        sl = sl.permute(0, 2, 1, 3, 4).reshape(n * do, ci, h, w)
        c = im2col(
            sl,
            [kh, kw],
            dilation=[dh, dw],
            padding=[ph, pw],
            stride=[sh, sw],
        )
        # (n*do, ci*kh*kw, ho*wo) -> (n, ci*kh*kw, do*ho*wo)
        c = c.view(n, do, ci, kh, kw, ho, wo).permute(0, 2, 3, 4, 1, 5, 6)
        c = c.reshape(n, ci * kh * kw, do * ho * wo).to(acc_dtype)
        gw_taps.append(g_flat @ c.transpose(1, 2))

    # stack -> (n, co, kd, ci*kh*kw), then reduce the batch and restore the
    # (co, ci, kd, kh, kw) weight layout.
    gw = stack(gw_taps, dim=2).sum(0)
    gw = gw.view(weight.size(0), kd, ci, kh, kw).permute(0, 2, 1, 3, 4)
    gw = gw.contiguous().to(weight.dtype)
    return gi, gw
