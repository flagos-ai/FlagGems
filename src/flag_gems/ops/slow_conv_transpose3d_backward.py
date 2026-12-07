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

logger = logging.getLogger(__name__)


def slow_conv_transpose3d_backward(
    grad_output,
    input,
    weight,
    kernel_size,
    stride=None,
    padding=None,
    output_padding=None,
    dilation=None,
):
    """Backward of ``slow_conv_transpose3d`` (groups=1, 3-D transpose).

    Composed from FlagGems primitives. Both gradients read the output gradient
    at the positions the forward used: position ``(id, ih, iw)`` of the input
    maps to ``(id * sd - pd + kd * dd, ih * sh - ph + kh * dh,
    iw * sw - pw + kw * dw)`` of the output, so each kernel tap contributes a
    strided view of the output gradient.

    * grad_input contracts the weight with those strided views.
    * grad_weight correlates the input with them.
    """
    logger.debug("GEMS SLOW_CONV_TRANSPOSE3D_BACKWARD")
    if stride is None:
        stride = [1, 1, 1]
    if padding is None:
        padding = [0, 0, 0]
    if dilation is None:
        dilation = [1, 1, 1]
    kd, kh, kw = kernel_size
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    n, ci, d, h, w = input.shape
    co = grad_output.size(1)
    od, ho, wo = grad_output.shape[2], grad_output.shape[3], grad_output.shape[4]

    pad_d = pd
    pad_h = ph
    pad_w = pw
    tail_d = max(0, (d - 1) * sd + kd * dd - pd - od + 1)
    tail_h = max(0, (h - 1) * sh + kh * dh - ph - ho + 1)
    tail_w = max(0, (w - 1) * sw + kw * dw - pw - wo + 1)
    g_pad = torch.zeros(
        n,
        co,
        pad_d + od + tail_d,
        pad_h + ho + tail_h,
        pad_w + wo + tail_w,
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    g_pad[:, :, pad_d : pad_d + od, pad_h : pad_h + ho, pad_w : pad_w + wo] = (
        grad_output
    )

    gi = torch.zeros(n, ci, d, h, w, dtype=grad_output.dtype, device=grad_output.device)
    gw5 = torch.zeros(
        n, ci, kd, kh, kw, co, dtype=grad_output.dtype, device=grad_output.device
    )

    acc_dtype = (
        torch.float32
        if grad_output.dtype in (torch.float16, torch.bfloat16)
        else grad_output.dtype
    )
    x_flat = input.reshape(n, ci, d * h * w).to(acc_dtype)

    for i in range(kd):
        for j in range(kh):
            for k in range(kw):
                d0 = i * dd - pd + pad_d
                h0 = j * dh - ph + pad_h
                w0 = k * dw - pw + pad_w
                gtap = g_pad[
                    :,
                    :,
                    d0 : d0 + (d - 1) * sd + 1 : sd,
                    h0 : h0 + (h - 1) * sh + 1 : sh,
                    w0 : w0 + (w - 1) * sw + 1 : sw,
                ]
                gtap_f = gtap.reshape(n, co, d * h * w).to(acc_dtype)
                # grad_input: sum over (co, kd, kh, kw) of w[ci, co, taps] * gtap
                w_slice = weight[:, :, i, j, k].to(acc_dtype)  # (ci, co)
                gi += (
                    (w_slice.unsqueeze(0).expand(n, ci, co) @ gtap_f)
                    .to(gi.dtype)
                    .view(n, ci, d, h, w)
                )
                # grad_weight: sum over (n, id, ih, iw) of x * gtap
                gw5[:, :, i, j, k] = (x_flat @ gtap_f.transpose(1, 2)).sum(0)

    gw = gw5.sum(0).permute(0, 4, 1, 2, 3).contiguous()
    return gi, gw
