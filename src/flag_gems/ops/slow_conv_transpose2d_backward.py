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
    """Backward of ``slow_conv_transpose2d`` (groups=1, 2-D transpose).

    Composed from FlagGems primitives. Both gradients read the output gradient
    at the positions the forward used: position ``(ih, iw)`` of the input maps
    to ``(ih * sh - ph + kh * dh, iw * sw - pw + kw * dw)`` of the output, so
    each kernel tap contributes a strided view of the output gradient.

    * grad_input contracts the weight with those strided views.
    * grad_weight correlates the input with them.
    """
    logger.debug("GEMS SLOW_CONV_TRANSPOSE2D_BACKWARD")
    if stride is None:
        stride = [1, 1]
    if padding is None:
        padding = [0, 0]
    if dilation is None:
        dilation = [1, 1]
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    n, ci, h, w = input.shape
    co = grad_output.size(1)
    ho, wo = grad_output.shape[2], grad_output.shape[3]

    # Build the per-tap strided views of the output gradient. Positions that
    # fall outside the output gradient contribute zero, so each view is taken
    # from a zero-padded copy of grad_output.
    # head padding covers the taps whose offset (i * dh - ph) is negative
    # (the minimum is -ph); tail padding covers the taps that read past the
    # output extent.
    pad_h = ph
    pad_w = pw
    tail_h = max(0, (h - 1) * sh + kh * dh - ph - ho + 1)
    tail_w = max(0, (w - 1) * sw + kw * dw - pw - wo + 1)
    g_pad = torch.zeros(
        n,
        co,
        pad_h + ho + tail_h,
        pad_w + wo + tail_w,
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    g_pad[:, :, pad_h : pad_h + ho, pad_w : pad_w + wo] = grad_output

    gi = torch.zeros(n, ci, h, w, dtype=grad_output.dtype, device=grad_output.device)
    gw5 = torch.zeros(
        n, ci, kh, kw, co, dtype=grad_output.dtype, device=grad_output.device
    )

    acc_dtype = (
        torch.float32
        if grad_output.dtype in (torch.float16, torch.bfloat16)
        else grad_output.dtype
    )
    x_flat = input.reshape(n, ci, h * w).to(acc_dtype)

    for i in range(kh):
        for j in range(kw):
            # tap (i, j) reads g at (ih * sh - ph + i * dh, iw * sw - pw + j * dw),
            # i.e. g_pad offset (ih * sh + i * dh - ph + pad_h)
            h0 = i * dh - ph + pad_h
            w0 = j * dw - pw + pad_w
            gtap = g_pad[
                :, :, h0 : h0 + (h - 1) * sh + 1 : sh, w0 : w0 + (w - 1) * sw + 1 : sw
            ]
            # gtap: (n, co, h, w) — the output gradient sampled at the
            # positions this tap reads.
            gtap_f = gtap.reshape(n, co, h * w).to(acc_dtype)
            # grad_input: sum over (co, kh, kw) of w[ci, co, kh, kw] * gtap
            w_slice = weight[:, :, i, j].to(acc_dtype)  # (ci, co)
            gi += (
                (w_slice.unsqueeze(0).expand(n, ci, co) @ gtap_f)
                .to(gi.dtype)
                .view(n, ci, h, w)
            )
            # grad_weight: sum over (n, ih, iw) of x[ci, ih, iw] * gtap[co, ih, iw]
            # (n, ci, h*w) @ (n, h*w, co) -> (n, ci, co)
            gw5[:, :, i, j] = (x_flat @ gtap_f.transpose(1, 2)).sum(0)

    gw = gw5.sum(0).permute(0, 3, 1, 2).contiguous()
    return gi, gw
