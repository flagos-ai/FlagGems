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
import triton
import triton.language as tl

from flag_gems.ops.slow_conv_transpose3d import slow_conv_transpose3d

logger = logging.getLogger(__name__)


@triton.jit
def _slow_conv_dilated3d_backward_weight_kernel(
    grad_ptr,
    input_ptr,
    weight_grad_ptr,
    N,
    CO,
    CI,
    D,
    H,
    W,
    DO,
    HO,
    WO,
    SPATIAL,
    grad_sN,
    grad_sC,
    grad_sD,
    grad_sH,
    grad_sW,
    input_sN,
    input_sC,
    input_sD,
    input_sH,
    input_sW,
    weight_grad_sN,
    weight_grad_sC,
    weight_grad_sD,
    weight_grad_sH,
    weight_grad_sW,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    DD,
    DH,
    DW,
    FP64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    kw = pid % KW
    tmp = pid // KW
    kh = tmp % KH
    tmp = tmp // KH
    kd = tmp % KD
    tmp = tmp // KD
    ci = tmp % CI
    co = tmp // CI

    offsets = tl.arange(0, BLOCK)
    if FP64:
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for n in range(N):
        for start in range(0, SPATIAL, BLOCK):
            sp = start + offsets
            sp_mask = sp < SPATIAL
            od = sp // (HO * WO)
            rem = sp - od * (HO * WO)
            oh = rem // WO
            ow = rem - oh * WO

            id_ = od * SD + kd * DD - PD
            ih = oh * SH + kh * DH - PH
            iw = ow * SW + kw * DW - PW
            valid = (
                sp_mask
                & (id_ >= 0)
                & (id_ < D)
                & (ih >= 0)
                & (ih < H)
                & (iw >= 0)
                & (iw < W)
            )

            grad_offsets = (
                n * grad_sN + co * grad_sC + od * grad_sD + oh * grad_sH + ow * grad_sW
            )
            input_offsets = (
                n * input_sN
                + ci * input_sC
                + id_ * input_sD
                + ih * input_sH
                + iw * input_sW
            )
            grad = tl.load(grad_ptr + grad_offsets, mask=valid, other=0.0)
            inp = tl.load(input_ptr + input_offsets, mask=valid, other=0.0)
            if FP64:
                acc += grad.to(tl.float64) * inp.to(tl.float64)
            else:
                acc += grad.to(tl.float32) * inp.to(tl.float32)

    result = tl.sum(acc, axis=0)
    out_offsets = (
        co * weight_grad_sN
        + ci * weight_grad_sC
        + kd * weight_grad_sD
        + kh * weight_grad_sH
        + kw * weight_grad_sW
    )
    tl.store(weight_grad_ptr + out_offsets, result)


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

    The input gradient uses the FlagGems transposed-convolution primitive.
    The weight gradient is a direct reduction over the output-gradient
    positions, avoiding large temporary im2col matrices.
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

    gw = torch.empty_like(weight)
    grid = (weight.numel(),)
    _slow_conv_dilated3d_backward_weight_kernel[grid](
        grad_output,
        input,
        gw,
        n,
        weight.size(0),
        ci,
        d,
        h,
        w,
        do,
        ho,
        wo,
        do * ho * wo,
        grad_output.stride(0),
        grad_output.stride(1),
        grad_output.stride(2),
        grad_output.stride(3),
        grad_output.stride(4),
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        input.stride(4),
        gw.stride(0),
        gw.stride(1),
        gw.stride(2),
        gw.stride(3),
        gw.stride(4),
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
        FP64=input.dtype == torch.float64,
        BLOCK=256,
    )
    return gi, gw
