"""Equivalent scalar-output 3D convolution reduction using actual tensor strides."""

import triton
import triton.language as tl

from flag_gems.utils import libentry


@libentry()
@triton.jit
def conv3d_scalar_kernel(
    x,
    weight,
    out,
    bias,
    C: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    XCS: tl.constexpr,
    XDS: tl.constexpr,
    XHS: tl.constexpr,
    XWS: tl.constexpr,
    WCS: tl.constexpr,
    WDS: tl.constexpr,
    WHS: tl.constexpr,
    WWS: tl.constexpr,
    DD: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    D: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    channel = index // (KD * KH * KW)
    kd = index // (KH * KW) % KD
    kh = index // KW % KH
    kw = index % KW
    d = kd * DD - PD
    h = kh * DH - PH
    w = kw * DW - PW
    valid = (channel < C) & (d >= 0) & (d < D) & (h >= 0) & (h < H) & (w >= 0) & (w < W)
    values = tl.load(
        x + channel * XCS + d * XDS + h * XHS + w * XWS, valid, other=0
    ).to(tl.float32)
    weights = tl.load(
        weight + channel * WCS + kd * WDS + kh * WHS + kw * WWS, channel < C, other=0
    ).to(tl.float32)
    result = tl.sum(values * weights, 0) + tl.load(bias).to(tl.float32)
    tl.store(out, result)


def scalar_output(input, weight, output, bias, padding, dilation):
    # The generic host already allocated its exact original one-element
    # result. Read the existing logical tensors with their actual strides.
    _, channels, kd, kh, kw = weight.shape
    conv3d_scalar_kernel[(1,)](
        input,
        weight,
        output,
        bias,
        channels,
        kd,
        kh,
        kw,
        *input.stride()[1:],
        *weight.stride()[1:],
        *dilation,
        *padding,
        *input.shape[2:],
        BLOCK=triton.next_power_of_2(channels * kd * kh * kw),
    )
    return output
