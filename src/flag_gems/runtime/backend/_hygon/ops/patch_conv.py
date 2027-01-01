# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def patch_conv2d_forward_kernel(
    X,
    W,
    Bias,
    Out,
    H,
    WIDTH,
    CO,
    OH,
    OW,
    BIAS_STRIDE,
    KH: tl.constexpr,
    KW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    patch = tl.program_id(0) * BM + tl.arange(0, BM)
    channel = tl.program_id(1) * BN + tl.arange(0, BN)
    base = batch * 3 * H * WIDTH + patch // OW * KH * WIDTH + patch % OW * KW
    acc = tl.full((BM, BN), 0, tl.float32)
    # Keep CHW order: changing the reduction tree can cross a BF16 midpoint
    # that becomes visible after cancellation with the bias.
    for k in range(3 * KH * KW):
        offset = k // (KH * KW) * H * WIDTH + k // KW % KH * WIDTH + k % KW
        x = tl.load(X + base + offset, patch < OH * OW, 0).to(tl.float32)
        w = tl.load(W + channel * (3 * KH * KW) + k, channel < CO, 0).to(tl.float32)
        acc = acc + x[:, None] * w[None, :]
    out = acc.to(tl.bfloat16)
    if Bias is not None:
        b = tl.load(Bias + channel * BIAS_STRIDE, channel < CO, 0)
        out = (out.to(tl.float32) + b[None, :].to(tl.float32)).to(tl.bfloat16)
    dst = (batch * CO + channel[None, :]) * OH * OW + patch[:, None]
    tl.store(Out + dst, out, (patch[:, None] < OH * OW) & (channel[None, :] < CO))


def patch_conv2d(input, weight, bias, output):
    batch, channels, oh, ow = output.shape
    grid = (triton.cdiv(oh * ow, 32), triton.cdiv(channels, 32), batch)
    with torch_device_fn.device(input.device.index):
        patch_conv2d_forward_kernel[grid](
            input,
            weight,
            bias,
            output,
            *input.shape[2:],
            channels,
            oh,
            ow,
            bias.stride(0) if bias is not None else 0,
            *weight.shape[2:],
            BM=32,
            BN=32,
            num_warps=4,
        )
