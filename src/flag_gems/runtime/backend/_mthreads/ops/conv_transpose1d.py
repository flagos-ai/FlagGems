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

from flag_gems.ops.conv_transpose1d import conv_transpose1d as default_conv_transpose1d
from flag_gems.ops.conv_transpose1d import (
    conv_transpose1d_output_size as conv_transpose1d_output_size,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


@libentry()
@triton.jit
def _ct1d_dot(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    x_n,
    x_c,
    x_l,
    w_ic,
    w_oc,
    w_k,
    b_s,
    icpg,
    ocpg,
    L_in,
    L_out,
    out_c,
    M_BLOCKS: tl.constexpr,
    OC_BLOCKS: tl.constexpr,
    K: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_IC: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pg = tl.program_id(2)

    r = pid0 // M_BLOCKS
    m = (pid0 % M_BLOCKS) * BLOCK_M + tl.arange(0, BLOCK_M)

    n = pid1 // OC_BLOCKS
    oc = (pid1 % OC_BLOCKS) * BLOCK_OC + tl.arange(0, BLOCK_OC)
    ic = tl.arange(0, BLOCK_IC)

    m_r = (L_out - r + stride - 1) // stride
    m_valid = m < m_r
    o_pos = r + m * stride

    mco = oc < ocpg
    x_base = x_ptr + n * x_n + pg * (icpg * x_c)
    w_base = w_ptr + pg * (icpg * w_ic) + oc * w_oc

    acc = tl.zeros((BLOCK_OC, BLOCK_M), dtype=tl.float32)
    ic_blocks = (icpg + BLOCK_IC - 1) // BLOCK_IC

    for k in tl.static_range(0, K):
        num = r + (padding - k * dilation)
        if num % stride == 0:
            i = m + num // stride
            iv = m_valid & (i >= 0) & (i < L_in)
            for icb in range(0, ic_blocks):
                icf = icb * BLOCK_IC + ic
                mico = icf < icpg
                xt = tl.load(
                    x_base + icf[:, None] * x_c + i[None, :] * x_l,
                    mask=mico[:, None] & iv[None, :],
                    other=0.0,
                )
                wt = tl.load(
                    w_base[:, None] + icf[None, :] * w_ic + k * w_k,
                    mask=mco[:, None] & mico[None, :],
                    other=0.0,
                )
                # Preserve FP32 inputs; narrowing them loses convolution accuracy.
                acc += tl.dot(wt, xt, allow_tf32=False)

    if HAS_BIAS:
        bv = tl.load(b_ptr + (pg * ocpg + oc) * b_s, mask=mco, other=0.0).to(tl.float32)
        acc += bv[:, None]

    off = (n * out_c + pg * ocpg + oc)[:, None] * L_out + o_pos[None, :]
    tl.store(
        o_ptr + off,
        acc.to(o_ptr.dtype.element_ty),
        mask=mco[:, None] & m_valid[None, :],
    )


@libentry()
@triton.jit
def _ct1d_fma(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    x_n,
    x_c,
    x_l,
    w_ic,
    w_oc,
    w_k,
    b_s,
    icpg,
    ocpg,
    L_in,
    L_out,
    out_c,
    M_BLOCKS: tl.constexpr,
    OC_BLOCKS: tl.constexpr,
    K: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pg = tl.program_id(2)

    r = pid0 // M_BLOCKS
    m = (pid0 % M_BLOCKS) * BLOCK_M + tl.arange(0, BLOCK_M)

    n = pid1 // OC_BLOCKS
    oc = (pid1 % OC_BLOCKS) * BLOCK_OC + tl.arange(0, BLOCK_OC)

    m_r = (L_out - r + stride - 1) // stride
    m_valid = m < m_r
    o_pos = r + m * stride

    mco = oc < ocpg
    x_base = x_ptr + n * x_n + pg * (icpg * x_c)
    w_base = w_ptr + pg * (icpg * w_ic) + oc * w_oc

    acc = tl.zeros((BLOCK_OC, BLOCK_M), dtype=tl.float32)

    for k in tl.static_range(0, K):
        num = r + (padding - k * dilation)
        if num % stride == 0:
            i = m + num // stride
            iv = m_valid & (i >= 0) & (i < L_in)
            for ci in range(0, icpg):
                xv = tl.load(x_base + ci * x_c + i * x_l, mask=iv, other=0.0).to(
                    tl.float32
                )
                wv = tl.load(w_base + ci * w_ic + k * w_k, mask=mco, other=0.0).to(
                    tl.float32
                )
                acc += wv[:, None] * xv[None, :]

    if HAS_BIAS:
        bv = tl.load(b_ptr + (pg * ocpg + oc) * b_s, mask=mco, other=0.0).to(tl.float32)
        acc += bv[:, None]

    off = (n * out_c + pg * ocpg + oc)[:, None] * L_out + o_pos[None, :]
    tl.store(
        o_ptr + off,
        acc.to(o_ptr.dtype.element_ty),
        mask=mco[:, None] & m_valid[None, :],
    )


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
    logger.debug("GEMS_MTHREADS CONV_TRANSPOSE1D")
    if (
        input.device.type != "musa"
        or input.dtype not in _SUPPORTED_DTYPES
        or weight.device != input.device
        or weight.dtype != input.dtype
        or not input.is_contiguous()
        or not weight.is_contiguous()
        or input.numel() == 0
        or weight.numel() == 0
        or (
            bias is not None
            and (
                bias.device != input.device
                or bias.dtype != input.dtype
                or bias.ndim != 1
                or not bias.is_contiguous()
            )
        )
    ):
        return default_conv_transpose1d(
            input, weight, bias, stride, padding, output_padding, groups, dilation
        )
    if type(stride) is not int:
        stride = int(stride[0])
    if type(padding) is not int:
        padding = int(padding[0])
    if type(output_padding) is not int:
        output_padding = int(output_padding[0])
    if type(dilation) is not int:
        dilation = int(dilation[0])

    if stride <= 0 or dilation <= 0 or padding < 0 or output_padding < 0:
        return default_conv_transpose1d(
            input, weight, bias, stride, padding, output_padding, groups, dilation
        )

    ndim = input.dim()
    if ndim == 2:
        input = input.unsqueeze(0)
        unbatched = True
    elif ndim == 3:
        unbatched = False
    else:
        raise RuntimeError(
            "Expected 2D or 3D input for conv_transpose1d, got %dD" % (ndim,)
        )

    N, C_in, L_in = input.shape
    wsh = weight.shape
    if len(wsh) != 3:
        raise RuntimeError("Expected 3D weight for conv_transpose1d")
    C_in_w, C_out_g, K = wsh

    if groups < 1:
        raise RuntimeError(
            "non-positive groups is not supported (groups=%d)" % (groups,)
        )
    if C_in % groups:
        raise RuntimeError(
            "in_channels %d is not divisible by groups %d" % (C_in, groups)
        )
    if C_in_w != C_in:
        raise RuntimeError(
            "weight in_channels %d does not match input channels %d" % (C_in_w, C_in)
        )
    C_out = C_out_g * groups
    if bias is not None and bias.numel() != C_out:
        raise RuntimeError(
            "bias size %d does not match out_channels %d" % (bias.numel(), C_out)
        )
    if output_padding:
        if output_padding >= stride and output_padding >= dilation:
            raise RuntimeError(
                "output_padding must be smaller than either stride or dilation"
            )

    L_out = conv_transpose1d_output_size(
        L_in, K, stride, padding, output_padding, dilation
    )
    if L_out <= 0:
        raise RuntimeError("calculated output size %d is not positive" % (L_out,))

    icpg = C_in // groups
    use_dot = icpg >= 16 and C_out_g >= 32
    # Channel-based tile sizes bound register use and avoid padded output lanes.
    if use_dot:
        if C_out_g >= 96:
            if icpg >= 32:
                bm, bic, boc, nw, ns = 128, 16, 64, 8, 2
            else:
                bm, bic, boc, nw, ns = 128, 8, 32, 8, 3
        else:
            bm, bic, boc, nw, ns = 64, 16, 32, 4, 3
    else:
        bm, bic, boc, nw, ns = 128, 16, (16 if C_out_g <= 16 else 32), 4, 3

    m_blocks = ((L_out + stride - 1) // stride + bm - 1) // bm
    oc_blocks = (C_out_g + boc - 1) // boc
    grid = (stride * m_blocks, N * oc_blocks, groups)

    out = torch.empty((N, C_out, L_out), device=input.device, dtype=input.dtype)
    sx = input.stride()
    sw = weight.stride()
    bs = 0 if bias is None else bias.stride(0)
    bptr = out if bias is None else bias
    has_bias = bias is not None

    with torch_device_fn.device(input.device):
        if use_dot:
            _ct1d_dot[grid](
                input,
                weight,
                bptr,
                out,
                sx[0],
                sx[1],
                sx[2],
                sw[0],
                sw[1],
                sw[2],
                bs,
                icpg,
                C_out_g,
                L_in,
                L_out,
                C_out,
                m_blocks,
                oc_blocks,
                K,
                stride,
                padding,
                dilation,
                has_bias,
                bm,
                bic,
                boc,
                num_warps=nw,
                num_stages=ns,
            )
        else:
            _ct1d_fma[grid](
                input,
                weight,
                bptr,
                out,
                sx[0],
                sx[1],
                sx[2],
                sw[0],
                sw[1],
                sw[2],
                bs,
                icpg,
                C_out_g,
                L_in,
                L_out,
                C_out,
                m_blocks,
                oc_blocks,
                K,
                stride,
                padding,
                dilation,
                has_bias,
                bm,
                boc,
                num_warps=nw,
                num_stages=ns,
            )

    if unbatched:
        return out.squeeze(0)
    return out
