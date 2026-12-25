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
#
# Kunlunxin override: the generic epilogue kernel loads conv/z/bias with
# ``tl.load(..., mask=..., other=...)``.  On the XPU backend a masked load with
# mixed in/out-of-range lanes returns garbage, so every case failed with
# several-tens-of-percent mismatches.  Clamp the flat offsets to 0 and select
# the masked-out lanes instead; the convolution itself already runs through
# the vendor ``cudnn_convolution`` override.
import logging

import torch
import triton
import triton.language as tl

from .cudnn_convolution import cudnn_convolution

logger = logging.getLogger(__name__)

_EPILOGUE_BLOCK = 1024


@triton.jit
def _conv_add_relu_epilogue_xpu(
    conv_ptr,
    z_ptr,
    bias_ptr,
    out_ptr,
    alpha,
    total,
    plane,
    C,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # Clamp the flat index so every lane reads a valid address; masked-out
    # lanes are discarded with tl.where instead of the load's ``other``.
    safe = tl.where(mask, offs, 0)
    acc = tl.load(conv_ptr + safe).to(tl.float32)
    acc += alpha * tl.load(z_ptr + safe).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + (safe // plane) % C).to(tl.float32)
    acc = tl.where(mask, acc, 0.0)
    # ReLU as aten's is `max(x, 0)`, which propagates a NaN rather than dropping
    # it to 0.  ``tl.maximum(..., propagate_nan=ALL)`` drops a NaN lane for
    # float16 on XPU, so select on the fp32 comparison instead: NaN fails
    # ``acc < 0`` and is kept, -inf is clamped to 0.
    acc = tl.where(acc < 0.0, 0.0, acc)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _conv_add_relu(
    input, weight, z, alpha, bias, stride, padding, dilation, groups, out
):
    """Shared body of the functional and ``out=`` variants."""
    ndim = input.ndim - 2
    if ndim not in (1, 2, 3):
        raise ValueError(
            "cudnn_convolution_add_relu only supports 1D, 2D and 3D "
            f"convolutions, got input with {ndim} spatial dimensions"
        )
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise AssertionError(
            "cudnn_convolution_add_relu supports float16, bfloat16 and float32 "
            f"inputs, got {input.dtype}"
        )

    conv = cudnn_convolution(
        input,
        weight,
        padding=padding,
        stride=stride,
        dilation=dilation,
        groups=groups,
        benchmark=False,
        deterministic=False,
        allow_tf32=False,
    )
    dtype = conv.dtype
    out_channels = conv.shape[1]

    if out is not None:
        if out.dtype != dtype:
            # Same contract as ATen's out check: a mismatched out is an error,
            # not something to cast into.
            raise RuntimeError(
                f"Expected out tensor to have dtype {dtype}, but got {out.dtype}"
            )
        # Matches the autogen out variant, which resizes a mismatched out
        # (ATen does the same, warning that this will need an empty out later).
        if out.shape != conv.shape:
            out.resize_(conv.shape)

    # A zero-element output has nothing to fuse: relu of an empty tensor is
    # empty, and ATen returns the freshly allocated tensor unchanged.
    if conv.numel() == 0:
        return conv if out is None else out

    if bias is not None:
        if bias.numel() != out_channels:
            raise ValueError(
                f"cudnn_convolution_add_relu expects a bias with {out_channels} "
                f"elements, got {bias.numel()}"
            )
        bias = bias.contiguous().view(-1).to(dtype)
    if z.shape != conv.shape:
        z = z.expand(conv.shape).contiguous()
    elif not z.is_contiguous():
        z = z.contiguous()
    if z.dtype != dtype:
        z = z.to(dtype)

    if out is None:
        out = conv

    total = conv.numel()
    spatial = total // (conv.shape[0] * out_channels)
    grid = (triton.cdiv(total, _EPILOGUE_BLOCK),)
    _conv_add_relu_epilogue_xpu[grid](
        conv,
        z,
        bias if bias is not None else conv,
        out,
        1.0 if alpha is None else float(alpha),
        total,
        spatial,
        out_channels,
        HAS_BIAS=bias is not None,
        BLOCK=_EPILOGUE_BLOCK,
    )
    return out


def cudnn_convolution_add_relu(
    input,
    weight,
    z,
    alpha=None,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
):
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION_ADD_RELU")
    return _conv_add_relu(
        input, weight, z, alpha, bias, stride, padding, dilation, groups, None
    )


def cudnn_convolution_add_relu_out(
    input,
    weight,
    z,
    alpha=None,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    *,
    out,
):
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION_ADD_RELU_OUT")
    return _conv_add_relu(
        input, weight, z, alpha, bias, stride, padding, dilation, groups, out
    )
