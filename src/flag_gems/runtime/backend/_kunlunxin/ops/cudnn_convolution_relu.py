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

"""Kunlunxin implementation of the fused cuDNN convolution + ReLU.

Why this override exists
------------------------
The generic implementation fuses bias and ReLU into implicit-GEMM Triton
kernels built around ``tl.dot``.  On the XPU backend those kernels do not
compute a usable result: the masked store of the dot result is dropped and
the activation is not applied (measured: bias-only/garbage outputs, 75%+
mismatches in `test_cudnn_convolution_relu_out`).  The vendor Triton conv
kernels are not a substitute either: the 2-D implicit-GEMM path measured
~985 ms per call on a (16,64,56,56) case and the vendor conv3d kernel writes
garbage or exhausts ``uni_sram``.

This override delegates the convolution to the native aten convolution kernel,
captured before FlagGems registers its own overrides -- the same pattern as
``_kunlunxin/ops/conv_transpose1d.py`` and ``conv_transpose3d.py``.  The
native kernel adds the bias inside its fp32 accumulator, so the sum is
rounded to the output dtype exactly once, as cuDNN does.

Precision
---------
The native fp16/bf16 convolution rounds partial sums in the low-precision
accumulator and misses the reference tolerance (measured: fp16 max abs error
6.2e-02 on (16,64,56,56)).  Running the same kernel in float32 and rounding
once on the way out is the correctly rounded fp32 answer; the fp32 copy is
freed immediately.  ReLU is then an exact pointwise epilogue (it only clips
already-rounded values), so it adds no rounding of its own.
"""

import logging

import torch

from flag_gems import runtime

logger = logging.getLogger(__name__)

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
_DISPATCH_KEY = runtime.device.dispatch_key
_NATIVE_KEY_SET = torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, _DISPATCH_KEY))

if _CAN_CAPTURE_NATIVE_KERNEL:
    _NATIVE_CONVOLUTION = torch.library.get_kernel(
        torch.ops.aten.convolution.default, _DISPATCH_KEY
    )
    try:
        _NATIVE_RELU = torch.library.get_kernel(
            torch.ops.aten.relu.default, _DISPATCH_KEY
        )
    except Exception:  # pragma: no cover - vendor torch always ships relu
        _NATIVE_RELU = None


def _relu(x):
    if _NATIVE_RELU is not None:
        return _NATIVE_RELU.call_boxed(_NATIVE_KEY_SET, x)
    return torch.relu(x)


def _check_input(input):
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ), f"cudnn_convolution_relu only supports float16/bfloat16/float32, got {input.dtype}"
    ndim = input.ndim - 2
    if ndim not in (1, 2, 3):
        raise ValueError(
            f"cudnn_convolution_relu only supports 1D, 2D, and 3D convolutions, "
            f"got input with {ndim} spatial dimensions"
        )
    return ndim


def _native_conv(input, weight, bias, stride, padding, dilation, groups, ndim):
    return _NATIVE_CONVOLUTION.call_boxed(
        _NATIVE_KEY_SET,
        input,
        weight,
        bias,
        list(stride),
        list(padding),
        list(dilation),
        False,
        [0] * ndim,
        groups,
    )


def _conv_relu(input, weight, bias, stride, padding, dilation, groups, ndim):
    """relu(conv + bias), rounded to the output dtype exactly once."""
    # The aten convolution takes a flat (C_out,) bias.
    if bias is not None:
        bias = bias.reshape(weight.shape[0])
    if input.dtype in (torch.float16, torch.bfloat16):
        # See the module docstring: the low-precision native kernels lose too
        # much in their partial sums; compute in fp32 and round once.
        conv = _native_conv(
            input.to(torch.float32),
            weight.to(torch.float32),
            None if bias is None else bias.to(torch.float32),
            stride,
            padding,
            dilation,
            groups,
            ndim,
        )
        return _relu(conv).to(input.dtype)
    conv = _native_conv(input, weight, bias, stride, padding, dilation, groups, ndim)
    return _relu(conv)


def _native_impl(input, weight, bias, stride, padding, dilation, groups, out):
    if not _CAN_CAPTURE_NATIVE_KERNEL:
        # Keep the generic path on older PyTorch without
        # torch.library.get_kernel (same fallback as conv_transpose1d).
        from flag_gems.ops.cudnn_convolution_relu import (
            cudnn_convolution_relu as _generic,
            cudnn_convolution_relu_out as _generic_out,
        )

        if out is None:
            return _generic(input, weight, bias, stride, padding, dilation, groups)
        return _generic_out(
            input, weight, bias, stride, padding, dilation, groups, out=out
        )
    ndim = _check_input(input)
    res = _conv_relu(input, weight, bias, stride, padding, dilation, groups, ndim)
    if out is None:
        return res
    out.copy_(res)
    return out


def cudnn_convolution_relu(
    input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
):
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION_RELU")
    return _native_impl(input, weight, bias, stride, padding, dilation, groups, None)


def cudnn_convolution_relu_out(
    input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, out=None
):
    logger.debug("GEMS_KUNLUNXIN CUDNN_CONVOLUTION_RELU_OUT")
    return _native_impl(input, weight, bias, stride, padding, dilation, groups, out)
