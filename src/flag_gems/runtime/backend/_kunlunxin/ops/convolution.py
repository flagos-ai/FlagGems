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
# Kunlunxin override of ``convolution``.
#
# The generic implicit-GEMM kernel does not compute a usable result on the XPU
# backend: its 2-D masked store of the ``tl.dot`` result is dropped (the
# output buffer is left untouched), and masked loads with mixed lanes return
# garbage.  Every numerical case failed (test_convolution: 19 failed /
# 17 passed).  Delegate the convolution to the native aten convolution kernel,
# captured before FlagGems registers its own overrides -- the same pattern as
# ``_kunlunxin/ops/cudnn_convolution_relu.py`` and ``conv_transpose1d.py`` --
# while keeping the generic host contract (validation, output allocation,
# empty-tensor handling) through ``_convolution_impl(make_launcher=...)``.
import logging

import torch

from flag_gems import runtime
from flag_gems.ops.convolution import _convolution_impl

logger = logging.getLogger(__name__)

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
_DISPATCH_KEY = runtime.device.dispatch_key
_NATIVE_KEY_SET = torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, _DISPATCH_KEY))

if _CAN_CAPTURE_NATIVE_KERNEL:
    _NATIVE_CONVOLUTION = torch.library.get_kernel(
        torch.ops.aten.convolution.default, _DISPATCH_KEY
    )


def _native_convolution(
    x, w, bias, stride, padding, dilation, output_padding, transposed, groups
):
    return _NATIVE_CONVOLUTION.call_boxed(
        _NATIVE_KEY_SET,
        x,
        w,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )


def _make_launcher(grid):
    def launch(*args, **meta):
        x, w, out = args[0], args[1], args[3]
        has_bias = meta["HAS_BIAS"]
        transposed = bool(meta["TRANSPOSED"])
        ndim = x.dim() - 2
        stride = list(args[16:19][:ndim])
        padding = list(args[19:22][:ndim])
        dilation = list(args[22:25][:ndim])
        out_extent = list(args[7:10][:ndim])
        in_extent = list(args[10:13][:ndim])
        kvol, k12, k2 = args[13], args[14], args[15]
        kernel = [kvol // k12, k12 // k2, k2][:ndim]
        if transposed:
            output_padding = [
                out_extent[i]
                - (
                    (in_extent[i] - 1) * stride[i]
                    - 2 * padding[i]
                    + dilation[i] * (kernel[i] - 1)
                    + 1
                )
                for i in range(ndim)
            ]
        else:
            output_padding = [0] * ndim
        groups = int(x.shape[1] // args[5])
        bias = args[2] if has_bias else None
        res = _native_convolution(
            x,
            w,
            None,
            stride,
            padding,
            dilation,
            output_padding,
            transposed,
            groups,
        )
        if bias is not None:
            res = res + bias.reshape((1, -1) + (1,) * ndim)
        out.copy_(res)

    return launch


def convolution(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    logger.debug("GEMS_KUNLUNXIN CONVOLUTION")
    if not _CAN_CAPTURE_NATIVE_KERNEL:
        # Older PyTorch without torch.library.get_kernel keeps the generic path.
        from flag_gems.ops.convolution import convolution as _generic

        return _generic(
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
    return _convolution_impl(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        make_launcher=_make_launcher,
    )
