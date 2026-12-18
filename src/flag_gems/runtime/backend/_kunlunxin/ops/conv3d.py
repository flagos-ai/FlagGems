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
#
# kunlunxin (XPU) re-implementation of conv3d.
#
# The generic Triton direct kernel (flag_gems/ops/conv3d.py, which this
# backend used to carry a copy of) miscomputes on this backend: against the
# CPU float64 reference over tests/test_conv3d.py it returns inf/garbage
# (100% of the elements mismatch; e.g. max abs error 1.8e+01 for
# (2, 3, 9, 9, 9) x (3, 3, 3, 3, 3), float32), for integer padding as much
# as for the 'valid'/'same' string modes.
#
# Delegate to the native aten convolution kernel instead, captured at import
# time before FlagGems registers its own overrides -- the same pattern this
# backend already uses for conv_transpose1d / conv_transpose3d.  The native
# kernel is correct here (max abs error 1e-5 against the CPU reference over
# the same matrix) and keeps the full dtype, bias, grouped and dilated
# contract.
#
# The string padding modes are resolved here because the aten kernel only
# takes integer padding.  For 'same' the per-dimension pad is
# ceil(dilation * (kernel - 1) / 2); when the total padding is odd the
# symmetric launch produces one extra output on each side, so the extra
# leading slice is dropped afterwards.  This reproduces torch's
# floor-left/ceil-right split exactly.
#
# float16 runs through float32: the native kernel rounds intermediates to
# float16 and misses the test tolerance against a float64 reference (1-2% of
# the elements, up to 2e-3 absolute), the same reason the previous
# implementation promoted half inputs.  The casts are elementwise launches.
import logging
import math

import torch

from flag_gems import runtime

logger = logging.getLogger(__name__)

_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")

if _CAN_CAPTURE_NATIVE_KERNEL:
    # Captured at import time, before FlagGems registers its own override, so
    # this is the vendor's kernel and not a re-entry into FlagGems.
    _NATIVE_CONVOLUTION = torch.library.get_kernel(
        torch.ops.aten.convolution.default,  # torch-ok: native kernel capture
        runtime.device.dispatch_key,
    )
    _NATIVE_KEY_SET = torch._C.DispatchKeySet(
        getattr(torch._C.DispatchKey, runtime.device.dispatch_key)
    )
else:
    _NATIVE_CONVOLUTION = None
    _NATIVE_KEY_SET = None


def _triple(value, name):
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise RuntimeError(f"conv3d(): {name} must have 3 elements")
        return [int(v) for v in value]
    return [int(value)] * 3


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_KUNLUNXIN CONV3D")

    if _NATIVE_CONVOLUTION is None:
        # Older PyTorch without torch.library.get_kernel: keep the generic path.
        from flag_gems.ops.conv3d import conv3d as _generic

        return _generic(input, weight, bias, stride, padding, dilation, groups)

    assert weight.ndim == 5, "Weights must be 5D, received shape {weight.shape}"
    assert (
        bias is None or bias.ndim == 1
    ), "Bias must be 1D, received shape {bias.shape}"

    assert (
        input.shape[1] == groups * weight.shape[1]
    ), "Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
    assert (
        bias is None or weight.shape[0] == bias.shape[0]
    ), "Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

    stride3 = _triple(stride, "stride")
    dilation3 = _triple(dilation, "dilation")

    crop = None
    if isinstance(padding, str):
        if padding == "same":
            assert stride3 == [1, 1, 1], (
                "Doesn't support any stride values other than 1 in "
                f"padding = 'same' mode, received stride value {stride}"
            )
            padding3 = [
                math.ceil(d * (k - 1) / 2) for d, k in zip(dilation3, weight.shape[2:])
            ]
            # odd totals pad one extra element on both sides
            crop = [
                max(0, 2 * p - d * (k - 1))
                for p, d, k in zip(padding3, dilation3, weight.shape[2:])
            ]
        elif padding == "valid":
            padding3 = [0, 0, 0]
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, "
                "only 'valid'/'same' are allowed."
            )
    elif isinstance(padding, (list, tuple)):
        padding3 = [int(p) for p in padding]
    else:
        padding3 = [int(padding)] * 3

    out_dtype = input.dtype
    if out_dtype == torch.float16:
        input = input.to(torch.float32)
        weight = weight.to(torch.float32)
        if bias is not None:
            bias = bias.to(torch.float32)

    out = _NATIVE_CONVOLUTION.call_boxed(
        _NATIVE_KEY_SET,
        input,
        weight,
        bias,
        stride3,
        padding3,
        dilation3,
        False,
        [0, 0, 0],
        groups,
    )

    if out_dtype == torch.float16:
        out = out.to(torch.float16)

    # Crop after the cast: slicing is a view, while casting a strided slice
    # would pay for a whole extra strided copy.
    if crop is not None and any(crop):
        out = out.narrow(2, crop[0], out.shape[2] - crop[0])
        out = out.narrow(3, crop[1], out.shape[3] - crop[1])
        out = out.narrow(4, crop[2], out.shape[4] - crop[2])

    return out
