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

"""Kunlunxin vendor override for ``aten::_convolution_mode``.

The generic implementation imports the generic ``flag_gems.ops.conv*`` entry
points directly, bypassing the Kunlunxin conv1d/conv2d/conv3d overrides and
running their XPU-unfriendly kernels.  Delegate to the vendor convolution
implementations instead.  For ``padding='same'`` the asymmetric PyTorch
padding (extra pad on the trailing side) is obtained with a symmetric
ceil padding followed by trimming the leading extra output slice.
"""

import logging
import warnings

from .conv1d import conv1d
from .conv2d import conv2d
from .conv3d import conv3d

logger = logging.getLogger(__name__)


def _as_tuple(value, ndim):
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,) * ndim


def convolution_mode(input, weight, bias, stride, padding, dilation, groups):
    logger.debug("GEMS_KUNLUNXIN CONVOLUTION_MODE")
    spatial_ndim = weight.ndim - 2
    if padding not in ("same", "valid"):
        raise ValueError(
            f"Invalid padding string: {padding!r}, should be one of {{'same', 'valid'}}"
        )
    if spatial_ndim not in (1, 2, 3):
        raise ValueError(
            f"Unsupported convolution with {spatial_ndim} spatial dimensions"
        )

    if padding == "same":
        stride_t = _as_tuple(stride, spatial_ndim)
        if any(s != 1 for s in stride_t):
            raise ValueError("padding='same' is not supported for strided convolutions")
        dilation_t = _as_tuple(dilation, spatial_ndim)
        kernel = weight.shape[-spatial_ndim:]
        pads = []
        offsets = []
        for k, d in zip(kernel, dilation_t):
            total = d * (k - 1)
            pads.append((total + 1) // 2)
            offsets.append(total % 2)
        pad_arg = tuple(pads) if spatial_ndim > 1 else pads[0]
        if spatial_ndim == 1:
            out = conv1d(input, weight, bias, stride, pad_arg, dilation, groups)
        elif spatial_ndim == 2:
            out = conv2d(input, weight, bias, stride, pad_arg, dilation, groups)
        else:
            out = conv3d(input, weight, bias, stride, pad_arg, dilation, groups)
        if any(offsets):
            index = [slice(None)] * out.ndim
            for axis_i, off in enumerate(offsets):
                if off:
                    index[out.ndim - spatial_ndim + axis_i] = slice(off, None)
            out = out[tuple(index)]
        return out

    if spatial_ndim == 1:
        return conv1d(input, weight, bias, stride, 0, dilation, groups)
    if spatial_ndim == 2:
        return conv2d(input, weight, bias, stride, 0, dilation, groups)
    return conv3d(input, weight, bias, stride, 0, dilation, groups)


def _convolution_mode(input, weight, bias, stride, padding, dilation, groups):
    warnings.warn(
        "_convolution_mode is deprecated and will be removed in a future release; "
        "use convolution_mode instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convolution_mode(input, weight, bias, stride, padding, dilation, groups)
