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

"""Allocate an uninitialized per-channel affine quantized tensor.

``aten::empty_per_channel_affine_quantized(size, *, scales, zero_points,
axis, dtype, layout, device, pin_memory, memory_format)`` is a factory: it
allocates fresh storage and attaches the per-channel quantizer described by
``scales`` / ``zero_points`` / ``axis``.  The data buffer is uninitialized by
contract, so its contents are unspecified and no value comparison is
meaningful.

FlagGems installs this implementation on the ``QuantizedCUDA`` dispatch key
(ATen's BackendSelect kernel picks that key for a quantized CUDA factory), so
the implementation must not call ``torch._empty_per_channel_affine_quantized``
again -- that would dispatch straight back into this function.  ATen registers
one device-generic native function for both ``QuantizedCPU`` and
``QuantizedCUDA`` (``native_functions.yaml``: ``QuantizedCPU, QuantizedCUDA:
empty_per_channel_affine_quantized``), and that function allocates on the
device named by the ``device`` argument.  Redispatching to the
``QuantizedCPU`` registration therefore runs the native allocator exactly once
while bypassing the ``QuantizedCUDA`` entry installed here.

All argument validation (quantized dtype required, one-dimensional floating
point scales, matching element counts, per-channel zero-point handling,
``memory_format`` type checks, and the ``device=None`` -> CPU default) is
delegated unchanged to that native factory.
"""

import logging
import warnings

import torch

logger = logging.getLogger(__name__)

# See the module docstring: redispatch runs the native allocator without
# re-entering the QuantizedCUDA kernel that use_gems() installs.
_NATIVE_FACTORY_KEY = torch._C.DispatchKeySet(torch._C.DispatchKey.QuantizedCPU)
_NATIVE_FACTORY = torch.ops.aten._empty_per_channel_affine_quantized.default


def empty_per_channel_affine_quantized(
    size,
    *,
    scales,
    zero_points,
    axis,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=torch.contiguous_format,
):
    """Return a fresh per-channel affine quantized tensor with uninitialized data.

    Args:
        size: Shape of the output tensor.
        scales (torch.Tensor): One-dimensional floating point scales.
        zero_points (torch.Tensor): One-dimensional zero points; an integral
            dtype selects ``per_channel_affine`` and a floating point dtype
            selects ``per_channel_affine_float_qparams``.
        axis (int): Channel axis, stored verbatim.
        dtype (torch.dtype, optional): Quantized dtype (``quint8``, ``qint8``
            or ``qint32``); required by the native factory.
        layout, device, pin_memory, memory_format: Standard factory options.

    Returns:
        torch.Tensor: Quantized tensor carrying the requested quantizer.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMPTY_PER_CHANNEL_AFFINE_QUANTIZED")
    return _NATIVE_FACTORY.redispatch(
        _NATIVE_FACTORY_KEY,
        size,
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        memory_format=memory_format,
    )


def _empty_per_channel_affine_quantized(
    size,
    *,
    scales,
    zero_points,
    axis,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=torch.contiguous_format,
):
    warnings.warn(
        "_empty_per_channel_affine_quantized is deprecated "
        "and will be removed in a future release; "
        "use empty_per_channel_affine_quantized instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return empty_per_channel_affine_quantized(
        size,
        scales=scales,
        zero_points=zero_points,
        axis=axis,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        memory_format=memory_format,
    )
