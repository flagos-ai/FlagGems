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

"""Allocate an uninitialized per-tensor affine quantized tensor.

``aten::empty_affine_quantized(size, *, dtype, layout, device, pin_memory,
scale, zero_point, memory_format)`` is a factory with **no tensor argument**:
it allocates fresh storage and attaches the per-tensor quantizer described by
``scale`` / ``zero_point``.  The buffer is uninitialized by contract, so there
is nothing for a Triton kernel to compute -- the work is the allocation and the
construction of the quantizer.

On this backend the quantized aten surface is installed by the GCU quantized
bridge (``quantized_max_pool2d._install_gcu_quantized_bridge``) at the
``QuantizedPrivateUse1`` dispatch key, so dispatched calls land here instead of
failing with "Could not run ... with arguments from the 'Quantizedgcu'
backend".  The default overload simply redispatches to the native
``QuantizedCPU`` registration: that factory is device-generic and allocates
exactly once on the device named by the ``device`` argument (GCU storage with a
real quantizer comes back), so no re-entry protection is needed beyond the
redispatch itself.

The ``.out`` overload cannot reuse that trick.  The redispatched native path
for the ``.out`` schema is the auto-generated composite, whose in-place
quantizer update runs through native quantized-copy machinery that never
reaches the ``QuantizedPrivateUse1`` world: a GCU destination silently keeps
its old ``q_scale()`` / ``q_zero_point()`` (measured; a CPU destination is
updated correctly).  The replacement is therefore built explicitly through the
working default overload and adopted wholesale with ``out.data = ...`` -- the
only Python-level way to install a new quantizer on an existing quantized
tensor.  The swap keeps the Python identity (``result is out``).

Semantics of the ``.out`` variant, pinned against the native CPU ``.out`` on
2026-11-12:

* the requested ``memory_format`` is validated but the geometry follows
  ``out``: an unchanged size keeps ``out``'s strides, a changed size resizes
  contiguously;
* a non-quantized ``out`` fails inside the factory with the native
  "Creation of quantized tensor requires quantized dtype" error;
* a per-channel ``out`` is rejected with the native "Quantized Copy only works
  with same qscheme" error.
"""

import logging
import warnings

import torch

logger = logging.getLogger(__name__)

# See the module docstring: redispatch runs the native allocator without
# re-entering the GCU quantized-bridge kernel for the default overload.
_NATIVE_FACTORY_KEY = torch._C.DispatchKeySet(torch._C.DispatchKey.QuantizedCPU)
_NATIVE_FACTORY = torch.ops.aten._empty_affine_quantized.default


def empty_affine_quantized(
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    scale=1.0,
    zero_point=0,
    memory_format=torch.contiguous_format,
):
    """Return a fresh per-tensor affine quantized tensor with uninitialized data.

    Args:
        size: Shape of the output tensor.
        dtype (torch.dtype, optional): Quantized dtype (``quint8``, ``qint8``
            or ``qint32``); required by the native factory.
        layout, device, pin_memory, memory_format: Standard factory options.
        scale (float): Quantization scale.
        zero_point (int): Quantization zero point.

    Returns:
        torch.Tensor: Quantized tensor carrying the requested quantizer.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMPTY_AFFINE_QUANTIZED")
    return _NATIVE_FACTORY.redispatch(
        _NATIVE_FACTORY_KEY,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        scale=scale,
        zero_point=zero_point,
        memory_format=memory_format,
    )


def _empty_affine_quantized_out(
    size,
    *,
    scale=1.0,
    zero_point=0,
    memory_format=torch.contiguous_format,
    out,
):
    """Resize ``out``, replace its quantizer, and return ``out``.

    Mirrors ``aten::_empty_affine_quantized.out``.  ``out`` must be a
    per-tensor-affine quantized tensor; the ``scale`` / ``zero_point``
    arguments replace the destination's quantizer (see the module docstring
    for why the native ``.out`` redispatch cannot be used on GCU storage).

    The replacement tensor is allocated through the default overload -- the
    device-generic native factory, which validates the dtype taken from
    ``out`` (a non-quantized ``out`` fails there with the native error) and
    allocates on ``out``'s device.  ``out.data = fresh`` then adopts storage,
    sizes, strides and the new quantizer in one step while keeping the Python
    identity; an unchanged size keeps ``out``'s strides and a changed size
    resizes contiguously, matching the native ``.out`` geometry.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMPTY_AFFINE_QUANTIZED_OUT")
    if not isinstance(memory_format, torch.memory_format):
        raise RuntimeError(
            "memory_format must be a torch.memory_format, got "
            + type(memory_format).__name__
        )
    size = tuple(size)
    fresh = empty_affine_quantized(
        list(size),
        dtype=out.dtype,
        device=out.device,
        scale=scale,
        zero_point=zero_point,
        memory_format=torch.contiguous_format,
    )
    if out.qscheme() != torch.per_tensor_affine:
        raise RuntimeError("Quantized Copy only works with same qscheme")
    if size == tuple(out.shape) and tuple(fresh.stride()) != tuple(out.stride()):
        fresh.set_(
            fresh.untyped_storage(),
            fresh.storage_offset(),
            size,
            tuple(out.stride()),
        )
    out.data = fresh
    return out


def _empty_affine_quantized(
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    scale=1.0,
    zero_point=0,
    memory_format=torch.contiguous_format,
):
    warnings.warn(
        "_empty_affine_quantized is deprecated "
        "and will be removed in a future release; "
        "use empty_affine_quantized instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return empty_affine_quantized(
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        scale=scale,
        zero_point=zero_point,
        memory_format=memory_format,
    )
