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

"""FlagGems implementation of ``aten::_copy_from``.

``aten::_copy_from(self, dst, non_blocking=False)`` copies ``self`` (the
source) into ``dst`` in place and returns ``dst``.  The implementation delegates
the copy semantics to the resolved ``flag_gems.copy_`` function so backend
specializations (including MUSA lazy-view handling and Ascend stride/large-grid
handling) are reused instead of duplicated.

Some cases cannot be expressed by the FlagGems path (for example cross-device
transfers, overlapping aliases, or layouts unsupported by a backend).  Such a
case can re-enter ``_copy_from`` through PyTorch's ``copy_`` fallback.  The
re-entry is detected with a thread-local guard and delegated to the native
``_copy_from`` kernel captured before FlagGems registers over it.  The decision
is made before any kernel is launched; no retry is attempted after a kernel has
started.
"""

import logging
import threading

import torch

from flag_gems import runtime

logger = logging.getLogger(__name__)

# Capture the native kernel at import time, before FlagGems registers its own
# implementation on the device dispatch key. Calling the captured handle later
# bypasses the dispatcher, so unsupported cases never re-enter this function.
_NATIVE_COPY_FROM = None
_DEVICE_KEYSET = None

if hasattr(torch.library, "get_kernel"):
    try:
        _NATIVE_COPY_FROM = torch.library.get_kernel(
            torch.ops.aten._copy_from.default, runtime.device.dispatch_key
        )
        _DEVICE_KEYSET = torch._C.DispatchKeySet(
            getattr(torch._C.DispatchKey, runtime.device.dispatch_key)
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _NATIVE_COPY_FROM = None
        logger.debug("Cannot capture native aten::_copy_from kernel: %s", exc)


def _has_native_copy_from() -> bool:
    """Return whether the current backend has a native ``_copy_from`` kernel."""
    return _NATIVE_COPY_FROM is not None


def _native_copy_from(src: torch.Tensor, dst: torch.Tensor, non_blocking: bool):
    if _NATIVE_COPY_FROM is not None:
        return _NATIVE_COPY_FROM.call_boxed(
            _DEVICE_KEYSET, src, dst, bool(non_blocking)
        )
    raise NotImplementedError(
        "FlagGems _copy_from cannot handle this layout/device combination and "
        "the native aten::_copy_from kernel is unavailable"
    )


_reentry = threading.local()

# Large strided copies are common in vLLM attention (packed QKV views and
# KV-cache tensors). The generic pointwise copy kernel is several times slower
# than the captured MUSA copy primitive for these shapes, so keep the
# performance-gated native delegation in this FlagGems-owned entry point;
# contiguous and smaller copies stay on the FlagGems copy kernels.
_LARGE_MUSA_COPY_ELEMENTS = 1_000_000


def _validate_broadcast(src: torch.Tensor, dst: torch.Tensor) -> None:
    if src.shape == dst.shape:
        return
    try:
        broadcast_shape = torch.broadcast_shapes(dst.shape, src.shape)
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from exc
    if torch.Size(broadcast_shape) != dst.shape:
        raise RuntimeError(
            f"The broadcast shape {broadcast_shape} does not match destination "
            f"shape {tuple(dst.shape)}"
        )


def _raise_if_internal_overlap(dst: torch.Tensor) -> None:
    checker = getattr(torch, "_debug_has_internal_overlap", None)
    if checker is not None and checker(dst) == 1:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location. Please clone() the "
            "tensor before performing the operation."
        )


def _can_delegate_large_musa_copy(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Gate the large, non-contiguous MUSA copy fast path.

    Only same-shape/same-dtype MUSA strided copies without alias or lazy
    conjugate/negative views are delegated. Contiguous copies stay on the
    FlagGems ``_flat_copy_kernel`` path, and all edge cases remain on the
    existing FlagGems/native fallback logic.
    """
    if _NATIVE_COPY_FROM is None:
        return False
    if src.device.type != "musa" or dst.device != src.device:
        return False
    if src.shape != dst.shape or src.dtype != dst.dtype:
        return False
    if src.layout != torch.strided or dst.layout != torch.strided:
        return False
    if src.is_quantized or dst.is_quantized:
        return False
    if src.is_neg() or dst.is_neg() or src.is_conj() or dst.is_conj():
        return False
    if src.is_contiguous() and dst.is_contiguous():
        return False
    if src.numel() < _LARGE_MUSA_COPY_ELEMENTS:
        return False
    if torch._C._is_alias_of(dst, src):
        return False
    return True


def copy_from(
    src: torch.Tensor,
    dst: torch.Tensor,
    non_blocking: bool = False,
) -> torch.Tensor:
    """Copy ``src`` into ``dst`` in place and return ``dst``.

    This implements the PyTorch schema
    ``aten::_copy_from(Tensor self, Tensor dst, bool non_blocking=False) -> Tensor``.
    The destination tensor's storage is mutated in place; no output alias is
    newly allocated. ``non_blocking`` is forwarded to ``flag_gems.copy_`` and
    the native fallback for transfers that require PyTorch's cross-device path.
    """
    if not isinstance(src, torch.Tensor) or not isinstance(dst, torch.Tensor):
        raise TypeError("aten::_copy_from expects Tensor arguments")

    # A backend ``copy_`` fallback can redispatch back into ``_copy_from``.
    # Use the captured native kernel for that re-entry to avoid recursion.
    if getattr(_reentry, "active", False):
        return _native_copy_from(src, dst, non_blocking)

    if dst._is_zerotensor():
        raise RuntimeError(
            "ZeroTensors are immutable. Please use the materialized zero tensor "
            "obtained using .clone() if you want a mutable tensor."
        )

    if dst.numel() == 0:
        _validate_broadcast(src, dst)
        if dst.layout != torch.strided or dst.is_quantized:
            return _native_copy_from(src, dst, non_blocking)
        return dst

    if src._is_zerotensor() and not dst._is_zerotensor():
        if dst.layout != torch.strided or dst.is_quantized:
            return _native_copy_from(src, dst, non_blocking)
        _validate_broadcast(src, dst)
        _raise_if_internal_overlap(dst)
        # Use a FlagGems kernel rather than invoking a PyTorch compute op from
        # this host entry point.
        from flag_gems.ops.zeros import zero_ as gems_zero_

        logger.debug("GEMS COPY_FROM")
        return gems_zero_(dst)

    _raise_if_internal_overlap(dst)

    if _can_delegate_large_musa_copy(src, dst):
        return _native_copy_from(src, dst, non_blocking)

    import flag_gems

    copy_impl = getattr(flag_gems, "copy_", None)
    if copy_impl is None:
        return _native_copy_from(src, dst, non_blocking)

    logger.debug("GEMS COPY_FROM")
    _reentry.active = True
    try:
        return copy_impl(dst, src, non_blocking)
    finally:
        _reentry.active = False
