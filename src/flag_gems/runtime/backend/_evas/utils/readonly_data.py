# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS read-only data preparation API re-exported from FlagTree.

The installed FlagTree EVAS backend owns the residency registry and eager
preparation planner. This module provides stable FlagGems import paths and a
helper for shared-mode operators to reuse prepared die-0 replicas.
"""

from triton.backends.evas.eager import prepare_for_kernel
from triton.backends.evas.readonly_data import (
    ReadonlyDataCache,
    prepared_replicas,
    recover_pending_copies,
)


def _is_logically_contiguous(tensor) -> bool:
    if tensor.is_contiguous():
        return True
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


def prepared_die0(tensor):
    """Return a prepared die-0 replica for a registered contiguous LPU tensor.

    Returns ``None`` when no cache is active, ``tensor`` is unregistered, or
    ``tensor`` is not a logically contiguous LPU tensor. Used by shared-mode
    operators whose kernels cannot enter local-window planning so they still
    avoid per-launch staging copies of registered read-only weights/tables.
    """
    if (
        tensor is None
        or getattr(getattr(tensor, "device", None), "type", None) != "lpu"
        or not _is_logically_contiguous(tensor)
    ):
        return None
    ready = prepared_replicas(tensor, dies=(0,))
    return None if ready is None else ready[0]


def prepared_dual_replicas(tensor):
    """Return prepared ``(die0, die1)`` replicas for a registered LPU tensor."""
    if (
        tensor is None
        or getattr(getattr(tensor, "device", None), "type", None) != "lpu"
        or not _is_logically_contiguous(tensor)
    ):
        return None
    return prepared_replicas(tensor, dies=(0, 1))


def _aliases_any(tensor, outputs) -> bool:
    import torch

    if outputs is None:
        return False
    if isinstance(outputs, (tuple, list)):
        return any(
            out is not None and torch._C._is_alias_of(tensor, out) for out in outputs
        )
    return torch._C._is_alias_of(tensor, outputs)


def prepare_shared_readonly(tensor, *, out=None, name: str = "tensor"):
    """Resolve a prepared die-0 replica for a shared-mode read-only input.

    Falls back to ``tensor`` unchanged when unregistered, non-LPU, or
    non-contiguous. Raises ``ValueError`` if ``out`` aliases a prepared input.
    """
    ready = prepared_die0(tensor)
    if ready is not None:
        if _aliases_any(tensor, out):
            raise ValueError(
                f"Output buffer must not alias a prepared read-only {name}"
            )
        return ready
    return tensor


def preserve_readonly_contiguous(tensor):
    """Return ``tensor`` unchanged when already logically contiguous on LPU.

    Avoids allocating a detached copy for padded split LPU tensors so
    local-mode kernels keep the registered root identity for ReadonlyDataCache.
    """
    if tensor is None:
        return None
    if getattr(
        getattr(tensor, "device", None), "type", None
    ) == "lpu" and _is_logically_contiguous(tensor):
        return tensor
    return tensor.contiguous()


__all__ = [
    "ReadonlyDataCache",
    "prepare_for_kernel",
    "prepare_shared_readonly",
    "prepared_die0",
    "prepared_dual_replicas",
    "prepared_replicas",
    "preserve_readonly_contiguous",
    "recover_pending_copies",
]
