"""Unified ``out=`` tensor validation, resizing, aliasing, and commit helpers for EVAS."""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import torch

from .inference_views import _has_mismatched_double_die_storage


def has_internal_overlap(tensor: torch.Tensor) -> bool:
    """Return True if two distinct logical coordinates map to the same memory slot."""
    if tensor.numel() <= 1:
        return False
    dims = [
        (stride, size)
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1
    ]
    if any(stride == 0 for stride, _ in dims):
        return True
    dims.sort(key=lambda pair: pair[0])
    max_offset = 0
    for stride, size in dims:
        if stride <= max_offset:
            return True
        max_offset += (size - 1) * stride
    return False


def is_direct_writable_dense(tensor: torch.Tensor) -> bool:
    """Return True when ``tensor`` is a dense, zero-offset, non-overlapping LPU buffer."""
    if has_internal_overlap(tensor):
        return False
    if tensor.storage_offset() != 0 or not tensor.is_contiguous():
        return False
    if tensor.device.type == "lpu" and _has_mismatched_double_die_storage(tensor):
        return False
    return True


def _default_alloc(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=device)


def prepare_out_tensor(
    out: Optional[torch.Tensor],
    expected_shape: Iterable[int],
    expected_dtype: torch.dtype,
    expected_device: torch.device,
    *,
    inputs: Iterable[Optional[torch.Tensor]] = (),
    alloc_fn: Optional[
        Callable[[tuple[int, ...], torch.dtype, torch.device], torch.Tensor]
    ] = None,
    allow_direct_write: Optional[Callable[[torch.Tensor], bool]] = None,
    reject_overlap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Validate/prepare an optional ``out`` tensor and return ``(public_out, target, shape)``.

    Enforces PyTorch's ``out=`` contract uniformly across EVAS ops:
    1. Checks ``out.dtype`` and ``out.device`` before mutating ``out``.
    2. Rejects internal memory overlap when ``reject_overlap`` is enabled and
       ``out`` already has the target shape.
    3. Resizes empty or wrong-shaped ``out`` tensors to ``expected_shape``
       (deferring resize until :func:`commit_out_tensor` if ``out`` aliases an
       input so the inputs stay intact during kernel execution).
    4. Writes directly into ``out`` on the fast path when ``out`` has the exact
       shape, does not alias any input, and passes ``allow_direct_write``;
       otherwise stages into a fresh dense buffer committed via ``copy_``.
    """
    shape = tuple(int(d) for d in expected_shape)
    alloc = _default_alloc if alloc_fn is None else alloc_fn

    if out is None:
        buf = alloc(shape, expected_dtype, expected_device)
        return buf, buf, shape

    if out.dtype != expected_dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {expected_dtype}, "
            f"but got {out.dtype} instead"
        )
    if out.device != expected_device:
        raise RuntimeError(
            f"Expected out tensor to be on device {expected_device}, "
            f"but got {out.device}"
        )

    needs_resize = tuple(out.shape) != shape
    if not needs_resize and reject_overlap and has_internal_overlap(out):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location. Please clone() the "
            "tensor before performing the operation."
        )

    aliases_input = any(
        isinstance(inp, torch.Tensor) and torch._C._is_alias_of(inp, out)
        for inp in inputs
    )

    if needs_resize and not aliases_input:
        # Fail fast on non-resizable views before launching compute.
        out.resize_(shape)

    direct_check = (
        is_direct_writable_dense if allow_direct_write is None else allow_direct_write
    )
    if not needs_resize and not aliases_input and direct_check(out):
        return out, out, shape

    return out, alloc(shape, expected_dtype, expected_device), shape


def commit_out_tensor(
    public_out: torch.Tensor,
    target: torch.Tensor,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    """Commit staged ``target`` results into ``public_out`` (resizing if needed)."""
    if target is public_out:
        return public_out
    if tuple(public_out.shape) != expected_shape:
        public_out.resize_(expected_shape)
    if target.numel() > 0:
        public_out.copy_(target)
    return public_out
