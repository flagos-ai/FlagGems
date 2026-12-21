"""Helpers for materializing detached ``torch.inference_mode()`` views on LPU."""

import torch


def _is_non_overlapping_and_dense_layout(shape, strides) -> bool:
    """Pure-Python equivalent of ``is_non_overlapping_and_dense`` for non-empty tensors."""
    if not shape:
        return True
    if any(size == 0 for size in shape):
        return True
    dims = [(stride, size) for size, stride in zip(shape, strides) if size > 1]
    if not dims:
        return True
    dims.sort(key=lambda pair: pair[0])
    expected = 1
    for stride, size in dims:
        if stride != expected:
            return False
        expected *= size
    return True


def _has_mismatched_double_die_storage(value: torch.Tensor) -> bool:
    """Return True if a detached double-die view's logical shape disagrees with its storage."""
    split = value.split_dim() if hasattr(value, "split_dim") else -1
    if not isinstance(split, int) or split < 0 or value.numel() == 0:
        return False
    if split >= value.ndim:
        return True
    axis_size = value.shape[split]
    padded_axis = ((axis_size + 1) // 2) * 2
    expected_bytes = (value.numel() // axis_size) * padded_axis * value.element_size()
    return value.untyped_storage().nbytes() != expected_bytes


def materialize_detached_inference_view(value):
    """Materialize detached inference_mode views before launching EVAS kernels.

    Under ``torch.inference_mode()``, PyTorch drops ``tensor._base`` on views;
    passing a non-dense (e.g., 0-stride broadcast or column slice), non-zero-
    offset, or partial-storage reshaped view of a double-die tensor straight
    into FlagTree's buffer bridge raises either
    ``EVAS materialization needs a dense, zero-offset base`` or
    ``The split_dim's size of source tensor to be unziped must >= 2``.
    """
    if (
        isinstance(value, torch.Tensor)
        and value.device.type == "lpu"
        and value.is_inference()
        and getattr(value, "_base", None) is None
    ):
        if (
            value.storage_offset() != 0
            or _has_mismatched_double_die_storage(value)
            or not _is_non_overlapping_and_dense_layout(value.shape, value.stride())
        ):
            dst = torch.empty(value.shape, dtype=value.dtype, device=value.device)
            dst.copy_(value)
            return dst
    return value
