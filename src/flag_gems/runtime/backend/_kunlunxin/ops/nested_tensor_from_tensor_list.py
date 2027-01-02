import logging
import warnings
from typing import List, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

try:  # pragma: no cover - availability depends on the torch build
    from torch.nested._internal.nested_tensor import NestedTensor as _NestedTensor
except Exception:  # pragma: no cover
    _NestedTensor = None

_MAX_OFFSETS = 4


@triton.jit(do_not_specialize=["l0", "l1", "l2", "l3"])
def _offsets_kernel(offsets_ptr, l0, l1, l2, l3, NT: tl.constexpr):
    """Write [0, l0, l0+l1, ...] (NT+1 entries) into a device buffer.

    The nested tensor's offsets metadata lives on the device; computing it
    here avoids a per-call host->device copy (the generic path stages through
    pinned memory, which costs tens of microseconds per call on this backend).
    Uses a single 8-lane vector store: a scalar-only store loop costs ~47us
    per launch on this backend while the vector store is in the ~5us class
    (measured).
    """
    idx = tl.arange(0, 8)
    v = tl.zeros([8], tl.int64)
    v = tl.where(idx == 1, l0.to(tl.int64), v)
    if NT >= 2:
        v = tl.where(idx == 2, (l0 + l1).to(tl.int64), v)
    if NT >= 3:
        v = tl.where(idx == 3, (l0 + l1 + l2).to(tl.int64), v)
    if NT >= 4:
        v = tl.where(idx == 4, (l0 + l1 + l2 + l3).to(tl.int64), v)
    tl.store(offsets_ptr + idx, v, mask=idx < NT + 1)


def _build_nested(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Wrap packed values + offsets into a jagged nested tensor.

    ``torch.nested.nested_tensor_from_jagged`` (and the aten dispatch chain
    behind it) costs ~120us of pure Python/dispatch overhead on this backend.
    Constructing the same ``NestedTensor`` wrapper subclass directly skips the
    dispatch layer (~20us) with identical unbind/shape/value semantics.
    """
    if _NestedTensor is not None:
        result = _NestedTensor.__new__(_NestedTensor, values, offsets)
        result._values = values
        result._offsets = offsets
        result._lengths = None
        result._metadata_cache = {}
        return result
    return torch.nested.nested_tensor_from_jagged(  # allow-torch-compute: fallback
        values, offsets=offsets
    )


def nested_tensor_from_tensor_list(
    tensor_list: List[torch.Tensor],
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
):
    """Low-level operation that constructs a nested tensor from a list of
    tensors. Each element of ``tensor_list`` becomes a component of the
    resulting nested tensor."""

    logger.debug("GEMS_KUNLUNXIN NESTED_TENSOR_FROM_TENSOR_LIST")
    components = []
    for t in tensor_list:
        comp = t
        if device is not None:
            comp = comp.to(device)
        if dtype is not None:
            comp = comp.to(dtype)
        components.append(comp)
    if not components:
        raise RuntimeError("Expected a non-empty TensorList")

    device_ = components[0].device
    count = len(components)
    lengths = [c.shape[0] for c in components]
    values = torch.cat(components, dim=0)  # allow-torch-compute: bulk jagged copy

    if count <= _MAX_OFFSETS and device_.type in ("cuda", "xpu"):
        offsets = torch.empty_strided(
            (count + 1,), (1,), dtype=torch.int64, device=device_
        )
        padded = (lengths + [0] * _MAX_OFFSETS)[:_MAX_OFFSETS]
        _offsets_kernel[(1,)](
            offsets, padded[0], padded[1], padded[2], padded[3], NT=count
        )
    else:
        offsets_list = [0]
        for length in lengths:
            offsets_list.append(offsets_list[-1] + length)
        offsets = torch.tensor(offsets_list, dtype=torch.int64, device=device_)

    result = _build_nested(values, offsets)
    if pin_memory:
        result = result.pin_memory()
    return result


def _nested_tensor_from_tensor_list(
    tensor_list: List[torch.Tensor],
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
):
    warnings.warn(
        "_nested_tensor_from_tensor_list is deprecated and will be removed in a future release; "
        "use nested_tensor_from_tensor_list instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return nested_tensor_from_tensor_list(
        tensor_list, dtype, layout, device, pin_memory
    )


__all__ = ["_nested_tensor_from_tensor_list", "nested_tensor_from_tensor_list"]
