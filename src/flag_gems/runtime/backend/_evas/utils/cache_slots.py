"""Normalize physical cache slots before passing them to EVAS cache writers."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .entry import libentry
from .int64 import compare_words


@libentry()
@triton.jit(do_not_specialize=["size", "capacity"])
def _normalize_cache_slots(
    source,
    result,
    size,
    capacity,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    if WIDE:
        low = tl.load(source + 2 * offsets, valid, other=0)
        high = tl.load(source + 2 * offsets + 1, valid, other=0)
    else:
        low = tl.load(source + offsets, valid, other=0)
        high = low >> 31
    negative = high < 0
    bound = tl.full((BLOCK,), capacity, tl.uint32)
    zero = tl.full((BLOCK,), 0, tl.uint32)
    out_of_bounds = (~negative) & compare_words(low, high, bound, zero, "ge")
    tl.device_assert(~(out_of_bounds & valid), "slot index out of cache bounds")
    tl.store(result + offsets, tl.where(negative | out_of_bounds, -1, low), valid)


def normalize_cache_slots(slots, capacity):
    """Map negative padding and out-of-range indices to -1 on device.

    Positive out-of-range indices are guarded with ``tl.device_assert`` in
    debug builds and safely skipped (mapped to ``-1``) in non-debug runs so
    cache writers avoid per-call host synchronization.
    """
    if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("cache slots must be an int32 or int64 vector")
    if not 0 <= capacity <= 2**31:
        raise NotImplementedError(
            "EVAS cache slot addressing supports up to 2**31 slots"
        )
    slots = slots.contiguous()
    if not slots.numel():
        return torch.empty(slots.shape, dtype=torch.int32, device=slots.device)

    wide = slots.dtype == torch.int64
    pointer = slots
    if wide:
        pointer = StridedBuffer(
            slots, shape=(2 * slots.numel(),), strides=(1,), dtype=torch.int32
        )
    result = torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
    with torch_device_fn.device(slots.device):
        _normalize_cache_slots[(triton.cdiv(slots.numel(), 1024),)](
            pointer,
            result,
            slots.numel(),
            capacity,
            WIDE=wide,
            BLOCK=1024,
            num_warps=1,
            num_stages=1,
        )
    return result
