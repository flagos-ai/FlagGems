"""Construct int64 constants without narrowing their device storage to i32."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.full import check_dtype
from flag_gems.ops.full import full as _generic_full
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@triton.jit
def _fill_int64_words(
    out, n, low: tl.constexpr, high: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.where((offsets & 1) == 0, low, high)
    tl.store(out + offsets, value, offsets < n)


def full(size, fill_value, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_EVAS FULL")
    inferred_int64 = (
        dtype is None
        and isinstance(fill_value, int)
        and not isinstance(fill_value, bool)
    )
    if (
        (dtype != torch.int64 and not inferred_int64)
        or device is None
        or torch.device(device).type != "lpu"
    ):
        return _generic_full(
            size,
            fill_value,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )
    value = check_dtype(fill_value, torch.int64, device)
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError("value cannot be converted to type int64_t without overflow")
    value = int(value)
    out = torch.empty(size, dtype=torch.int64, device=device)
    if out.numel() == 0:
        return out

    # Reinterpret only the kernel pointer. The owning Tensor and its physical
    # shards retain their actual i64 dtype throughout gathering and scattering.
    words = StridedBuffer(
        out, shape=(2 * out.numel(),), strides=(1,), dtype=torch.int32
    )
    low, high = value & 0xFFFFFFFF, (value >> 32) & 0xFFFFFFFF
    low = low if low < 2**31 else low - 2**32
    high = high if high < 2**31 else high - 2**32
    with torch_device_fn.device(out.device):
        _fill_int64_words[(triton.cdiv(words.numel(), 1024),)](
            words, words.numel(), low, high, BLOCK=1024
        )
    return out


__all__ = ["full"]
