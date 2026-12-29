"""EVAS adaptation of the FlashAttention KV cache writer."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.cache_slots import normalize_cache_slots
from ..utils.entry import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _reshape_and_cache_flash_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_ptr,
    key_token_stride,
    key_head_stride,
    value_token_stride,
    value_head_stride,
    key_block_stride,
    value_block_stride,
    cache_token_stride,
    cache_head_stride,
    block_size,
    head_size,
    HEAD_SIZE_POW2: tl.constexpr,
):
    head = tl.program_id(0)
    token = tl.program_id(1)
    slot = tl.load(slot_ptr + token)
    if slot < 0:
        return
    block = slot // block_size
    offset = slot % block_size
    d = tl.arange(0, HEAD_SIZE_POW2)
    valid = d < head_size
    k_val = tl.load(
        key_ptr + token * key_token_stride + head * key_head_stride + d,
        mask=valid,
        other=0,
    )
    tl.store(
        key_cache_ptr
        + block * key_block_stride
        + offset * cache_token_stride
        + head * cache_head_stride
        + d,
        k_val,
        mask=valid,
    )
    v_val = tl.load(
        value_ptr + token * value_token_stride + head * value_head_stride + d,
        mask=valid,
        other=0,
    )
    tl.store(
        value_cache_ptr
        + block * value_block_stride
        + offset * cache_token_stride
        + head * cache_head_stride
        + d,
        v_val,
        mask=valid,
    )


def reshape_and_cache_flash(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale
):
    logger.debug("GEMS_EVAS RESHAPE_AND_CACHE_FLASH")
    if kv_cache_dtype not in (
        "auto",
        "half",
        "float16",
        "bfloat16",
        "float",
        "float32",
    ):
        raise NotImplementedError(
            "EVAS reshape_and_cache_flash does not support quantized KV caches"
        )
    assert key.shape == value.shape
    assert key.ndim == 3 and key_cache.ndim == value_cache.ndim == 4
    assert key_cache.shape == value_cache.shape
    assert key_cache.shape[2:] == key.shape[1:]
    assert slot_mapping.numel() == key.shape[0]
    assert key.dtype == value.dtype == key_cache.dtype == value_cache.dtype
    assert key.stride(2) == value.stride(2) == 1
    assert key.stride(1) == value.stride(1) == key.shape[2]
    assert key_cache.stride(3) == value_cache.stride(3) == 1
    assert key_cache.stride(2) == value_cache.stride(2) == key.shape[2]
    assert key_cache.stride(1) == value_cache.stride(1) == key.shape[1] * key.shape[2]
    assert slot_mapping.stride(0) == 1
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot_mapping must contain int32 or int64 physical slots")
    if key_cache.shape[0] * key_cache.shape[1] > torch.iinfo(torch.int32).max:
        raise ValueError("physical cache slots exceed the int32 EVAS index range")

    num_tokens, num_heads, head_size = key.shape
    if num_tokens == 0:
        return

    slots = normalize_cache_slots(
        slot_mapping.to(key.device), key_cache.shape[0] * key_cache.shape[1]
    )
    key_source = (
        key.contiguous()
        if (
            key.device.type == "lpu"
            and key.split_dim() != -1
            and (not key.is_contiguous() or key.storage_offset() != 0)
        )
        else key
    )
    value_source = (
        value.contiguous()
        if (
            value.device.type == "lpu"
            and value.split_dim() != -1
            and (not value.is_contiguous() or value.storage_offset() != 0)
        )
        else value
    )
    with torch_device_fn.device(key.device):
        _reshape_and_cache_flash_kernel[(num_heads, num_tokens)](
            key_source,
            value_source,
            key_cache,
            value_cache,
            slots,
            key_source.stride(0),
            key_source.stride(1),
            value_source.stride(0),
            value_source.stride(1),
            key_cache.stride(0),
            value_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            key_cache.shape[1],
            head_size,
            HEAD_SIZE_POW2=triton.next_power_of_2(head_size),
            num_warps=1,
            num_stages=1,
        )
