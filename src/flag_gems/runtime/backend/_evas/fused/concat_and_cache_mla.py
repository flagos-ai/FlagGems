# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS MLA cache insertion, adapted from flag_gems/fused/concat_and_cache_mla.py.

The ordinary EVAS launch retains runtime-managed placement. Slot metadata is
validated using both int64 words before lossless int32 conversion; all negative
slots become padding. Cache contents and the caller-provided scale are retained.
FP8 casts use integer nearest-even encoders rather than the SDK ties-away cast.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.fp8 import float32_to_fp8e4m3_rne
from ..utils.int64 import compare_words

__all__ = ["concat_and_cache_mla"]


@libentry()
@triton.jit(do_not_specialize=["size", "capacity"])
def _normalize_cache_slots(
    source,
    result,
    flags,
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
        high = tl.where(low < 0, -1, 0)
    negative = high < 0
    # Ordered SDK comparisons can treat uint32 as signed or round through fp32.
    # Compare 16-bit limbs so every int64 boundary remains exact.
    zero = tl.full((BLOCK,), 0, tl.uint32)
    bound = tl.full((BLOCK,), capacity, tl.uint32)
    invalid = (~negative) & compare_words(low, high, bound, zero, "ge")
    tl.store(result + offsets, tl.where(negative, -1, low), valid)
    tl.store(flags + tl.program_id(0), tl.sum((invalid & valid).to(tl.int32), 0))


def _checked_cache_slots(slots, capacity):
    if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("concat_and_cache_mla requires int32 or int64 slot vectors")
    if not 0 <= capacity <= 2**31:
        raise NotImplementedError(
            "EVAS cache slot addressing supports up to 2**31 slots"
        )
    slots = slots.contiguous()
    result = torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
    if not slots.numel():
        return result
    wide = slots.dtype == torch.int64
    pointer = slots
    if wide:
        pointer = StridedBuffer(
            slots, shape=(2 * slots.numel(),), strides=(1,), dtype=torch.int32
        )
    blocks = triton.cdiv(slots.numel(), 1024)
    flags = torch.empty((blocks,), dtype=torch.int32, device=slots.device)
    _normalize_cache_slots[(blocks,)](
        pointer,
        result,
        flags,
        slots.numel(),
        capacity,
        WIDE=wide,
        BLOCK=1024,
        num_warps=1,
        num_stages=1,
    )
    # This small metadata reduction is needed to raise before any cache write.
    if flags.cpu().any().item():
        raise RuntimeError("concat_and_cache_mla: slot index out of cache bounds")
    return result


@triton.jit
def _float32_to_e5m2_bits(value):
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23) & 0xFF
    normal = ((magnitude + 0xFFFFF + ((magnitude >> 21) & 1)) >> 21).to(tl.int32) - 448
    shift = tl.minimum(tl.maximum(134 - exponent.to(tl.int32), 22), 24)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    subnormal = (
        significand + ((1 << (shift - 1)) - 1) + ((significand >> shift) & 1)
    ) >> shift
    subnormal = tl.where(exponent >= 110, subnormal, 0)
    encoded = tl.where(exponent >= 113, tl.minimum(normal, 0x7C), subnormal)
    is_nan = (exponent == 255) & ((magnitude & 0x7FFFFF) != 0)
    encoded = tl.where(is_nan, 0x7F, encoded)
    return (sign | encoded.to(tl.uint32)).to(tl.uint8)


@triton.jit
def _convert_cache_value(value, scale, MODE: tl.constexpr):
    normalized = tl.div_rn(value.to(tl.float32), scale.to(tl.float32))
    if MODE == 1:
        return float32_to_fp8e4m3_rne(normalized).to(tl.uint8, bitcast=True)
    else:
        return _float32_to_e5m2_bits(normalized)


@libentry()
@triton.jit
def _insert_mla(
    kv_c,
    k_pe,
    cache,
    slots,
    scale,
    cache_block_stride,
    cache_entry_stride,
    kv_c_stride,
    k_pe_stride,
    block_size,
    RANK: tl.constexpr,
    PE: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    if slot < 0:
        return
    block = slot // block_size
    position = slot % block_size
    cache_offset = (
        block.to(tl.int64) * cache_block_stride
        + position.to(tl.int64) * cache_entry_stride
    )
    if MODE != 0:
        scale_value = tl.load(scale)
    for start in tl.static_range(0, RANK, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        mask = columns < RANK
        values = tl.load(
            kv_c + token.to(tl.int64) * kv_c_stride + columns, mask, other=0
        )
        if MODE != 0:
            values = _convert_cache_value(values, scale_value, MODE)
        tl.store(cache + cache_offset + columns, values, mask)
    for start in tl.static_range(0, PE, BLOCK):
        columns = start + tl.arange(0, BLOCK)
        mask = columns < PE
        values = tl.load(
            k_pe + token.to(tl.int64) * k_pe_stride + columns, mask, other=0
        )
        if MODE != 0:
            values = _convert_cache_value(values, scale_value, MODE)
        tl.store(cache + cache_offset + RANK + columns, values, mask)


def concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale):
    if kv_cache_dtype != "auto" and kv_cache.dtype != torch.uint8:
        raise ValueError("For FP8 kv_cache must be uint8 dtype")
    if kv_cache_dtype == "auto" and kv_cache.dtype != kv_c.dtype:
        raise ValueError("For auto mode kv_cache must match input dtype")
    modes = {"auto": 0, "fp8": 1, "fp8e4m3": 1, "fp8e5m2": 2}
    if kv_cache_dtype not in modes:
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
    assert kv_cache.ndim == 3, "kv_cache must be a 3D tensor"
    assert kv_cache.shape[2] == kv_c.shape[1] + k_pe.shape[1]
    device = kv_c.device
    k_pe = k_pe.to(device)
    kv_cache = kv_cache.to(device)
    scale = scale.to(device).reshape(1)
    slots = _checked_cache_slots(
        slot_mapping.to(device), kv_cache.shape[0] * kv_cache.shape[1]
    )
    if not slots.numel():
        return None
    block = min(triton.next_power_of_2(max(kv_c.shape[1], k_pe.shape[1], 1)), 512)
    with torch_device_fn.device(device):
        _insert_mla[(slots.numel(),)](
            kv_c,
            k_pe,
            kv_cache,
            slots,
            scale,
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_c.stride(0),
            k_pe.stride(0),
            kv_cache.shape[1],
            RANK=kv_c.shape[1],
            PE=k_pe.shape[1],
            MODE=modes[kv_cache_dtype],
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    return None
