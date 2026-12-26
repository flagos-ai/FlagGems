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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.config import use_c_extension
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

vendor_name = device.vendor_name


@libentry()
@triton.jit
def reshape_and_cache_flash_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    slot_stride,
    key_stride_t,
    key_stride_h,
    key_stride_d,
    value_stride_t,
    value_stride_h,
    value_stride_d,
    kc_stride_b,
    kc_stride_s,
    kc_stride_h,
    kc_stride_d,
    vc_stride_b,
    vc_stride_s,
    vc_stride_h,
    vc_stride_d,
    num_heads,
    head_size,
    block_size,
    k_scale,
    v_scale,
    n: tl.constexpr,
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping + token_idx * slot_stride)
    if slot_idx < 0:
        return

    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
    i = tl.arange(0, triton.next_power_of_2(n))
    mask = i < n

    head_idx = i // head_size
    head_offset = i % head_size
    src_key_idx = (
        token_idx * key_stride_t + head_idx * key_stride_h + head_offset * key_stride_d
    )
    src_value_idx = (
        token_idx * value_stride_t
        + head_idx * value_stride_h
        + head_offset * value_stride_d
    )
    tgt_key_idx = (
        block_idx * kc_stride_b
        + block_offset * kc_stride_s
        + head_idx * kc_stride_h
        + head_offset * kc_stride_d
    )
    tgt_value_idx = (
        block_idx * vc_stride_b
        + block_offset * vc_stride_s
        + head_idx * vc_stride_h
        + head_offset * vc_stride_d
    )

    tgt_key = tl.load(key + src_key_idx, mask=mask)
    tgt_value = tl.load(value + src_value_idx, mask=mask)

    # TODO: support fp8 dtype
    tl.store(key_cache + tgt_key_idx, tgt_key, mask=mask)
    tl.store(value_cache + tgt_value_idx, tgt_value, mask=mask)


def reshape_and_cache_flash(
    key,  # [num_tokens, num_heads, head_size]
    value,  # [num_tokens, num_heads, head_size]
    key_cache,  # [num_blocks, block_size, num_heads, head_size]
    value_cache,  # [num_blocks, block_size, num_heads, head_size]
    slot_mapping,  # [num_tokens]
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    if use_c_extension:
        logger.debug("GEMS RESHAPE_AND_CACHE_FLASH(C EXTENSION)")
        torch.ops.flag_gems.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
    else:
        logger.debug("GEMS RESHAPE_AND_CACHE_FLASH")
        # GCU300 rejects 64-bit IR; slot_mapping arrives as int64 and its
        # index arithmetic would emit 64-bit ops. Downcast to int32 on enflame
        # (mirrors the enflame concat_and_cache_mla override). Vendor+dtype
        # guarded so no other backend is affected.
        if vendor_name == "enflame" and slot_mapping.dtype == torch.int64:
            slot_mapping = slot_mapping.to(torch.int32)
        num_tokens = slot_mapping.size(0)
        num_heads = key.size(1)
        head_size = key.size(2)
        block_size = key_cache.size(1)
        if num_tokens == 0 or num_heads == 0 or head_size == 0:
            return

        slot_stride = slot_mapping.stride(0)
        key_stride_t, key_stride_h, key_stride_d = key.stride()
        value_stride_t, value_stride_h, value_stride_d = value.stride()
        kc_stride_b, kc_stride_s, kc_stride_h, kc_stride_d = key_cache.stride()
        vc_stride_b, vc_stride_s, vc_stride_h, vc_stride_d = value_cache.stride()

        grid = (num_tokens,)
        with torch_device_fn.device(key.device):
            reshape_and_cache_flash_kernel[grid](
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                slot_stride,
                key_stride_t,
                key_stride_h,
                key_stride_d,
                value_stride_t,
                value_stride_h,
                value_stride_d,
                kc_stride_b,
                kc_stride_s,
                kc_stride_h,
                kc_stride_d,
                vc_stride_b,
                vc_stride_s,
                vc_stride_h,
                vc_stride_d,
                num_heads,
                head_size,
                block_size,
                k_scale,
                v_scale,
                num_heads * head_size,
            )
