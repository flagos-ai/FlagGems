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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# enum Fp8KVCacheDataType
FP8_KV_CACHE_DATA_TYPE_AUTO = tl.constexpr(0)
FP8_KV_CACHE_DATA_TYPE_FP8E4M3 = tl.constexpr(1)
FP8_KV_CACHE_DATA_TYPE_FP8E5M2 = tl.constexpr(2)


@libentry()
@triton.jit
def concat_and_cache_mla_kernel(
    # pointers
    kv_c_ptr,  # in,  [num_tokens, kv_lora_rank]
    k_pe_ptr,  # in,  [num_tokens, pe_dim]
    kv_cache_ptr,  # out, [num_blocks, block_size, kv_lora_rank + pe_dim]
    slot_mapping_ptr,  # in,  [num_tokens]
    # strides
    block_stride,
    entry_stride,
    kv_c_stride,
    k_pe_stride,
    # dims
    kv_lora_rank,
    pe_dim,
    block_size,  # kv cache block size
    scale_ptr,
    # data type
    kv_dtype: tl.constexpr,  # one of Fp8KVCacheDataType
    BLOCK_SIZE: tl.constexpr,
    PACKED: tl.constexpr,  # kv_lora_rank + pe_dim fits in one BLOCK_SIZE vector
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping_ptr + token_idx)

    # Skip padded tokens
    if slot_idx < 0:
        return

    # Calculate cache position
    block_id = slot_idx // block_size
    block_offset = slot_idx % block_size
    cache_base = block_id * block_stride + block_offset * entry_stride

    # Preload scale if needed
    if kv_dtype != FP8_KV_CACHE_DATA_TYPE_AUTO:
        scale_val = tl.load(scale_ptr)

    if kv_dtype == FP8_KV_CACHE_DATA_TYPE_AUTO and PACKED:
        # The auto path packs kv_c and k_pe into one entry vector: select after two loads,
        # write back with a single store, avoiding two separate loops and two write-backs.
        # Only valid when kv_lora_rank + pe_dim <= BLOCK_SIZE; larger entries fall
        # through to the two-pass loop below so no element is left unwritten.
        idx = tl.arange(0, BLOCK_SIZE)
        kv_mask = idx < kv_lora_rank
        pe_offset = idx - kv_lora_rank
        pe_mask = (idx >= kv_lora_rank) & (idx < kv_lora_rank + pe_dim)
        kv_val = tl.load(
            kv_c_ptr + token_idx * kv_c_stride + idx, mask=kv_mask, other=0
        )
        pe_val = tl.load(
            k_pe_ptr + token_idx * k_pe_stride + pe_offset, mask=pe_mask, other=0
        )
        entry_val = tl.where(kv_mask, kv_val, pe_val)
        tl.store(kv_cache_ptr + cache_base + idx, entry_val, mask=kv_mask | pe_mask)
    else:
        # Fallback two-pass loop: FP8 paths need per-segment conversion, and
        # auto entries larger than BLOCK_SIZE cannot be packed into one vector.
        # Process kv_c section
        for i in range(0, kv_lora_rank, BLOCK_SIZE):
            idx = i + tl.arange(0, BLOCK_SIZE)
            mask = idx < kv_lora_rank

            src_ptr = kv_c_ptr + token_idx * kv_c_stride + idx
            dst_ptr = kv_cache_ptr + cache_base + idx

            val = tl.load(src_ptr, mask=mask, other=0)

            if kv_dtype != FP8_KV_CACHE_DATA_TYPE_AUTO:
                if kv_dtype == FP8_KV_CACHE_DATA_TYPE_FP8E4M3:
                    val = (val / scale_val).to(tl.float8e4nv)
                elif kv_dtype == FP8_KV_CACHE_DATA_TYPE_FP8E5M2:
                    val = (val / scale_val).to(tl.float8e5)
                val = val.to(tl.uint8, bitcast=True)
            tl.store(dst_ptr, val, mask=mask)

        # Process k_pe section
        for j in range(0, pe_dim, BLOCK_SIZE):
            idx = j + tl.arange(0, BLOCK_SIZE)
            mask = idx < pe_dim

            src_ptr = k_pe_ptr + token_idx * k_pe_stride + idx
            dst_ptr = kv_cache_ptr + cache_base + kv_lora_rank + idx

            val = tl.load(src_ptr, mask=mask, other=0)

            if kv_dtype != FP8_KV_CACHE_DATA_TYPE_AUTO:
                if kv_dtype == FP8_KV_CACHE_DATA_TYPE_FP8E4M3:
                    val = (val / scale_val).to(tl.float8e4nv)
                elif kv_dtype == FP8_KV_CACHE_DATA_TYPE_FP8E5M2:
                    val = (val / scale_val).to(tl.float8e5)
                val = val.to(tl.uint8, bitcast=True)
            tl.store(dst_ptr, val, mask=mask)


class ConcatAndCacheMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        scale: torch.Tensor,
    ):
        if kv_cache_dtype != "auto" and kv_cache.dtype != torch.uint8:
            raise ValueError("For FP8 kv_cache must be uint8 dtype")
        if kv_cache_dtype == "auto" and kv_cache.dtype != kv_c.dtype:
            raise ValueError("For auto mode kv_cache must match input dtype")

        # Map string dtype to internal constants
        kv_dtype_map = {
            "auto": FP8_KV_CACHE_DATA_TYPE_AUTO,
            "fp8": FP8_KV_CACHE_DATA_TYPE_FP8E4M3,
            "fp8e4m3": FP8_KV_CACHE_DATA_TYPE_FP8E4M3,
            "fp8e5m2": FP8_KV_CACHE_DATA_TYPE_FP8E5M2,
        }
        kv_dtype = kv_dtype_map.get(kv_cache_dtype)
        if kv_dtype is None:
            raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
        kv_dtype = int(kv_dtype)  # tl.constexpr->int

        kv_lora_rank = kv_c.size(1)
        pe_dim = k_pe.size(1)
        num_tokens = slot_mapping.size(0)

        # make sure `scale` is a scalar tensor
        if scale.numel() != 1:
            scale = scale.view(1)

        # The common path already has every tensor on one device; avoid four
        # unconditional .to(device) calls (each a Python-level round trip).
        device = kv_c.device
        if k_pe.device != device:
            k_pe = k_pe.to(device)
        if kv_cache.device != device:
            kv_cache = kv_cache.to(device)
        if slot_mapping.device != device:
            slot_mapping = slot_mapping.to(device)
        if scale.device != device:
            scale = scale.to(device)

        # gcu400 cannot run a 64-bit slot_mapping through the kernel's load /
        # address path (it triggers a SIP error).  Converting the whole tensor
        # on the host is required; casting the loaded scalar inside the kernel
        # was tried and still crashed.
        if slot_mapping.dtype == torch.int64:
            slot_mapping = slot_mapping.to(torch.int32)

        # configure kernel launch
        grid = (num_tokens,)
        BLOCK_SIZE = min(triton.next_power_of_2(kv_lora_rank + pe_dim), 2048)
        # The single-vector auto path only works when the whole entry fits in
        # one BLOCK_SIZE tile. When the 2048 cap makes it too small, fall back
        # to the two-pass loop so no kv_c/k_pe tail is left unwritten.
        PACKED = kv_lora_rank + pe_dim <= BLOCK_SIZE

        assert kv_cache.dim() == 3, "kv_cache must be a 3D tensor"
        assert (
            kv_cache.size(2) == kv_lora_rank + pe_dim
        ), "kv_cache's last dimension must match kv_lora_rank + pe_dim"
        with torch_device_fn.device(device):
            concat_and_cache_mla_kernel[grid](
                kv_c,
                k_pe,
                kv_cache,
                slot_mapping,
                kv_cache.stride(0),  # block_stride
                kv_cache.stride(1),  # entry_stride
                kv_c.stride(0),  # kv_c_stride
                k_pe.stride(0),  # k_pe_stride
                kv_lora_rank,
                pe_dim,
                kv_cache.size(1),  # kv cache block_size
                scale,
                kv_dtype=kv_dtype,
                BLOCK_SIZE=BLOCK_SIZE,
                PACKED=PACKED,
            )
        return None


def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
) -> None:
    logger.debug("GEMS_ENFLAME_GCU400 CONCAT_AND_CACHE_MLA")
    # The op writes kv_cache in place and defines no backward, so going through
    # autograd.Function.apply only builds a graph node that is never used.
    # Calling forward directly saves 1.7-5.7us of fixed host cost on gcu400.
    return ConcatAndCacheMla.forward(
        None, kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale
    )
