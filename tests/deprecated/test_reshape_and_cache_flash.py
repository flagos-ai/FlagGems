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

import random

import pytest
import torch

import flag_gems

from .. import accuracy_utils as utils
from .. import conftest as cfg

device = flag_gems.device

# Try to import vllm reshape_and_cache_flash
try:
    from vllm._custom_ops import reshape_and_cache_flash as vllm_reshape_and_cache_flash

    _HAS_VLLM_RESHAPE_AND_CACHE_FLASH = True
except Exception:
    vllm_reshape_and_cache_flash = None
    _HAS_VLLM_RESHAPE_AND_CACHE_FLASH = False

# Shape configs for QUICK_MODE
if cfg.QUICK_MODE:
    HEAD_SIZE_LIST = [64]
    BLOCK_SIZE_LIST = [8, 32]
    NUM_BLOCKS_LIST = [1024]
    DTYPE_LIST = [torch.float]
else:
    HEAD_SIZE_LIST = [64, 80, 120, 256]
    BLOCK_SIZE_LIST = [8, 16, 32]
    NUM_BLOCKS_LIST = [1024, 10000]
    DTYPE_LIST = [torch.half, torch.bfloat16, torch.float]


def create_kv_caches_with_random_flash(
    num_blocks,
    block_size,
    num_layers,
    num_heads,
    head_size,
    cache_dtype,
    model_dtype,
    seed,
    device,
):
    utils.init_seed(seed)
    torch_dtype = model_dtype
    key_value_cache_shape = (num_blocks, 2, block_size, num_heads, head_size)
    scale = head_size**-0.5

    key_caches: list[torch.Tensor] = []
    value_caches: list[torch.Tensor] = []

    for _ in range(num_layers):
        key_value_cache = torch.empty(
            size=key_value_cache_shape, dtype=torch_dtype, device=device
        )

        if cache_dtype in ["auto", "half", "bfloat16", "float"]:
            key_value_cache.uniform_(-scale, scale)
        else:
            raise ValueError(f"Key cache type {cache_dtype} is not supported")

        key_caches.append(key_value_cache[:, 0])
        value_caches.append(key_value_cache[:, 1])

    return key_caches, value_caches


@pytest.mark.reshape_and_cache_flash
@pytest.mark.parametrize("num_tokens", [42])
@pytest.mark.parametrize("num_heads", [8])
@pytest.mark.parametrize("head_size", HEAD_SIZE_LIST)
@pytest.mark.parametrize("block_size", BLOCK_SIZE_LIST)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS_LIST)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
@pytest.mark.parametrize("kv_cache_dtype", ["auto"])
@pytest.mark.parametrize("seed", [2025])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@torch.inference_mode()
def test_reshape_and_cache_flash(
    num_tokens: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    seed: int,
) -> None:
    utils.init_seed(seed)

    with torch.device(device):
        # Create a random slot mapping.
        num_slots = block_size * num_blocks
        slot_mapping_lst = random.sample(range(num_slots), num_tokens)
        slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device=device)
        qkv = torch.randn(
            num_tokens, 3, num_heads, head_size, dtype=dtype, device=device
        )
        _, key, value = qkv.unbind(dim=1)

        # Create the KV caches.
        key_caches, value_caches = create_kv_caches_with_random_flash(
            num_blocks,
            block_size,
            1,
            num_heads,
            head_size,
            kv_cache_dtype,
            dtype,
            seed=seed,
            device=device,
        )
        key_cache, value_cache = (
            key_caches[0].contiguous(),
            value_caches[0].contiguous(),
        )
        del key_caches
        del value_caches

        k_scale = (key.amax() / 64.0).to(torch.float32)
        v_scale = (value.amax() / 64.0).to(torch.float32)

        # Clone the KV caches.
        cloned_key_cache = key_cache.clone()
        cloned_value_cache = value_cache.clone()

        # Call the reshape_and_cache kernel.
        flag_gems.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        # Run the reference implementation.
        block_indicies = torch.div(slot_mapping, block_size, rounding_mode="floor")
        block_indicies_lst = block_indicies.cpu().tolist()
        block_offsets = slot_mapping % block_size
        block_offsets_lst = block_offsets.cpu().tolist()

        for i in range(num_tokens):
            block_idx = block_indicies_lst[i]
            block_offset = block_offsets_lst[i]
            cloned_key_cache[block_idx, block_offset, :, :] = key[i]
            cloned_value_cache[block_idx, block_offset, :, :] = value[i]

        torch.testing.assert_close(key_cache.cpu(), cloned_key_cache.cpu())
        torch.testing.assert_close(value_cache.cpu(), cloned_value_cache.cpu())


@pytest.mark.reshape_and_cache_flash
@pytest.mark.skipif(
    not _HAS_VLLM_RESHAPE_AND_CACHE_FLASH or flag_gems.vendor_name == "enflame",
    reason="requires cuda and vllm _custom_ops.reshape_and_cache_flash",
)
@pytest.mark.parametrize("num_tokens", [42])
@pytest.mark.parametrize("num_heads", [8])
@pytest.mark.parametrize("head_size", HEAD_SIZE_LIST)
@pytest.mark.parametrize("block_size", BLOCK_SIZE_LIST)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS_LIST)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
@pytest.mark.parametrize("kv_cache_dtype", ["auto"])
@pytest.mark.parametrize("seed", [2025])
def test_reshape_and_cache_flash_vllm_accuracy(
    num_tokens: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    seed: int,
) -> None:
    """Test FlagGems reshape_and_cache_flash accuracy against vllm baseline."""
    utils.init_seed(seed)

    with torch.device(device):
        # Create a random slot mapping.
        num_slots = block_size * num_blocks
        slot_mapping_lst = random.sample(range(num_slots), num_tokens)
        slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device=device)
        qkv = torch.randn(
            num_tokens, 3, num_heads, head_size, dtype=dtype, device=device
        )
        _, key, value = qkv.unbind(dim=1)

        # Create the KV caches for FlagGems.
        key_caches_gems, value_caches_gems = create_kv_caches_with_random_flash(
            num_blocks,
            block_size,
            1,
            num_heads,
            head_size,
            kv_cache_dtype,
            dtype,
            seed=seed,
            device=device,
        )
        key_cache_gems, value_cache_gems = (
            key_caches_gems[0].contiguous(),
            value_caches_gems[0].contiguous(),
        )
        del key_caches_gems
        del value_caches_gems

        # Create the KV caches for vllm (clone from gems caches for fair comparison).
        key_cache_vllm = key_cache_gems.clone()
        value_cache_vllm = value_cache_gems.clone()

        k_scale = (key.amax() / 64.0).to(torch.float32)
        v_scale = (value.amax() / 64.0).to(torch.float32)

        # Call FlagGems reshape_and_cache_flash kernel.
        flag_gems.reshape_and_cache_flash(
            key,
            value,
            key_cache_gems,
            value_cache_gems,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        # Call vllm reshape_and_cache_flash kernel.
        vllm_reshape_and_cache_flash(
            key,
            value,
            key_cache_vllm,
            value_cache_vllm,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        # Compare results.
        torch.testing.assert_close(
            key_cache_gems.cpu(),
            key_cache_vllm.cpu(),
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            value_cache_gems.cpu(),
            value_cache_vllm.cpu(),
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.reshape_and_cache_flash
@torch.inference_mode()
def test_reshape_and_cache_flash_strided_views():
    torch.manual_seed(0)
    num_tokens, num_heads, head_size, num_blocks, block_size = 8, 4, 16, 4, 4
    dtype = torch.float16

    slot_buf = torch.arange(num_tokens * 2, device=device, dtype=torch.int64)
    slot_strided = slot_buf[0::2]
    slot_strided[-1] = -1
    slot_contig = slot_strided.contiguous()

    key_buf = torch.randn(
        num_tokens, num_heads, head_size * 2, device=device, dtype=dtype
    )
    val_buf = torch.randn(
        num_tokens, num_heads, head_size * 2, device=device, dtype=dtype
    )
    key_s, val_s = key_buf[..., ::2], val_buf[..., ::2]

    kc_ref = torch.zeros(
        num_blocks, block_size, num_heads, head_size, device=device, dtype=dtype
    )
    vc_ref = torch.zeros_like(kc_ref)
    for t in range(num_tokens):
        s = slot_contig[t].item()
        if s >= 0:
            kc_ref[s // block_size, s % block_size] = key_s[t]
            vc_ref[s // block_size, s % block_size] = val_s[t]

    # Strided slot_mapping + strided key/value + non-contiguous key_cache/value_cache
    # with distinct strides and sentinel guard lanes outside the active view.
    kc_big = torch.full(
        (num_blocks, block_size, num_heads, head_size * 2),
        7.0,
        device=device,
        dtype=dtype,
    )
    vc_big = torch.full(
        (num_blocks, block_size, num_heads * 2, head_size),
        9.0,
        device=device,
        dtype=dtype,
    )
    kc_view = kc_big[..., ::2]
    vc_view = vc_big[:, :, ::2, :]
    kc_view.zero_()
    vc_view.zero_()

    flag_gems.reshape_and_cache_flash(
        key_s, val_s, kc_view, vc_view, slot_strided, "auto", 1.0, 1.0
    )

    torch.testing.assert_close(kc_view, kc_ref, rtol=0, atol=0)
    torch.testing.assert_close(vc_view, vc_ref, rtol=0, atol=0)
    assert torch.equal(kc_big[..., 1::2], torch.full_like(kc_big[..., 1::2], 7.0))
    assert torch.equal(
        vc_big[:, :, 1::2, :], torch.full_like(vc_big[:, :, 1::2, :], 9.0)
    )
