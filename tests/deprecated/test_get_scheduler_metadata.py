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

import math

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.device_info import get_device_capability, get_device_info

from .. import accuracy_utils as utils
from .. import conftest as cfg

HAS_VLLM = False
if flag_gems.vendor_name != "ascend":
    try:
        import vllm.vllm_flash_attn.flash_attn_interface  # noqa: F401

        HAS_VLLM = hasattr(torch.ops, "_vllm_fa3_C") and hasattr(
            torch.ops._vllm_fa3_C, "get_scheduler_metadata"
        )
    except ImportError:
        pass

device = flag_gems.device

# Shape configs for QUICK_MODE
if cfg.QUICK_MODE:
    BATCH_SIZE_LIST = [1, 8]
    MAX_SEQLEN_K_LIST = [512]
else:
    BATCH_SIZE_LIST = [1, 8, 256, 512]
    MAX_SEQLEN_K_LIST = [512, 2048]


def _ascend_metadata_ref(seqused_k, max_seqlen_k, headdim, num_heads_k, num_splits):
    """CPU reference for this suite's packed, one-token FP16 decode cases."""
    major, minor = get_device_capability()
    arch = major * 10 + minor
    num_sm = get_device_info().sm_count

    # These dense, non-causal cases have a single Q block per KV head.
    # The scheduler first estimates the split count using split-mode KV tiles.
    block_n = {64: 192, 128: 176} if arch >= 90 else {64: 80, 128: 112}
    max_blocks = math.ceil(max_seqlen_k / block_n[headdim])
    if num_splits == 0:
        num_splits = 1
        if num_heads_k < 0.8 * num_sm and max_blocks > 4:
            # Pick the smallest split count within 85% of peak occupancy.
            efficiency = []
            for splits in range(1, min(128, max_blocks, num_sm) + 1):
                waves = num_heads_k * splits / num_sm
                efficiency.append(waves / math.ceil(waves))
            target = 0.85 * max(efficiency)
            num_splits = next(
                n for n, eff in enumerate(efficiency, start=1) if eff >= target
            )

    limit = min(num_sm, num_splits)
    lengths = seqused_k.cpu()
    if limit == 1:
        splits = torch.ones_like(lengths)
    else:
        blocks = (lengths + block_n[headdim] - 1) // block_n[headdim]
        budget = max(1, math.ceil(blocks.sum().item() * 1.1 * num_heads_k / num_sm))
        splits = ((blocks + budget - 1) // budget).clamp(1, limit)
    if arch >= 90 or limit > 1:
        # The optional first word is the scheduler semaphore.
        splits = torch.cat((splits.new_zeros(1), splits))
    return splits


@pytest.mark.get_scheduler_metadata
@pytest.mark.skipif(
    cfg.TO_CPU and flag_gems.vendor_name != "ascend",
    reason="Skipping correctness test in CPU mode outside Ascend.",
)
@pytest.mark.parametrize("batch_size", BATCH_SIZE_LIST)
@pytest.mark.parametrize("max_seqlen_k", MAX_SEQLEN_K_LIST)
@pytest.mark.parametrize("headdim", [64, 128])
@pytest.mark.parametrize("num_splits_static", [0, 4])
@pytest.mark.parametrize("seed", [42])
def test_scheduler_metadata_correctness(
    batch_size, max_seqlen_k, headdim, num_splits_static, seed
):
    device = torch_device_fn.current_device()
    utils.init_seed(seed)

    seqused_k = torch.randint(
        1, max_seqlen_k, (batch_size,), dtype=torch.int32, device=device
    )
    num_heads, num_heads_k = 32, 8
    headdim_v = headdim
    qkv_dtype = torch.float16

    gems_metadata = flag_gems.get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        num_heads_k=num_heads_k,
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=qkv_dtype,
        seqused_k=seqused_k,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cu_seqlens_k_new=None,
        seqused_q=None,
        leftpad_k=None,
        page_size=None,
        max_seqlen_k_new=0,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        has_softcap=False,
        num_splits=num_splits_static,
        pack_gqa=True,
        sm_margin=0,
    )

    if flag_gems.vendor_name == "ascend":
        ref_metadata = _ascend_metadata_ref(
            seqused_k, max_seqlen_k, headdim, num_heads_k, num_splits_static
        )
        utils.gems_assert_equal(gems_metadata, ref_metadata)
    elif HAS_VLLM:
        ref_metadata = torch.ops._vllm_fa3_C.get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            num_heads=num_heads,
            num_heads_k=num_heads_k,
            headdim=headdim,
            headdim_v=headdim_v,
            qkv_dtype=qkv_dtype,
            seqused_k=seqused_k,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            cu_seqlens_k_new=None,
            seqused_q=None,
            leftpad_k=None,
            page_size=None,
            max_seqlen_k_new=0,
            is_causal=False,
            window_size_left=-1,
            window_size_right=-1,
            has_softcap=False,
            num_splits=num_splits_static,
            pack_gqa=True,
            sm_margin=0,
        )
        utils.gems_assert_close(gems_metadata, ref_metadata, dtype=torch.int32)
    else:
        assert gems_metadata.dtype == torch.int32
        assert gems_metadata.ndim == 1
        assert gems_metadata.numel() in (batch_size, batch_size + 1)
        if gems_metadata.numel() == batch_size + 1:
            assert gems_metadata[0].item() == 0
            splits = gems_metadata[1:]
        else:
            splits = gems_metadata
        assert (splits >= 1).all().item()
        if num_splits_static > 0:
            assert (splits <= num_splits_static).all().item()
