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

import pytest
import torch

import flag_gems
from flag_gems.modules import GemsDeepseekYarnRoPE, GemsRope
from flag_gems.testing import assert_close

from .module_test_util import has_vllm, init_seed

device = flag_gems.device


# TODO: Can't pass torch.float16 and torch.bfloat16 due to strict default atol/rtol thresholds.
#       Consider relaxing tolerances in transformer-specific fused kernels and modules for low-precision types.
@pytest.mark.parametrize("batch_size", [8, 32])
@pytest.mark.parametrize("q_heads, k_heads", [(8, 1), (8, 8)])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("rotary_interleaved", [True, False])
def test_gems_rope(batch_size, q_heads, k_heads, head_dim, dtype, rotary_interleaved):
    init_seed(42)
    base = 10000
    rotary_dim = head_dim
    max_seq_len = 2048

    seq_len = torch.randint(1, (max_seq_len // 2), (1,), device=device).item()
    query = torch.randn(
        (batch_size, seq_len, q_heads, head_dim), dtype=dtype, device=device
    )
    key = torch.randn(
        (batch_size, seq_len, k_heads, head_dim), dtype=dtype, device=device
    )
    position_ids = torch.randint(0, max_seq_len, (batch_size, seq_len), device=device)

    gems_rope = GemsRope(
        rotary_dim=rotary_dim,
        max_position_embeddings=max_seq_len,
        base=base,
        rotary_interleaved=rotary_interleaved,
        dtype=dtype,
        device=device,
    )

    assert gems_rope.cos_cached.shape == (max_seq_len, rotary_dim // 2)
    assert gems_rope.sin_cached.shape == (max_seq_len, rotary_dim // 2)

    if has_vllm():
        is_neox_style = not rotary_interleaved
        head_size = rotary_dim
        max_position_embeddings = max_seq_len

        from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

        vllm_rotary_emb = RotaryEmbedding(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )

        vllm_cos, vllm_sin = vllm_rotary_emb.cos_sin_cache.to(device).chunk(2, dim=-1)

        assert_close(gems_rope.cos_cached, vllm_cos, dtype)
        assert_close(gems_rope.sin_cached, vllm_sin, dtype)

        query_emb, key_emb = gems_rope(
            query, key, position_ids=position_ids, inplace=False
        )

        vllm_query = query.clone()
        vllm_key = key.clone()
        position_ids = position_ids
        vllm_query, vllm_key = vllm_rotary_emb.forward(
            position_ids, vllm_query, vllm_key
        )

        assert_close(query_emb, vllm_query, dtype)
        assert_close(key_emb, vllm_key, dtype)

    else:
        pytest.skip("Skipping vLLM RotaryEmbedding comparison: vLLM not installed")


# TODO: Can't pass torch.float16 and torch.bfloat16 due to strict default atol/rtol thresholds.
#       Consider relaxing tolerances in transformer-specific fused kernels and modules for low-precision types.
@pytest.mark.parametrize("batch_size", [8, 32])
@pytest.mark.parametrize("q_heads, k_heads", [(8, 1), (8, 8)])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("rotary_interleaved", [True, False])
def test_gems_deepseek_rope(
    batch_size, q_heads, k_heads, head_dim, dtype, rotary_interleaved
):
    init_seed(42)
    base = 10000
    max_seq_len = 2048

    rope_scaling = {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 40,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn",
    }

    scaling_type = rope_scaling["type"]
    scaling_factor = rope_scaling["factor"]
    assert scaling_type == "yarn", "Only 'yarn' scaling type is supported in this test."

    kwargs = {
        k: v
        for k, v in rope_scaling.items()
        if k
        in (
            "original_max_position_embeddings",
            "beta_fast",
            "beta_slow",
            "mscale",
            "mscale_all_dim",
        )
    }

    seq_len = torch.randint(1, (max_seq_len // 2), (1,), device=device).item()
    query = torch.randn(
        (batch_size, seq_len, q_heads, head_dim), dtype=dtype, device=device
    )
    key = torch.randn(
        (batch_size, seq_len, k_heads, head_dim), dtype=dtype, device=device
    )
    position_ids = torch.randint(0, max_seq_len, (batch_size, seq_len), device=device)

    rotary_dim = head_dim
    max_position_embeddings = rope_scaling["original_max_position_embeddings"] // 2

    gems_rope = GemsDeepseekYarnRoPE(
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position_embeddings,
        base=base,
        device=device,
        dtype=dtype,
        rotary_interleaved=rotary_interleaved,
        scaling_factor=scaling_factor,
        **kwargs,
    ).to(dtype=dtype, device=device)

    if has_vllm():
        from vllm.model_executor.layers.rotary_embedding import (
            DeepseekScalingRotaryEmbedding,
        )

        is_neox_style = not rotary_interleaved
        head_size = rotary_dim

        original_max_position = rope_scaling["original_max_position_embeddings"]

        extra_kwargs = {
            k: v
            for k, v in rope_scaling.items()
            if k
            in (
                "extrapolation_factor",
                "attn_factor",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            )
        }

        vllm_rotary_emb = DeepseekScalingRotaryEmbedding(
            head_size,
            rotary_dim,
            original_max_position,
            base,
            is_neox_style,
            scaling_factor,
            dtype,
            **extra_kwargs,
        )

        vllm_query = query.clone()
        vllm_key = key.clone()
        vllm_query, vllm_key = vllm_rotary_emb(position_ids, vllm_query, vllm_key)
        query_emb, key_emb = gems_rope(
            query, key, position_ids=position_ids, inplace=False
        )
        assert_close(query_emb, vllm_query, dtype)
        assert_close(key_emb, vllm_key, dtype)
    else:
        pytest.skip(
            "Skipping vLLM DeepseekScalingRotaryEmbedding comparison: vLLM not installed"
        )


@pytest.mark.parametrize("q_heads, k_heads", [(8, 1), (4, 4)])
@pytest.mark.parametrize("rotary_interleaved", [True, False])
def test_gems_rope_inplace_backward_without_c_ext(
    monkeypatch, q_heads, k_heads, rotary_interleaved
):
    import flag_gems.modules.rotary_embedding as rope_module

    monkeypatch.setattr(rope_module, "use_c_extension", False)
    init_seed(42)

    dtype = torch.float32
    batch_size, seq_len, max_seq_len, head_dim = 2, 8, 32, 64
    gems_rope = GemsRope(
        rotary_dim=head_dim,
        max_position_embeddings=max_seq_len,
        base=10000,
        rotary_interleaved=rotary_interleaved,
        dtype=dtype,
        device=device,
    )
    position_ids = torch.randint(0, max_seq_len, (batch_size, seq_len), device=device)

    q_leaf = torch.randn(
        (batch_size, seq_len, q_heads, head_dim),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    k_leaf = torch.randn(
        (batch_size, seq_len, k_heads, head_dim),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    grad_q = torch.randn_like(q_leaf)
    grad_k = torch.randn_like(k_leaf)

    ref_q = q_leaf.detach().clone().requires_grad_(True)
    ref_k = k_leaf.detach().clone().requires_grad_(True)
    q_ref, k_ref = gems_rope(ref_q, ref_k, position_ids=position_ids, inplace=False)
    torch.autograd.backward((q_ref, k_ref), (grad_q, grad_k))

    q_in = q_leaf.clone()
    k_in = k_leaf.clone()
    q_out, k_out = gems_rope(q_in, k_in, position_ids=position_ids, inplace=True)
    assert q_out is q_in and k_out is k_in
    torch.autograd.backward((q_out, k_out), (grad_q, grad_k))

    assert_close(q_out, q_ref, dtype)
    assert_close(k_out, k_ref, dtype)
    assert_close(q_leaf.grad, ref_q.grad, dtype)
    assert_close(k_leaf.grad, ref_k.grad, dtype)
