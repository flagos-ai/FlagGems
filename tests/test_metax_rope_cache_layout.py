import importlib.util
from pathlib import Path

import pytest
import torch

import flag_gems


@pytest.mark.rotary_embedding
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("num_tokens", [3, 65])
def test_fused_rope_preserves_packed_kv_heads(packed, num_tokens):
    source = (
        Path(flag_gems.__file__).parent
        / "runtime/backend/_metax/deprecated/qk_rope_cache_kv.py"
    )
    spec = importlib.util.spec_from_file_location("metax_rope_layout_kernel", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    num_heads, num_kv_heads, head_size, block_size = 4, 2, 64, 16
    num_blocks = (num_tokens + block_size - 1) // block_size
    query_cpu = torch.randn(num_tokens, num_heads, head_size)
    key_cpu = torch.randn(num_tokens, num_kv_heads, head_size)
    value_cpu = torch.randn_like(key_cpu)
    angles = torch.randn(num_tokens, head_size // 2)
    cos_sin_cpu = torch.cat((angles.cos(), angles.sin()), dim=-1)
    query = query_cpu.to(flag_gems.device)
    key = key_cpu.to(flag_gems.device)
    value = value_cpu.to(flag_gems.device)
    if packed:
        cache = torch.full(
            (num_blocks, block_size, num_kv_heads, 2 * head_size),
            -123.0,
            device=flag_gems.device,
        )
        key_cache, value_cache = cache.split(head_size, dim=-1)
    else:
        key_cache = torch.full(
            (num_blocks, block_size, num_kv_heads, head_size),
            -123.0,
            device=flag_gems.device,
        )
        value_cache = torch.full_like(key_cache, -123.0)
    positions = torch.arange(num_tokens, device=flag_gems.device)
    output = module.fused_qk_rope_and_cache_kv(
        query,
        key,
        value,
        positions,
        cos_sin_cpu.to(flag_gems.device),
        positions,
        key_cache,
        value_cache,
        q_out=torch.empty_like(query),
    )
    cosine = angles.cos()[:, None, :]
    sine = angles.sin()[:, None, :]

    def rotate(tensor):
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat(
            (first * cosine - second * sine, second * cosine + first * sine), dim=-1
        )

    torch.testing.assert_close(output.cpu(), rotate(query_cpu), atol=1e-5, rtol=1e-5)
    actual_key = key_cache.cpu().reshape(-1, num_kv_heads, head_size)
    actual_value = value_cache.cpu().reshape(-1, num_kv_heads, head_size)
    torch.testing.assert_close(
        actual_key[:num_tokens], rotate(key_cpu), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(actual_value[:num_tokens], value_cpu)
    assert torch.all(actual_key[num_tokens:] == -123.0)
    assert torch.all(actual_value[num_tokens:] == -123.0)
