import torch
import pytest
from flag_gems.ops.iluvatar import flash_attn_varlen_fun

@pytest.mark.parametrize("causal", [True, False])
def test_flash_attn_varlen(causal):
    H, D = 4, 32
    q = torch.randn(128, H, D, dtype=torch.float32)
    k = torch.randn(128, H, D, dtype=torch.float32)
    v = torch.randn(128, H, D, dtype=torch.float32)
    cu_seqlens_q = torch.tensor([0, 64, 128], dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 64, 128], dtype=torch.int32)
    max_seqlen_q = 64
    max_seqlen_k = 64
    softmax_scale = 1.0 / (D ** 0.5)
    res = flash_attn_varlen_fun(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.reshape(2, 64, H, D).transpose(1,2),
        k.reshape(2, 64, H, D).transpose(1,2),
        v.reshape(2, 64, H, D).transpose(1,2),
        is_causal=causal,
        scale=softmax_scale
    ).transpose(1,2).reshape(128, H, D)
    assert torch.allclose(res, ref, atol=1e-3)
