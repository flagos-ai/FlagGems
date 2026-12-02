import torch
import pytest
from flag_gems.ops.iluvatar import flash_mla

@pytest.mark.parametrize("causal", [True, False])
def test_flash_mla(causal):
    B, H, S, D = 2, 4, 32, 64
    q = torch.randn(B, H, S, D, dtype=torch.float32)
    k = torch.randn(B, H, S, D, dtype=torch.float32)
    v = torch.randn(B, H, S, D, dtype=torch.float32)
    softmax_scale = 1.0 / (D ** 0.5)
    res = flash_mla(q, k, v, softmax_scale, causal)
    attn = torch.matmul(q, k.transpose(-1, -2)) * softmax_scale
    if causal:
        mask = torch.triu(torch.ones_like(attn), diagonal=1).bool()
        attn.masked_fill_(mask, -1e9)
    attn = torch.softmax(attn, -1)
    ref = torch.matmul(attn, v)
    assert torch.allclose(res, ref, atol=1e-3)
