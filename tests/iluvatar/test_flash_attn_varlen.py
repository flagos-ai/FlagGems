import torch
import pytest
from flag_gems.ops.iluvatar import flash_attn_varlen

def test_flash_attn_varlen():
    q = torch.randn(128, 4, 64, dtype=torch.float32)
    k = torch.randn(128, 4, 64, dtype=torch.float32)
    v = torch.randn(128, 4, 64, dtype=torch.float32)
    cu_seqlens_q = torch.tensor([0, 64, 128], dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 64, 128], dtype=torch.int32)
    max_seqlen_q = 64
    max_seqlen_k = 64
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    out = flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
