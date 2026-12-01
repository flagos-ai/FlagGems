import torch
import pytest
from flag_gems.ops.iluvatar import flash_attn_varlen_fun

@pytest.mark.iluvatar
def test_flash_attn_varlen():
    torch.manual_seed(0)
    q = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    k = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    v = torch.randn(512, 64, device="iluvatar", dtype=torch.float16)
    cu_q = torch.tensor([0,256,512], device="iluvatar", dtype=torch.int32)
    cu_k = torch.tensor([0,256,512], device="iluvatar", dtype=torch.int32)
    max_q = 256
    max_k = 256
    scale = 1.0 / (64 ** 0.5)
    out = flash_attn_varlen_fun(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal=True)
    assert out.shape == q.shape
