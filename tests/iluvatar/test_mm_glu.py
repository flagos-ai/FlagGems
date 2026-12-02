import torch
import pytest
from flag_gems.ops.iluvatar import mm_glu

def test_mm_glu():
    M, K, N = 32, 64, 128
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    out_ref = torch.matmul(a, b)
    g, x = out_ref.chunk(2, -1)
    ref = x * torch.sigmoid(g)
    res = mm_glu(a, b)
    assert torch.allclose(res, ref, atol=1e-3)
