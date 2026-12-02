import torch
import pytest
from flag_gems.ops.iluvatar import addmm

def test_addmm():
    inp = torch.randn(16,16)
    m1 = torch.randn(16,32)
    m2 = torch.randn(32,16)
    ref = torch.addmm(inp, m1, m2, beta=0.5, alpha=2.0)
    res = addmm(inp, m1, m2, 0.5, 2.0)
    assert torch.allclose(res, ref, atol=1e-3)
