import torch
import pytest
from flag_gems.ops.iluvatar import bmm

def test_bmm():
    a = torch.randn(4, 16, 32)
    b = torch.randn(4, 32, 16)
    ref = torch.bmm(a,b)
    res = bmm(a,b)
    assert torch.allclose(res, ref, atol=1e-3)
