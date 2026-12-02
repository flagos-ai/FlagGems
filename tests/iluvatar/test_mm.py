import torch
import pytest
from flag_gems.ops.iluvatar import mm

@pytest.mark.parametrize("M,N,K", [(128,128,128), (512,256,1024)])
def test_mm(M,N,K):
    a = torch.randn(M, K, device="cpu", dtype=torch.float32)
    b = torch.randn(K, N, device="cpu", dtype=torch.float32)
    out_ref = torch.matmul(a,b)
    out = mm(a,b)
    torch.allclose(out, out_ref, atol=1e-3)
