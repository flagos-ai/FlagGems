import torch
import pytest
from flag_gems.ops.iluvatar import addmm

@pytest.mark.parametrize("shape", [
    (128, 256, 512),
    (64, 128, 128),
])
@pytest.mark.parametrize("alpha,beta", [(1.0,1.0), (0.5,2.0)])
def test_addmm(shape, alpha, beta):
    M, K, N = shape
    bias = torch.randn(M, N, dtype=torch.float32)
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    ref = torch.addmm(bias, a, b, alpha=alpha, beta=beta)
    out = addmm(bias, a, b, alpha=alpha, beta=beta)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
