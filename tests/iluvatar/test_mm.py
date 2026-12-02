import torch
import pytest
from flag_gems.ops.iluvatar import mm

@pytest.mark.parametrize("shape", [
    (128, 256, 512),
    (64, 128, 128),
    (256, 1024, 768),
])
def test_mm(shape):
    M, K, N = shape
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    ref = torch.matmul(a, b)
    out = mm(a, b)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
