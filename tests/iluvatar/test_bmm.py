import torch
import pytest
from flag_gems.ops.iluvatar import bmm

@pytest.mark.parametrize("shape", [
    (16, 128, 256, 128),
    (8, 64, 64, 64),
])
def test_bmm(shape):
    B, M, K, N = shape
    a = torch.randn(B, M, K, dtype=torch.float32)
    b = torch.randn(B, K, N, dtype=torch.float32)
    ref = torch.bmm(a, b)
    out = bmm(a, b)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
