import torch
import pytest
from flag_gems.ops.iluvatar import mm_glu

@pytest.mark.parametrize("shape", [
    (128, 256, 1024),
    (64, 128, 512),
])
def test_mm_glu(shape):
    M, K, N = shape
    x = torch.randn(M, K, dtype=torch.float32)
    w = torch.randn(K, N*2, dtype=torch.float32)
    y = torch.matmul(x, w)
    gate, val = y.chunk(2, dim=-1)
    ref = val * torch.nn.functional.silu(gate)
    out = mm_glu(x, w)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
