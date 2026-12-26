import torch
import pytest
from flag_gems.ops.iluvatar import flash_mla

@pytest.mark.parametrize("shape", [
    (2, 128, 64, 64),
    (1, 64, 32, 32),
])
def test_flash_mla(shape):
    B, S, H, D = shape
    q = torch.randn(B, S, H, D, dtype=torch.float32)
    k = torch.randn(B, S, H, D, dtype=torch.float32)
    v = torch.randn(B, S, H, D, dtype=torch.float32)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    out = flash_mla(q, k, v)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
