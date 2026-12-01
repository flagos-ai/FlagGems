import torch
import pytest
from flag_gems.ops.iluvatar import mm_glu

@pytest.mark.iluvatar
def test_mm_glu():
    torch.manual_seed(0)
    x = torch.randn(128, 256, device="iluvatar", dtype=torch.float16)
    w = torch.randn(256, 128*2, device="iluvatar", dtype=torch.float16)
    bias = torch.randn(128*2, device="iluvatar", dtype=torch.float16)
    out = mm_glu(x, w, bias)
    raw = x @ w + bias
    gate, val = raw.chunk(2, dim=-1)
    ref = val * torch.nn.functional.silu(gate)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
