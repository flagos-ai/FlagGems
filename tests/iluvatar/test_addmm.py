import torch
import pytest
from flag_gems.ops.iluvatar import addmm

@pytest.mark.iluvatar
def test_addmm():
    torch.manual_seed(0)
    inp = torch.randn(128,64, device="iluvatar", dtype=torch.float16)
    m1 = torch.randn(128,256, device="iluvatar", dtype=torch.float16)
    m2 = torch.randn(256,64, device="iluvatar", dtype=torch.float16)
    ref = torch.addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    res = addmm(inp, m1, m2, beta=1.0, alpha=1.0)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
