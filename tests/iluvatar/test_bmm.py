import torch
import pytest
from flag_gems.ops.iluvatar import bmm

@pytest.mark.iluvatar
def test_bmm():
    torch.manual_seed(0)
    a = torch.randn(16, 128, 32, device="iluvatar", dtype=torch.float16)
    b = torch.randn(16, 32, 64, device="iluvatar", dtype=torch.float16)
    ref = torch.bmm(a, b)
    res = bmm(a, b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
