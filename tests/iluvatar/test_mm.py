import torch
import pytest
from flag_gems.ops.iluvatar import mm

@pytest.mark.iluvatar
def test_mm():
    torch.manual_seed(0)
    a = torch.randn(128, 256, device="iluvatar", dtype=torch.float16)
    b = torch.randn(256, 64, device="iluvatar", dtype=torch.float16)
    ref = torch.matmul(a, b)
    res = mm(a, b)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
