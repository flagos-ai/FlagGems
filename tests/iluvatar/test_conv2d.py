import torch
import pytest
from flag_gems.ops.iluvatar import conv2d

@pytest.mark.iluvatar
def test_conv2d():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 32, 32, device="iluvatar", dtype=torch.float16)
    w = torch.randn(32, 16, 3, 3, device="iluvatar", dtype=torch.float16)
    bias = torch.randn(32, device="iluvatar", dtype=torch.float16)
    ref = torch.nn.functional.conv2d(x, w, bias, stride=[1,1], padding=[1,1], dilation=[1,1], groups=1)
    res = conv2d(x, w, bias, stride=[1,1], padding=[1,1], dilation=[1,1], groups=1)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)
