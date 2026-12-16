import torch
import pytest
from flag_gems.ops.iluvatar import conv2d

@pytest.mark.parametrize("N,C,H,W,OC,K", [
    (2, 16, 32, 32, 32, 3),
    (1, 8, 16, 16, 8, 1),
])
@pytest.mark.parametrize("stride,padding,dilation", [
    ((1,1),(0,0),(1,1)),
    ((2,2),(1,1),(1,1)),
])
def test_conv2d(N,C,H,W,OC,K,stride,padding,dilation):
    x = torch.randn(N, C, H, W, dtype=torch.float32)
    w = torch.randn(OC, C, K, K, dtype=torch.float32)
    bias = torch.randn(OC, dtype=torch.float32)
    ref = torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups=1)
    out = conv2d(x, w, bias, stride=stride, padding=padding, dilation=dilation, groups=1)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
