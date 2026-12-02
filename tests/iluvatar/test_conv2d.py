import torch
import pytest
from flag_gems.ops.iluvatar import conv2d

@pytest.mark.parametrize("stride,padding,dilation,groups", [
    ([1,1], [0,0], [1,1], 1),
    ([2,2], [1,1], [1,1], 1),
])
def test_conv2d(stride, padding, dilation, groups):
    N, C, H, W = 2, 4, 16, 16
    OC = 8
    x = torch.randn(N, C, H, W, dtype=torch.float32)
    w = torch.randn(OC, C // groups, 3, 3, dtype=torch.float32)
    bias = torch.randn(OC, dtype=torch.float32)
    out_ref = torch.conv2d(x, w, bias, stride, padding, dilation, groups)
    out = conv2d(x, w, bias, stride, padding, dilation, groups)
    assert torch.allclose(out, out_ref, atol=1e-3)
