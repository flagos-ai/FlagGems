import pytest
import torch

import flag_gems


@pytest.mark.argmax
@pytest.mark.parametrize(
    "shape, dim", [((32, 5, 3), 1), ((4, 3, 8), -2), ((8, 127, 4), 1)]
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_non_inner_padding(shape, dim, keepdim):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(23))
    expected = torch.argmax(x, dim=dim, keepdim=keepdim)
    actual = flag_gems.argmax(x.to(flag_gems.device), dim=dim, keepdim=keepdim)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
