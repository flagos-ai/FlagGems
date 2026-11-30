import pytest
import torch

import flag_gems
from flag_gems.fused.gather_scatter import gather_scatter


@pytest.mark.parametrize("length", [0, 3, 257])
def test_gather_scatter(length):
    source = torch.arange(48, dtype=torch.int32, device=flag_gems.device).view(16, 3)
    rows = torch.arange(length, device=source.device) % source.shape[0]
    destinations = torch.arange(length - 1, -1, -1, device=source.device)
    output = source.new_full((length + 2,), -1)
    expected = output.clone()
    expected.scatter_(0, destinations, source[rows, 0])

    gather_scatter(source, rows, destinations, output)

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
