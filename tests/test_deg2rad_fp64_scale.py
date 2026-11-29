import pytest
import torch

import flag_gems


@pytest.mark.deg2rad
@pytest.mark.parametrize("shape", [(), (2, 3)])
@pytest.mark.parametrize("variant", ["functional", "inplace", "out"])
def test_deg2rad_fp64_scale(shape, variant):
    x = torch.empty(shape, dtype=torch.float64).fill_(27.123456789)
    expected = torch.deg2rad(x)
    inp = x.to(flag_gems.device)
    if variant == "inplace":
        actual = flag_gems.deg2rad_(inp)
    elif variant == "out":
        actual = flag_gems.deg2rad_out(inp, torch.empty_like(inp))
    else:
        actual = flag_gems.deg2rad(inp)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=1e-12)
