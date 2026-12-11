import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.remainder
@pytest.mark.parametrize("scenario", ["infinite", "large_finite"])
def test_hygon_remainder_signed_divisors(scenario):
    if flag_gems.vendor_name != "hygon":
        pytest.skip("Hygon remainder lowering regression")
    rng = torch.Generator().manual_seed(0)
    x = torch.randn((128, 128), generator=rng)
    y = torch.rand((128, 128), generator=rng) + 0.25
    if scenario == "infinite":
        x.view(-1)[::16] = float("inf")
        x.view(-1)[4::16] = -float("inf")
        y.view(-1)[1::8] = float("inf")
        y.view(-1)[2::8] = -float("inf")
    else:
        x.view(-1)[::32] = 1e6
        x.view(-1)[16::32] = -1e6
        y.view(-1)[1::2].neg_()
    expected = torch.remainder(x, y)
    actual = flag_gems.remainder(x.to(flag_gems.device), y.to(flag_gems.device)).cpu()
    utils.gems_assert_equal(torch.isnan(actual), torch.isnan(expected))
    finite = expected.isfinite()
    utils.gems_assert_equal(actual[~finite], expected[~finite], equal_nan=True)
    delta = (actual[finite] - expected[finite]).cpu()
    utils.gems_assert_close(delta, torch.zeros_like(delta), delta.dtype, atol=0)
