import itertools

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.native_batch_norm_backward
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("output_mask", itertools.product((False, True), repeat=3))
def test_batch_norm_backward_stats_and_output_mask(train, output_mask):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn((46, 128, 6), generator=rng)
    dy = torch.randn(x.shape, generator=rng)
    weight = torch.randn(128, generator=rng)
    running_mean = torch.randn(128, generator=rng)
    running_var = torch.rand(128, generator=rng) + 0.25
    eps = 1e-5
    if train:
        save_mean = x.mean(dim=(0, 2))
        save_invstd = (x.var(dim=(0, 2), correction=0) + eps).rsqrt()
    else:
        save_mean = torch.empty(0)
        save_invstd = torch.empty(0)
    inputs = (dy, x, weight, running_mean, running_var, save_mean, save_invstd)
    expected = torch.ops.aten.native_batch_norm_backward.default(
        *inputs, train, eps, output_mask
    )
    actual = flag_gems.batch_norm_backward(
        *(t.to(flag_gems.device) for t in inputs), train, eps, output_mask
    )
    for want, got, ref in zip(output_mask, actual, expected):
        if want:
            utils.gems_assert_close(got, ref, ref.dtype, atol=1e-5)
        else:
            assert got is None and ref is None
