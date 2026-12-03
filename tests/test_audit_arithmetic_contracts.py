# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flag_gems


@pytest.mark.add
@pytest.mark.add_
@pytest.mark.sub
@pytest.mark.parametrize("name", ["add", "sub"])
@pytest.mark.parametrize("alpha", [1.0, 1.5, True, 1 + 0j])
def test_integer_alpha_is_rejected_before_writes(name, alpha):
    a = torch.tensor([16777217, -3], dtype=torch.int64, device=flag_gems.device)
    b = torch.ones_like(a)
    original = a.clone()
    with pytest.raises(RuntimeError):
        getattr(flag_gems, name)(a, b, alpha=alpha)
    with pytest.raises(RuntimeError):
        getattr(flag_gems, name + "_")(a, b, alpha=alpha)
    torch.testing.assert_close(a, original, rtol=0, atol=0)


@pytest.mark.add
@pytest.mark.sub
@pytest.mark.parametrize("name", ["add", "sub"])
def test_alpha_uses_result_dtype_not_first_input(name):
    a = torch.tensor([3, 5], dtype=torch.int64)
    b = torch.tensor([1, 2], dtype=torch.float32)
    actual = getattr(flag_gems, name)(
        a.to(flag_gems.device), b.to(flag_gems.device), alpha=0.5
    )
    expected = getattr(torch, name)(a, b, alpha=0.5)
    torch.testing.assert_close(actual.cpu(), expected)
    with pytest.raises(RuntimeError):
        getattr(flag_gems, name + "_")(a.to(flag_gems.device), b.to(flag_gems.device))


@pytest.mark.sub
def test_bool_subtraction_is_rejected():
    a = torch.tensor([True, False], device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.sub(a, a)


@pytest.mark.add
@pytest.mark.sub
@pytest.mark.parametrize("name", ["add", "sub"])
def test_binary_devices_only_allow_cpu_scalars(name):
    a = torch.ones(2, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        getattr(flag_gems, name)(a, torch.ones(2))
    value = torch.tensor(2.0)
    actual = getattr(flag_gems, name)(value, a)
    torch.testing.assert_close(actual.cpu(), getattr(torch, name)(value, torch.ones(2)))
