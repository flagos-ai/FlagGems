# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flag_gems


@pytest.mark.ones
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon complex fill")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("size", [(), (0,), (2, 513)])
def test_hygon_complex_ones(size, dtype):
    expected = torch.ones(size, device=flag_gems.device, dtype=dtype)
    actual = flag_gems.ones(size, device=flag_gems.device, dtype=dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
