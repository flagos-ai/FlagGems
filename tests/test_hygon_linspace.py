# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flag_gems


@pytest.mark.linspace
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon linspace rounding")
@pytest.mark.parametrize(
    "dtype,start,end,steps",
    [
        (torch.float64, 1.000000001, 1.000000007, 7),
        (torch.float64, 1000000000001, 1000000000045, 9),
        (torch.float32, -19, 23, 31),
        (torch.int64, 16777219, 16777345, 7),
        (torch.int32, -1.1, 4.8, 6),
        (torch.float16, -19, 23, 31),
        (torch.bfloat16, -19, 23, 31),
    ],
)
def test_hygon_linspace_rounding(dtype, start, end, steps):
    kwargs = dict(dtype=dtype, device=flag_gems.device)
    expected = torch.linspace(start, end, steps, **kwargs)
    actual = flag_gems.linspace(start, end, steps, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
