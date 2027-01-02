# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    ARANGE_ENDS = [100]
    ARANGE_DTYPES = [torch.float32]
else:
    ARANGE_ENDS = [10, 100, 1000, 5.0]
    ARANGE_DTYPES = [torch.float32, torch.float16, torch.int64]


@pytest.mark.arange
@pytest.mark.parametrize("end", ARANGE_ENDS)
@pytest.mark.parametrize("dtype", ARANGE_DTYPES)
def test_arange(end, dtype):
    res_out = flag_gems.arange(end, dtype=dtype, device=flag_gems.device)
    ref_out = torch.arange(end, dtype=dtype, device="cpu")

    utils.gems_assert_equal(res_out.cpu(), ref_out)


@pytest.mark.arange
@pytest.mark.parametrize("args", [(3.0,), (0.0, 1.0, 0.5), (3.0, -1.0, -0.5)])
def test_arange_default_floating_dtype(args):
    expected = torch.arange(*args)
    result = (
        flag_gems.arange(*args, device=flag_gems.device)
        if len(args) == 1
        else flag_gems.arange_start(*args, device=flag_gems.device)
    )
    assert result.dtype == expected.dtype
    utils.gems_assert_equal(result, expected)


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="FP64 launch ABI on upstream NVIDIA Triton",
)
@pytest.mark.parametrize("use_default_dtype", [False, True])
def test_arange_fp64_scalar_bits(use_default_dtype):
    previous_dtype = torch.get_default_dtype()
    try:
        if use_default_dtype:
            torch.set_default_dtype(torch.float64)
        dtype = None if use_default_dtype else torch.float64
        start = 1.0 + 2.0**-40
        step = 2.0**-42
        end = start + 4 * step
        expected = torch.arange(start, end, step, dtype=dtype)
        result = flag_gems.arange_start(
            start, end, step, dtype=dtype, device=flag_gems.device
        )
        assert result.dtype == torch.float64
        utils.gems_assert_equal(result, expected)
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.arange
@pytest.mark.parametrize(
    "start,end,step,dtype",
    [
        (2**53 + 1, 2**53 + 2, 1, torch.float64),
        (2**53 + 1, 2**53 + 3, 1, torch.float64),
        (2**53 + 1, 2**53 + 2, 1, torch.int64),
        (0, 3, 0.5, torch.int32),
        (2**31 - 1, 2**31 + 3, 1, torch.float32),
        (2**31 - 1, 2**31 + 3, 1, torch.bfloat16),
    ],
)
def test_arange_scalar_conversion_and_length(start, end, step, dtype):
    if dtype == torch.float64 and flag_gems.vendor_name != "nvidia":
        pytest.skip("FP64 launch ABI is checked on the NVIDIA reference backend")
    expected = torch.arange(start, end, step, dtype=dtype)
    actual = flag_gems.arange_start(
        start, end, step, dtype=dtype, device=flag_gems.device
    )
    utils.gems_assert_equal(actual, expected)


@pytest.mark.arange
@pytest.mark.parametrize(
    "start,end,step",
    [
        (2147483646, 2147483650, 1),
        (2147483646, 2147483654, 2),
        (-2147483647, -2147483651, -1),
    ],
)
def test_arange_int64_short_range_crossing_int32_max(start, end, step):
    expected = torch.arange(start, end, step, dtype=torch.int64)
    actual = flag_gems.arange_start(
        start, end, step, dtype=torch.int64, device=flag_gems.device
    )
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.arange
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_arange_large_grid_stride(dtype):
    # Exceeds the 65535 * 128 single-wave grid limit so grid-stride indexing is exercised.
    end = 65535 * 128 + 1029
    res_out = flag_gems.arange(end, dtype=dtype, device=flag_gems.device)
    ref_out = torch.arange(end, dtype=dtype, device="cpu")

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out[-4096:].cpu(), ref_out[-4096:])
    utils.gems_assert_equal(res_out.cpu(), ref_out)
