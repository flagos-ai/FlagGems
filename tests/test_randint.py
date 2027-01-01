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


@pytest.mark.randint
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_randint(shape, dtype):
    high = 100
    res_out = flag_gems.randint(
        high=high, size=shape, dtype=dtype, device=flag_gems.device
    )
    assert res_out.shape == shape
    assert res_out.dtype == dtype
    assert (res_out >= 0).all()
    assert (res_out < high).all()


@pytest.mark.randint
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_randint_high_one(dtype):
    # The only value below a high of 1 is 0.
    res_out = flag_gems.randint(1, (4097,), dtype=dtype, device=flag_gems.device)

    assert res_out.dtype == dtype
    assert (res_out == 0).all()


@pytest.mark.randint
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.parametrize("high", [97, 2**32, 2**40 + 7])
def test_evas_randint_word_boundary(high):
    values = flag_gems.randint(
        high, (4097,), dtype=torch.int64, device=flag_gems.device
    ).cpu()
    assert values.dtype == torch.int64
    in_range = (values >= 0) & (values < high)
    utils.gems_assert_equal(in_range, torch.ones_like(in_range))
    if high > 2**32:
        assert (values >= 2**32).any()
