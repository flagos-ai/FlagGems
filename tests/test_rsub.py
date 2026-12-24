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

from .accuracy_utils import (
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    gems_assert_close,
    gems_assert_equal,
    to_reference,
)


@pytest.mark.rsub
@pytest.mark.rsub_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rsub_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)

    ref_out = torch.rsub(ref_inp1, ref_inp2)
    res_out = flag_gems.rsub_tensor(inp1, inp2)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rsub
@pytest.mark.rsub_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rsub_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    inp2 = 0.5

    ref_out = torch.rsub(ref_inp1, inp2)
    res_out = flag_gems.rsub_scalar(inp1, inp2)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rsub
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_rsub_wide_integer():
    x = torch.tensor([-(2**42) + 3, -1, 0, 2**37 + 5])
    y = torch.tensor([7, -5, 3, -9])
    actual = flag_gems.rsub_tensor(x.to(flag_gems.device), y.to(flag_gems.device))
    gems_assert_equal(actual, torch.rsub(x, y))
