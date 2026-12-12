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


@pytest.mark.nan_to_num_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("nan", [None, 0.0, 2.3])
@pytest.mark.parametrize("posinf", [None, 999.0])
@pytest.mark.parametrize("neginf", [None, -999.0])
def test_nan_to_num_(shape, dtype, nan, posinf, neginf):
    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    base.view(-1)[0] = float("nan")
    if base.numel() > 1:
        base.view(-1)[1] = float("inf")
    if base.numel() > 2:
        base.view(-1)[2] = float("-inf")

    ref_input = utils.to_reference(base)
    ref_out = ref_input.nan_to_num_(nan=nan, posinf=posinf, neginf=neginf)

    inp1 = base.clone()
    res_out = flag_gems.nan_to_num_(inp1, nan=nan, posinf=posinf, neginf=neginf)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_input)
    assert res_out is inp1


@pytest.mark.nan_to_num_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_nan_to_num__low_precision(shape, dtype):
    # Integer tensors have no NaN/inf representation, so native nan_to_num_ is
    # the identity on them; the host wrapper must not hit torch.finfo (which
    # only accepts floating dtypes) and the kernel must leave values as-is.
    inp1 = torch.randint(1, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    ref_input = utils.to_reference(inp1.clone())
    ref_out = ref_input.nan_to_num_()

    res_out = flag_gems.nan_to_num_(inp1)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_input)
    assert res_out is inp1
