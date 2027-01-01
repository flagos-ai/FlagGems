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


@pytest.mark.randint_like
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_randint_like(shape, dtype):
    x = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.randint_like(x, 10)
    ref_out = utils.to_reference(res_out)
    assert (ref_out >= 0).all()
    assert (ref_out < 10).all()


@pytest.mark.randint_like
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_randint_like_high_one(dtype):
    # The only value below a high of 1 is 0.
    x = torch.randn(size=(20, 320, 15), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.randint_like(x, 1)

    assert res_out.dtype == dtype
    assert (res_out == 0).all()
