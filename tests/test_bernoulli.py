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

BERNOULLI_P_VALUES = [0.0, 0.7] if cfg.QUICK_MODE else [0.0, 0.3, 0.7, 1.0]


@pytest.mark.bernoulli_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_bernoulli_(shape, dtype):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    p = 0.5
    flag_gems.bernoulli_(x, p)

    # Check that all values are 0 or 1
    assert ((x == 0) | (x == 1)).all()

    # Check that the mean is approximately p (statistical test)
    mean = x.float().mean().item()
    assert abs(mean - p) < 0.1


@pytest.mark.bernoulli_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("p", BERNOULLI_P_VALUES)
def test_bernoulli_various_p(shape, dtype, p):
    x = torch.empty(size=shape, dtype=dtype, device=flag_gems.device)
    flag_gems.bernoulli_(x, p)

    # Check that all values are 0 or 1
    assert ((x == 0) | (x == 1)).all()

    # Check boundary cases
    if p == 0.0:
        assert (x == 0).all()
    elif p == 1.0:
        assert (x == 1).all()
    else:
        # Check that the mean is approximately p
        mean = x.float().mean().item()
        assert abs(mean - p) < 0.15


@pytest.mark.bernoulli
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_bernoulli(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.bernoulli(inp)

    # Check that all values are 0 or 1
    assert ((res_out == 0) | (res_out == 1)).all()

    # Statistical check: mean of output should approximate mean of input probabilities
    expected_mean = inp.float().mean().item()
    actual_mean = res_out.float().mean().item()
    assert abs(actual_mean - expected_mean) < 0.1


@pytest.mark.bernoulli_
def test_bernoulli__strided_self_keeps_gaps():
    buf = torch.full((8, 16), -777.0, dtype=torch.float32, device=flag_gems.device)
    view = buf[:, ::2]

    flag_gems.bernoulli_(view, 0.5)

    assert ((view == 0) | (view == 1)).all()
    assert (buf[:, 1::2] == -777.0).all()
