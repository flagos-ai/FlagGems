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


@pytest.mark.uniform_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_uniform_(shape, dtype):
    x = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    flag_gems.uniform_(x, -3, 3)
    assert (x <= 3.0).all()
    assert (x >= -3.0).all()


@pytest.mark.uniform_
def test_uniform_strided_destination():
    base = torch.full((4, 8), -1.0, device=flag_gems.device)
    view = base[:, 1::2]
    assert flag_gems.uniform_(view) is view
    assert (view >= 0).all()
    assert (base[:, ::2] == -1).all()
