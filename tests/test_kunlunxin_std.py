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


@pytest.mark.std
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="KLX shifted moments")
@pytest.mark.parametrize(
    "values",
    [
        (2.0**63, 3.0 * 2**62),
        (10000.0, 10001.0),
        (2.0**63, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 2.0**63),
    ],
)
@pytest.mark.parametrize("dim", [None, 1, 0])
def test_klx_std_shifted_moments(values, dim):
    x = torch.tensor(values, dtype=torch.float32)
    if dim is not None:
        x = x.repeat(8, 1)
        if dim == 0:
            x = x.t().contiguous()
    expected = torch.std(x, dim=dim, correction=0)
    actual = flag_gems.std(x.to(flag_gems.device), dim=dim, correction=0)
    utils.gems_assert_close(actual.cpu(), expected, x.dtype)
