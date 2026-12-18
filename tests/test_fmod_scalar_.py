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

from .accuracy_utils import gems_assert_equal


@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("divisor", [3, -7, 32767, -32768])
def test_fmod_scalar_inplace_int16(divisor):
    # aclnnInplaceFmodScalar does not accept Int16. Keep the oracle on
    # CPU, including on runs without --ref cpu, and test every input value.
    values = torch.arange(-32768, 32768, dtype=torch.int32).short()
    for step in (1, 2):
        reference = torch.full((values.numel() * step,), 19, dtype=torch.int16)
        reference[::step] = values
        storage = reference.to(flag_gems.device, copy=True)
        reference[::step].fmod_(divisor)
        view = storage[::step]
        result = flag_gems.fmod_scalar_(view, divisor)
        assert result is view
        assert result.dtype == torch.int16
        assert result.stride() == (step,)
        gems_assert_equal(storage, reference)
