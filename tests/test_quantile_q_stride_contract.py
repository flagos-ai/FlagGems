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

pytestmark = pytest.mark.quantile


@pytest.mark.parametrize(
    "layout", ["offset_stride3", "broadcast_stride0", "tail_stride2"]
)
@pytest.mark.parametrize("interpolation", ["lower", "nearest", "linear"])
def test_quantile_q_storage_stride(layout, interpolation):
    source = torch.arange(51, dtype=torch.float32).reshape(3, 17)
    if layout == "offset_stride3":
        backing = torch.tensor([1.0, 0.125, 0.75, 0.9, 0.5, 0.2, 0.8, 0.875])
        q_cpu = backing[1::3]
        q = backing.to(flag_gems.device)[1::3]
    elif layout == "broadcast_stride0":
        backing = torch.tensor([1.0, 0.375, 0.875, 0.0, 1.0, 0.125])
        q_cpu = backing[1:2].expand(5)
        q = backing.to(flag_gems.device)[1:2].expand(5)
    else:
        backing = torch.full((67,), 0.75)
        backing[1::2] = torch.linspace(0.0, 1.0, 33)
        q_cpu = backing[1::2]
        q = backing.to(flag_gems.device)[1::2]
    assert q.storage_offset() == q_cpu.storage_offset() == 1
    assert q.stride() == q_cpu.stride()
    reference = torch.quantile(source, q_cpu, dim=-1, interpolation=interpolation)
    result = flag_gems.quantile(
        source.to(flag_gems.device), q, dim=-1, interpolation=interpolation
    )
    assert result.shape == reference.shape
    utils.gems_assert_equal(result, reference)
