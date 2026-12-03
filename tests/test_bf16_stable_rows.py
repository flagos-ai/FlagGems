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


import os

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.sort_stable,
    pytest.mark.skipif(
        os.getenv("FLAG_GEMS_BF16_STABLE_SORT") != "1",
        reason="requires the optional BF16 stable sorting extension",
    ),
]


@pytest.mark.parametrize(
    "rows,width", [(4, 513), (65, 2049), (8, 4096), (8, 65537), (32, 32769)]
)
@pytest.mark.parametrize("descending", [False, True])
def test_bf16_stable_rows(rows, width, descending):
    gen = torch.Generator().manual_seed(15)
    host = torch.randint(-3, 4, (rows, width), generator=gen).bfloat16()
    bits = host.view(torch.int16)
    bits[:, 0::11] = 32705
    bits[:, 1::11] = -63
    bits[:, 2::11] = -32768
    bits[:, 3::11] = 0
    host[:, 4::11] = torch.inf
    host[:, 5::11] = -torch.inf
    ref = torch.sort(host, dim=-1, stable=True, descending=descending)
    with flag_gems.use_gems(include=["sort_stable"]):
        values, indices = torch.sort(
            host.to(flag_gems.device).T, dim=0, stable=True, descending=descending
        )
    assert torch.equal(indices.T.cpu(), ref.indices)
    assert torch.equal(values.T.cpu().view(torch.int16), ref.values.view(torch.int16))
