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


@pytest.mark.kthvalue
@pytest.mark.parametrize("n", [65536, 65537, 131073])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transpose", [False, True])
def test_long_kthvalue(n, dtype, transpose):
    generator = torch.Generator().manual_seed(234)
    data = torch.randint(-7, 8, (2, n), generator=generator).to(dtype)
    data[:, ::19] = float("nan")
    data[:, 1::19] = -0.0
    data[:, 2::19] = float("-inf")
    data[:, 3::19] = float("inf")
    inp = data.to(flag_gems.device)
    dim = 0 if transpose else 1
    if transpose:
        inp = inp.T
        data = data.T
    sorted_values = data.sort(dim=dim).values
    for k in (1, 9, n // 2, n - 9, n):
        with flag_gems.use_gems(include=["kthvalue"]):
            values, indices = torch.kthvalue(inp, k, dim=dim, keepdim=True)
        indices = indices.cpu()
        assert indices.dtype == torch.int64
        assert torch.all((indices >= 0) & (indices < n))
        bits = torch.int32 if dtype == torch.float32 else torch.int16
        gathered_bits = data.view(bits).gather(dim, indices)
        assert torch.equal(gathered_bits, values.view(bits).cpu())
        torch.testing.assert_close(
            values.cpu().squeeze(dim),
            sorted_values.select(dim, k - 1),
            rtol=0,
            atol=0,
            equal_nan=True,
        )
