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


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("max", marks=pytest.mark.foreach_max),
        pytest.param("norm", marks=pytest.mark.foreach_norm_scalar),
    ],
)
def test_large_foreach_reduction_on_device(name):
    values = [
        torch.linspace(-1, 1, 131072, dtype=torch.float32, device=flag_gems.device)
        for _ in range(2)
    ]
    reference = [v.cpu() for v in values]
    if name == "max":
        actual = flag_gems._foreach_max(values)
        expected = torch._foreach_max(reference)
    else:
        actual = flag_gems._foreach_norm(values, 2)
        expected = torch._foreach_norm(reference, 2)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.cpu(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.foreach_norm_scalar
def test_large_foreach_norm_multichunk_on_device():
    """A tensor large enough to need several reduction chunks per entry.

    The single-chunk size above only exercises a kernel that reduces a whole
    tensor in one program; four 2**20-element entries also cover the
    partial-plus-combine path (and, on the Kunlunxin override, its unmasked
    direct-pointer stage one).
    """
    values = [
        torch.linspace(-2, 2, 1 << 20, dtype=torch.float32, device=flag_gems.device)
        for _ in range(4)
    ]
    # An fp64 CPU reference avoids the ~8e-6 relative accumulation noise of a
    # CPU-side fp32 norm over 2**20 elements (the fp32 kernel matches fp64 to
    # ~6e-8 relative), letting the helper's fp32 tolerance check the kernel.
    reference = [v.cpu().double() for v in values]
    actual = flag_gems._foreach_norm(values, 2)
    expected = torch._foreach_norm(reference, 2)
    for got, want in zip(actual, expected):
        utils.gems_assert_close(got, want, torch.float32)


@pytest.mark.foreach_norm_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="KLX direct norm tile limit"
)
@pytest.mark.parametrize("delta", [-128, 128])
def test_klx_foreach_norm_final_tile_limit(delta):
    # Both lengths select the smallest 128-element tile. One more chunk
    # than 2**20 would make the rounded final reduction exceed Triton's limit.
    n = (1 << 27) + delta
    x = torch.ones(n, dtype=torch.float32, device=flag_gems.device)
    result = flag_gems._foreach_norm([x], 2)[0]
    expected = torch.tensor(n**0.5, dtype=torch.float32)
    utils.gems_assert_close(result.cpu(), expected, torch.float32)
