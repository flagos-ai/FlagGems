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

"""Kunlunxin Jacobi rotation regressions for extreme matrix scales."""

import pytest
import torch

import flag_gems

DEVICE = flag_gems.device

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin scalar-register Jacobi rotation normalization",
)


@pytest.mark.linalg_eigvalsh
@pytest.mark.parametrize("scale", [1e-13, 8e18])
def test_klx_eigvalsh_rotation_scale(scale):
    """The rotation must normalize its inputs so extreme scales stay finite.

    For ``[[0, s], [s, 0]]`` the exact spectrum is ``[-s, s]``.  An absolute
    cutoff or an unnormalised discriminant underflows/overflows at the ends of
    the float32 range and returns ``[0, 0]`` instead.
    """
    matrix = torch.tensor([[0.0, scale], [scale, 0.0]], dtype=torch.float32)
    actual = flag_gems.linalg_eigvalsh(matrix.to(DEVICE))
    expected = torch.tensor([-scale, scale], dtype=matrix.dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=0.0)
