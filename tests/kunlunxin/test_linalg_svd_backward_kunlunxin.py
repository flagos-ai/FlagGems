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

"""Kunlunxin boundary test for ``_linalg_svd`` backward tile limits."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin single-program backward padded-tile limit",
)


# Requested in review:
# https://github.com/flagos-ai/FlagGems/pull/11656#discussion_r5032013373
@pytest.mark.linalg_svd_backward
@pytest.mark.parametrize("shape", [(200, 150), (256, 256), (512, 512)])
def test_accuracy_linalg_svd_backward_kunlunxin_tile_limit(shape):
    """Shapes above the documented padded-tile limit fail early on Kunlunxin."""
    m, n = shape
    k = min(m, n)
    u = torch.empty((m, k), dtype=torch.float32, device=flag_gems.device)
    s = torch.empty((k,), dtype=torch.float32, device=flag_gems.device)
    vh = torch.empty((k, n), dtype=torch.float32, device=flag_gems.device)
    grad_u = torch.empty_like(u)
    grad_s = torch.empty_like(s)
    grad_vh = torch.empty_like(vh)

    with pytest.raises(NotImplementedError, match="padded tile"):
        flag_gems.linalg_svd_backward(grad_u, grad_s, grad_vh, u, s, vh)
