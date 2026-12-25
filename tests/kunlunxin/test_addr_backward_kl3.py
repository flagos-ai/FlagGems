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
import triton

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin"
    or triton.runtime.driver.active.get_current_target().arch != 3,
    reason="requires Kunlunxin KL3",
)


def check_single_launch(grad, vec1, vec2):
    # KL3 reports no device events through the CUDA profiler. Count all
    # Triton launches, including any helpers, without replacing other hooks.
    from triton import knobs

    launches = []

    def record_launch(metadata):
        launches.append(metadata.get()["name"])

    hook = knobs.runtime.launch_enter_hook
    hook.add(record_launch)
    try:
        result = flag_gems.addr_backward(grad, vec1, vec2, alpha=0.75, beta=-0.5)
        flag_gems.runtime.torch_device_fn.synchronize()
    finally:
        hook.remove(record_launch)
    assert len(launches) == 1, launches
    assert "addr" in launches[0], launches
    return result


@pytest.mark.addr_backward
@pytest.mark.parametrize("m, n", [(1, 65), (67, 129)])
def test_addr_backward_strided_single_launch_kl3(m, n):
    # Cross the 64-element reduction boundary with non-unit input strides.
    device = flag_gems.device
    grad = torch.randn((n, m), device=device, dtype=torch.float32).T
    vec1 = torch.randn(2 * m, device=device, dtype=torch.float32)[::2]
    vec2 = torch.randn(2 * n, device=device, dtype=torch.float32)[::2]
    dx, dv1, dv2 = check_single_launch(grad, vec1, vec2)
    g = grad.cpu()
    utils.gems_assert_close(dx, -0.5 * g, torch.float32)
    utils.gems_assert_close(dv1, 0.75 * (g @ vec2.cpu()), torch.float32, reduce_dim=n)
    utils.gems_assert_close(dv2, 0.75 * (g.T @ vec1.cpu()), torch.float32, reduce_dim=m)
