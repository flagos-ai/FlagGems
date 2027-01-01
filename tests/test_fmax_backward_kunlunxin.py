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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

pytestmark = [
    pytest.mark.skipif(
        not IS_KUNLUNXIN,
        reason="kunlunxin broadcast-gradient reduction-order regression",
    ),
]


def _cpu_ref(t):
    """Reference tensor on CPU for the broadcast-gradient oracle.

    The kunlunxin device ATen multi-axis reduction accumulates the reduced axes
    in a different order than CPU ATen, so FP32 broadcast gradients can differ
    by 1-2 ulp between the device and CPU references. The kunlunxin fmax
    reduction kernel follows ATen's CPU SumKernel order, so compare against the
    deterministic CPU reference.
    """
    return utils.to_reference(t).cpu()


@pytest.mark.fmax_backward
def test_fmax_backward_broadcast_large_plus_small_grad():
    # Upstream gradient with a large cancelling pair around a small residual.
    # The reduction must not let a fixed lane order let 1e8 swallow the +1.
    a = torch.tensor(
        1.0, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    b = torch.zeros(8, dtype=torch.float32, device=flag_gems.device)
    grad = torch.tensor(
        [1e8, -1e8, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    a_ref = _cpu_ref(a).detach().requires_grad_()
    b_ref = _cpu_ref(b)
    torch.fmax(a_ref, b_ref).backward(_cpu_ref(grad))
    flag_gems.fmax(a, b).backward(grad)
    utils.gems_assert_equal(a.grad, a_ref.grad)
    assert a.grad.item() == 1.0
