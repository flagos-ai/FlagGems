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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin"
    or triton.runtime.driver.active.get_current_target().arch != 3,
    reason="requires Kunlunxin KL3",
)


@pytest.mark.addmv
@pytest.mark.addmv_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m, n", [(0, 3), (3, 0)])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_addmv_empty_backward_nonfinite(dtype, m, n, value):
    bias = torch.ones(m, dtype=dtype, device="cpu", requires_grad=True)
    mat = torch.empty((m, n), dtype=dtype, device="cpu", requires_grad=True)
    vec = torch.ones(n, dtype=dtype, device="cpu", requires_grad=True)
    grad = torch.full((m,), value, dtype=dtype, device="cpu")
    alpha = value if m == 0 else 1.0
    inputs = (bias, mat, vec)
    expected = torch.addmv(*inputs, beta=0.0, alpha=alpha)
    reference = torch.autograd.grad(expected, inputs, grad)

    tensors = [x.detach().to(flag_gems.device).requires_grad_() for x in inputs]
    result = flag_gems.addmv(*tensors, beta=0.0, alpha=alpha)
    actual = torch.autograd.grad(result, tensors, grad.to(flag_gems.device))
    for got, want in zip(actual, reference):
        torch.testing.assert_close(got.cpu(), want, equal_nan=True)
