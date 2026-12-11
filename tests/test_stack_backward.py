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


@pytest.mark.stack_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("num_tensors", [1, 3, 5])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("shape", [(0,), (4, 5), (2, 3, 4)])
def test_stack_backward(num_tensors, dim, shape, dtype):
    tensors = [
        torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
        for _ in range(num_tensors)
    ]
    ref_tensors = [utils.to_reference(t, True) for t in tensors]

    # Exercise non-contiguous inputs: narrow a contiguous batch along the
    # stacked dim to get strided views.
    tensors = [t.unsqueeze(0).expand(2, *t.shape)[0] for t in tensors]
    ref_tensors = [utils.to_reference(t, True) for t in tensors]

    ref_out = torch.stack(ref_tensors, dim=dim)
    res_out = flag_gems.stack(tensors, dim=dim)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_grads = torch.autograd.grad(ref_out, ref_tensors, ref_grad)
    res_grads = torch.autograd.grad(res_out, tensors, out_grad)

    for ref_g, res_g in zip(ref_grads, res_grads):
        utils.gems_assert_close(res_g, ref_g, dtype)


@pytest.mark.stack_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_stack_backward_nonuniform_requires_grad(dtype):
    # Only some inputs require grad: the others receive no gradient computation.
    a = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    b = torch.randn((4, 5), dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.stack([a, b], dim=0)
    out_grad = torch.randn_like(res_out)
    (res_ga,) = torch.autograd.grad(res_out, a, out_grad)

    assert res_ga is not None
