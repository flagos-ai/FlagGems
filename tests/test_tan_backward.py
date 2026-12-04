# Copyright 2026, The FlagOS Contributors.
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


@pytest.mark.tan_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tan_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward_zero(dtype):
    # d/dx tan(x) at x = 0 is exactly 1.
    inp = torch.zeros((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tan_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward_strided(dtype):
    inp = torch.randn((7, 9), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp = inp.transpose(0, -1)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
