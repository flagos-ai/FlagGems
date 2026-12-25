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
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import flag_gems
from flag_gems.ops.sin import sin

from . import accuracy_utils as utils


@pytest.mark.sin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sin(ref_inp)
    res_out = flag_gems.sin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sin
@pytest.mark.parametrize("requires_grad", [False, True])
def test_sin_fake_tensor(monkeypatch, requires_grad):
    def forbid_pointer(tensor):
        raise AssertionError("sin must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    with FakeTensorMode():
        inp = torch.empty((3, 5), requires_grad=requires_grad).t()
        actual = sin(inp)
        assert isinstance(actual, FakeTensor)
        assert actual.shape == inp.shape
        assert actual.stride() == inp.stride()
        assert actual.dtype == inp.dtype
        assert actual.device == inp.device
        assert actual.requires_grad == requires_grad
        if requires_grad:
            (grad,) = torch.autograd.grad(
                actual, inp, torch.ones_like(actual), create_graph=True
            )
            (grad_grad,) = torch.autograd.grad(grad, inp, torch.ones_like(grad))
            assert isinstance(grad_grad, FakeTensor)
            assert grad_grad.shape == inp.shape


@pytest.mark.sin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.sin_(ref_inp)
    res_out = flag_gems.sin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
