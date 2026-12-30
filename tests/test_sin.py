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


@pytest.mark.sin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sin(ref_inp)
    res_out = flag_gems.sin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.sin_(ref_inp)
    res_out = flag_gems.sin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sin
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP64")
def test_hygon_sin_fp64_autograd():
    ref = torch.linspace(0.25, 4.0, 257, dtype=torch.float64, requires_grad=True)
    x = ref.detach().to(flag_gems.device).requires_grad_()
    expected = torch.sin(ref)
    actual = flag_gems.sin(x)
    grad = torch.linspace(-1, 1, x.numel(), dtype=x.dtype)
    expected.backward(grad)
    actual.backward(grad.to(x.device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x.grad.cpu(), ref.grad, rtol=1e-12, atol=1e-12)
