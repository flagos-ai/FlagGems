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
from flag_gems.ops.i0 import i0_backward

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    I0_SHAPES = [(1024, 1024)]
else:
    I0_SHAPES = [(1024, 1024), (20, 320, 15), (16, 128, 64, 60)]


@pytest.mark.i0
@pytest.mark.parametrize("shape", I0_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_i0(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.i0(ref_inp)
    res_out = flag_gems.i0(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.i0_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_i0_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.i0_(ref_inp)
    res_out = flag_gems.i0_(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.i0_out
@pytest.mark.parametrize("shape", I0_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_i0_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.i0(ref_inp, out=ref_out)

    out = torch.empty_like(inp)
    res_out = flag_gems.i0_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.i0_backward
@pytest.mark.parametrize("shape", I0_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_i0_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)

    res_out = flag_gems.i0(inp)
    ref_out = torch.i0(ref_inp)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad, True)

    # Full autograd chain: d/dx I0(x) = I1(x).
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_out_grad)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)

    # The public backward primitive must agree with the autograd path.
    res_direct = i0_backward(out_grad, inp)
    utils.gems_assert_close(res_direct, ref_in_grad, dtype)
