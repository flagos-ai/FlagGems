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
from . import unary_gradient as cases

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.mark.relu6
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu6(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.relu6(ref_inp)
    res_out = flag_gems.relu6(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.relu6_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu6_inplace_non_contiguous(dtype):
    if not IS_KUNLUNXIN:
        pytest.skip("kunlunxin-only non-contiguous relu6_ regression")
    base = torch.tensor(
        [-5.0, 10.0, 2.0, -3.0, 9.0, 4.0, 7.0, -1.0, 0.0, 8.0, 1.0, 5.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_base = utils.to_reference(base.clone(), True)
    ref_out = torch.ops.aten.relu6_(ref_base[::2])

    res_view = base[::2]
    res_out = flag_gems.relu6_(res_view)

    assert res_out is res_view
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(base, ref_base, dtype)


@pytest.mark.relu6
@pytest.mark.relu6_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu6_nan_propagation(dtype):
    values = [-2.0, 0.0, 2.0, 6.0, 7.0, float("inf"), float("-inf"), float("nan")]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.cpu(), True)
    else:
        ref_inp = utils.to_reference(inp, True)
    ref_out = torch.nn.functional.relu6(ref_inp)

    if IS_KUNLUNXIN:
        res_out = flag_gems.relu6(inp)
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
        assert torch.isnan(res_out.cpu()[-1]).item()

        inp_inplace = inp.clone()
        res_inplace = flag_gems.relu6_(inp_inplace)
        assert res_inplace is inp_inplace
        utils.gems_assert_close(res_inplace, ref_out, dtype, equal_nan=True)
        assert torch.isnan(res_inplace.cpu()[-1]).item()
    else:
        pytest.skip("NaN propagation is only verified by the kunlunxin override")


@pytest.mark.relu6
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu6_input_gradient(shape, dtype):
    cases.input_gradient(
        flag_gems.relu6, torch.nn.functional.relu6, "relu6", dtype, shape
    )


@pytest.mark.relu6
def test_relu6_input_gradient_at_the_bounds():
    # The rule of ATen's hardtanh: no gradient at 0 and at 6.
    x = torch.tensor([-1.0, 0.0, 3.0, 6.0, 7.0], device=flag_gems.device)
    ref_x = utils.to_reference(x).requires_grad_()
    ref_out = torch.nn.functional.relu6(ref_x)
    res_out = flag_gems.relu6(x.requires_grad_())

    (ref_dx,) = torch.autograd.grad(ref_out, ref_x, torch.ones_like(ref_x))
    (dx,) = torch.autograd.grad(res_out, x, torch.ones_like(x))
    utils.gems_assert_equal(dx, ref_dx)


@pytest.mark.relu6
def test_relu6_cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_input_gradient(torch.nn.functional.relu6, "relu6")


@pytest.mark.relu6
@cases.generic_entry_point(flag_gems.relu6, "relu6")
def test_relu6_keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.keyword_argument(flag_gems.relu6, torch.nn.functional.relu6, "input")
