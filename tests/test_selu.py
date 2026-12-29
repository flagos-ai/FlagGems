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


@pytest.mark.selu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selu(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.selu(ref_inp)
    res_out = flag_gems.selu(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.selu_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selu_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.selu_(ref_inp)
    res_out = flag_gems.selu_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.selu_
@pytest.mark.parametrize("shape", [(7, 5), (2, 19, 7), (0, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_selu__strided_or_double(shape, dtype):
    # The operator of PyTorch with FlagGems registered: a strided or a double input
    # used to go back to that operator, which is the FlagGems kernel itself.
    if dtype not in utils.ALL_FLOAT_DTYPES:
        pytest.skip("double is not supported on this backend")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).transpose(0, 1)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.selu_(ref_inp)
    with cases.registered("selu_"):
        res_out = torch.nn.functional.selu(inp, inplace=True)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.selu
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selu_input_gradient(shape, dtype):
    cases.input_gradient(flag_gems.selu, torch.nn.functional.selu, "selu", dtype, shape)


@pytest.mark.selu
def test_selu_input_gradient_at_zero():
    # At zero ATen takes the branch below zero: scale * alpha, not scale.
    x = torch.tensor([-2.0, 0.0, 2.0], device=flag_gems.device)
    ref_x = utils.to_reference(x).requires_grad_()
    ref_out = torch.nn.functional.selu(ref_x)
    res_out = flag_gems.selu(x.requires_grad_())

    (ref_dx,) = torch.autograd.grad(ref_out, ref_x, torch.ones_like(ref_x))
    (dx,) = torch.autograd.grad(res_out, x, torch.ones_like(x))
    utils.gems_assert_close(dx, ref_dx, torch.float32)


def _selu_(value):
    return torch.nn.functional.selu(value, inplace=True)


@pytest.mark.selu_
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_selu__input_gradient(shape, dtype):
    cases.inplace_input_gradient(flag_gems.selu_, _selu_, "selu_", dtype, shape)


@pytest.mark.selu_
def test_selu__input_gradient_rules():
    cases.inplace_rules(flag_gems.selu_, "selu_", _selu_)


@pytest.mark.selu
def test_selu_cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_input_gradient(torch.nn.functional.selu, "selu")


@pytest.mark.selu_
def test_selu__cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_inplace_input_gradient(_selu_, "selu_")


@pytest.mark.selu
@cases.generic_entry_point(flag_gems.selu, "selu")
def test_selu_keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.keyword_argument(flag_gems.selu, torch.nn.functional.selu, "input")


@pytest.mark.selu_
@cases.generic_entry_point(flag_gems.selu_, "selu_")
def test_selu__keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.inplace_keyword_argument(flag_gems.selu_, _selu_, "input")


@pytest.mark.selu
@cases.generic_entry_point(flag_gems.selu, "selu")
def test_selu_non_tensor_argument():
    # An argument that is not a tensor gets the TypeError of the kernel, as in ATen.
    with pytest.raises(TypeError):
        torch.nn.functional.selu(1)
    with pytest.raises(TypeError):
        flag_gems.selu(1)


@pytest.mark.selu
@utils._SKIP_FP64
def test_selu_input_gradient_keeps_double():
    # An upstream gradient beyond the range of float32: the gradient of a double input stays finite.
    cases.double_input_gradient(flag_gems.selu, torch.nn.functional.selu)


@pytest.mark.selu_
@utils._SKIP_FP64
def test_selu__input_gradient_keeps_double():
    # An upstream gradient beyond the range of float32: the gradient of a double input stays finite.
    cases.double_input_gradient(flag_gems.selu_, _selu_)
