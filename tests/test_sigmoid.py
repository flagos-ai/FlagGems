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


@pytest.mark.sigmoid
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.sigmoid(ref_inp)
    res_out = flag_gems.sigmoid(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sigmoid_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.sigmoid_(ref_inp)
    res_out = flag_gems.sigmoid_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sigmoid_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sigmoid_backward(shape, dtype):
    res_out = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_out)

    ref_out = utils.to_reference(res_out, True)
    ref_grad = utils.to_reference(res_grad, True)

    ref_in_grad = torch.ops.aten.sigmoid_backward(ref_grad, ref_out)
    res_in_grad = flag_gems.sigmoid_backward(res_grad, res_out)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads"),
    reason="Exercises the common FP64 kernel on CUDA and MUSA",
)
@pytest.mark.parametrize(
    "name",
    [
        pytest.param("sigmoid", marks=pytest.mark.sigmoid),
        pytest.param("sigmoid_", marks=pytest.mark.sigmoid_),
    ],
)
def test_sigmoid_fp64(name):
    x = torch.tensor(
        [1.0, 1.0 + 2**-30, -1.3, -float("inf"), float("inf"), float("nan")],
        dtype=torch.float64,
    )
    expected = torch.sigmoid(x)
    inp = x.to(flag_gems.device)
    actual = getattr(flag_gems, name)(inp)
    if name == "sigmoid_":
        assert actual is inp
    assert actual[0].item() != actual[1].item()
    utils.gems_assert_close(
        actual.cpu(), expected, torch.float64, rtol=1e-15, atol=0, equal_nan=True
    )


@pytest.mark.sigmoid_backward
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("nvidia", "mthreads"),
    reason="Exercises the common FP64 kernel on CUDA and MUSA",
)
def test_sigmoid_backward_fp64():
    output = torch.tensor([0.25, 0.25 + 2**-35, 0.65 + 2**-33], dtype=torch.float64)
    grad = torch.tensor([0.9, 0.9 + 2**-34, -0.7 + 2**-32], dtype=torch.float64)
    expected = torch.ops.aten.sigmoid_backward.default(grad, output)
    actual = flag_gems.sigmoid_backward(
        grad.to(flag_gems.device), output.to(flag_gems.device)
    )
    utils.gems_assert_close(actual.cpu(), expected, torch.float64, rtol=1e-15, atol=0)


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head FP32 sigmoid")
@pytest.mark.parametrize(
    "name",
    [
        pytest.param("sigmoid", marks=pytest.mark.sigmoid),
        pytest.param("sigmoid_", marks=pytest.mark.sigmoid_),
    ],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_thead_sigmoid_fp32_matches_aten(name, transpose):
    x = torch.linspace(-14, 12, 257 * 384, device=flag_gems.device).reshape(257, 384)
    if transpose:
        x = x.t()
    expected = torch.sigmoid(x)
    actual = getattr(flag_gems, name)(x)
    if name == "sigmoid_":
        assert actual is x
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
