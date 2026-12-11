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


@pytest.mark.relu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.relu(ref_inp)
    res_out = flag_gems.relu(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.relu_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.relu_(ref_inp)
    res_out = flag_gems.relu_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.parametrize(
    "op_name,log_name",
    [
        pytest.param("relu", "RELU_FORWARD", marks=pytest.mark.relu),
        pytest.param("relu_", "RELU__FORWARD", marks=pytest.mark.relu_),
    ],
)
@pytest.mark.parametrize("noncontiguous", [False, True])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_generic_relu_nonfinite(op_name, log_name, noncontiguous, dtype, caplog):
    gems_op = getattr(flag_gems, op_name)
    logger = utils.gems_log_logger(gems_op)
    if logger != "flag_gems.ops.relu":
        pytest.skip("This regression covers the generic ReLU implementation")

    inp = torch.tensor(
        [[float("nan"), float("-inf"), -2.0, -0.0], [0.0, 1.0, 2.0, float("inf")]],
        device=flag_gems.device,
        dtype=dtype,
    )
    if noncontiguous:
        inp = inp.t()

    ref = getattr(torch, op_name)(utils.to_reference(inp.clone()))
    with caplog.at_level("DEBUG", logger=logger):
        result = gems_op(inp)

    if op_name == "relu_":
        assert result is inp
    assert f"{utils.gems_log_prefix(gems_op)} {log_name}" in caplog.text
    utils.gems_assert_equal(result, ref, equal_nan=True)
