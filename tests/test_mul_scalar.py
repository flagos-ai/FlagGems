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


def _assert_mul_scalar(inp, scalar, dtype, caplog):
    ref = torch.mul(utils.to_reference(inp, dtype.is_floating_point), scalar)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.mul_scalar)):
        res = flag_gems.mul_scalar(inp, scalar)
    assert f"{utils.gems_log_prefix(flag_gems.mul_scalar)} MUL_SCALAR" in caplog.text
    if dtype.is_floating_point:
        utils.gems_assert_close(res, ref, dtype, equal_nan=True)
    else:
        utils.gems_assert_equal(res, ref)


@pytest.mark.mul_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_mul_scalar_float(shape, scalar, dtype, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    _assert_mul_scalar(inp, scalar, dtype, caplog)


@pytest.mark.mul_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_mul_scalar_int(shape, dtype, caplog):
    inp = torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    _assert_mul_scalar(inp, 3, dtype, caplog)
