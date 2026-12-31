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

RSHIFT_DTYPES = utils.ALL_INT_DTYPES + utils.BYTE_DTYPES


@pytest.mark.rshift
@pytest.mark.rshift__
@pytest.mark.rshift_tensor
# Covers one-, two-, and three-dimensional pointwise inputs.
@pytest.mark.parametrize("shape", [(1024,), (7, 13), (2, 3, 5)])
@pytest.mark.parametrize("dtype", RSHIFT_DTYPES)
def test_rshift_tensor(dtype, shape):
    # randint's default window is non-negative; int8 additionally gets
    # negative values so the arithmetic (sign-extending) shift is exercised,
    # while uint8 keeps the zero-extended logical shift.
    if dtype == torch.int8:
        value = torch.randint(-128, 100, shape, dtype=dtype, device=flag_gems.device)
    else:
        value = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
    shift = torch.randint(0, 7, shape, dtype=dtype, device=flag_gems.device)
    expected = torch.ops.aten.__rshift__.Tensor(
        utils.to_reference(value), utils.to_reference(shift)
    )

    actual = flag_gems.__rshift__(value, shift)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.rshift_scalar
@pytest.mark.parametrize("dtype", RSHIFT_DTYPES)
def test_rshift_scalar(dtype):
    if dtype == torch.int8:
        value = torch.randint(-128, 100, (11, 17), dtype=dtype, device=flag_gems.device)
    else:
        value = torch.randint(0, 100, (11, 17), dtype=dtype, device=flag_gems.device)
    expected = torch.ops.aten.__rshift__.Scalar(utils.to_reference(value), 3)

    actual = flag_gems.__rshift__(value, 3)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.rshift_tensor_out
@pytest.mark.rshift_scalar_out
@pytest.mark.parametrize("dtype", RSHIFT_DTYPES)
def test_rshift_output_overloads(dtype):
    if dtype == torch.int8:
        value = torch.randint(-128, 100, (9, 13), dtype=dtype, device=flag_gems.device)
    else:
        value = torch.randint(0, 100, (9, 13), dtype=dtype, device=flag_gems.device)
    shift = torch.randint(0, 7, value.shape, dtype=dtype, device=flag_gems.device)
    expected_tensor = torch.ops.aten.__rshift__.Tensor(
        utils.to_reference(value), utils.to_reference(shift)
    )
    expected_scalar = torch.ops.aten.__rshift__.Scalar(utils.to_reference(value), 2)
    tensor_out = torch.empty_like(value)
    scalar_out = torch.empty_like(value)

    tensor_result = flag_gems.__rshift__(value, shift, out=tensor_out)
    scalar_result = flag_gems.__rshift__(value, 2, out=scalar_out)

    assert tensor_result is tensor_out
    assert scalar_result is scalar_out
    utils.gems_assert_equal(tensor_out, expected_tensor)
    utils.gems_assert_equal(scalar_out, expected_scalar)


@pytest.mark.rshift_tensor_out
@pytest.mark.rshift_scalar_out
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_rshift_output_overloads_fp8_rejected(dtype):
    # Native bitwise_right_shift has no fp8 CUDA kernel; the op must reject
    # fp8 cleanly instead of failing inside the Triton compiler.
    value = torch.randn(4, dtype=torch.float32, device=flag_gems.device).to(dtype)
    out = torch.empty_like(value)
    with pytest.raises(NotImplementedError):
        flag_gems.__rshift__(value, 1, out=out)
    with pytest.raises(NotImplementedError):
        flag_gems.__rshift__(value, 1)
