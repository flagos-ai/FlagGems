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

LSHIFT_DTYPES = utils.ALL_INT_DTYPES + utils.BYTE_DTYPES

# Shift amounts include the boundaries: 0 (identity), bitwidth-1 (sign bit),
# bitwidth (wraps to 0 in the shift count's own dtype) and one above. Values
# span all five value ranges so the sign-bit propagation of negative operands
# is exercised, not just the positive window.
LSHIFT_SHAPES = [(), (1,), (256,), (1024, 1024), (20, 320, 15), (16, 128, 64, 60)]


def _bitwidth(dtype):
    return torch.iinfo(dtype).bits


@pytest.mark.lshift_tensor
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
@pytest.mark.parametrize("shape", LSHIFT_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
@pytest.mark.parametrize("shift_kind", ["tensor", "scalar0", "scalar_boundary"])
def test_lshift_tensor_ranges(shape, dtype, value_range, shift_kind):
    torch.manual_seed(0)
    value = utils.make_range_input(shape, dtype, value_range)
    bits = _bitwidth(dtype)
    if shift_kind == "tensor":
        shift = utils.randint_in_range(shape, dtype, 0, min(7, bits)).to(
            flag_gems.device
        )
        expected = torch.ops.aten.__lshift__.Tensor(
            utils.to_reference(value), utils.to_reference(shift)
        )
        actual = flag_gems.__lshift__(value, shift)
    elif shift_kind == "scalar0":
        expected = torch.ops.aten.__lshift__.Scalar(utils.to_reference(value), 0)
        actual = flag_gems.__lshift__(value, 0)
    else:
        # Shift by the full bitwidth: ATen masks the count, so the result is 0
        # for every input; the kernel must reproduce the masked semantics.
        expected = torch.ops.aten.__lshift__.Scalar(utils.to_reference(value), bits)
        actual = flag_gems.__lshift__(value, bits)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_tensor
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
def test_lshift_negative_values(dtype):
    """Negative operands shifted into the sign bit keep ATen's wrap-around."""
    torch.manual_seed(0)
    info = torch.iinfo(dtype)
    value = torch.tensor(
        [info.min, info.min + 1, -1, -2, info.max], dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    for shift in (0, 1, 2):
        shift_t = torch.tensor([shift], dtype=dtype, device=flag_gems.device)
        expected = torch.ops.aten.__lshift__.Tensor(
            utils.to_reference(value), utils.to_reference(shift_t)
        )
        actual = flag_gems.__lshift__(value, shift_t.expand_as(value))
        utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_scalar
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
def test_lshift_scalar(dtype):
    value = torch.randint(0, 100, (11, 17), dtype=dtype, device=flag_gems.device)
    expected = torch.ops.aten.__lshift__.Scalar(utils.to_reference(value), 3)

    actual = flag_gems.__lshift__(value, 3)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_scalar
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
@pytest.mark.parametrize("shape", LSHIFT_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
@pytest.mark.parametrize("scalar", [1, 3, -1])
def test_lshift_scalar_ranges(shape, dtype, value_range, scalar):
    torch.manual_seed(0)
    value = utils.make_range_input(shape, dtype, value_range)
    # A negative python-int shift is masked by ATen exactly like an
    # out-of-range one; the kernel must match the masked semantics.
    expected = torch.ops.aten.__lshift__.Scalar(utils.to_reference(value), scalar)
    actual = flag_gems.__lshift__(value, scalar)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_scalar
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
def test_lshift_noncontiguous(dtype):
    """Shifts on transposed strided views must match the contiguous copy."""
    torch.manual_seed(0)
    base = torch.randint(0, 100, (32, 64, 3), dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp = base.permute(2, 0, 1)[::2]
    shift = torch.randint(0, 4, inp.shape, dtype=dtype, device=flag_gems.device)
    expected = torch.ops.aten.__lshift__.Tensor(
        utils.to_reference(inp), utils.to_reference(shift)
    )
    actual = flag_gems.__lshift__(inp, shift)

    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_inplace
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
@pytest.mark.parametrize("shape", LSHIFT_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_ilshift_tensor_ranges(shape, dtype, value_range):
    """The in-place overload writes into the operand and keeps its identity."""
    torch.manual_seed(0)
    value = utils.make_range_input(shape, dtype, value_range)
    shift = utils.randint_in_range(shape, dtype, 0, 7).to(flag_gems.device)
    expected = torch.ops.aten.__lshift__.Tensor(
        utils.to_reference(value.clone()), utils.to_reference(shift)
    )
    actual = flag_gems.__ilshift__(value, shift)

    assert actual is value
    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_inplace
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
@pytest.mark.parametrize("shape", LSHIFT_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_ilshift_zero_dim_tensor_other(shape, dtype, value_range):
    """A 0-dim tensor shift broadcasts against any rank, including scalars."""
    torch.manual_seed(0)
    value = utils.make_range_input(shape, dtype, value_range)
    shift = torch.tensor(2, dtype=dtype, device=flag_gems.device)
    expected = torch.ops.aten.__lshift__.Tensor(
        utils.to_reference(value.clone()), utils.to_reference(shift)
    )
    actual = flag_gems.__ilshift__(value, shift)

    assert actual is value
    utils.gems_assert_equal(actual, expected)


@pytest.mark.lshift_tensor_out
@pytest.mark.lshift_scalar_out
@pytest.mark.parametrize("dtype", LSHIFT_DTYPES)
def test_lshift_output_overloads(dtype):
    value = torch.randint(0, 100, (9, 13), dtype=dtype, device=flag_gems.device)
    shift = torch.randint(0, 7, value.shape, dtype=dtype, device=flag_gems.device)
    expected_tensor = torch.ops.aten.__lshift__.Tensor(
        utils.to_reference(value), utils.to_reference(shift)
    )
    expected_scalar = torch.ops.aten.__lshift__.Scalar(utils.to_reference(value), 2)
    tensor_out = torch.empty_like(value)
    scalar_out = torch.empty_like(value)

    tensor_result = flag_gems.__lshift__(value, shift, out=tensor_out)
    scalar_result = flag_gems.__lshift__(value, 2, out=scalar_out)

    assert tensor_result is tensor_out
    assert scalar_result is scalar_out
    utils.gems_assert_equal(tensor_out, expected_tensor)
    utils.gems_assert_equal(scalar_out, expected_scalar)
