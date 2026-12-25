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


@pytest.mark.logical_not
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype",
    utils.ALL_FLOAT_DTYPES
    + utils.ALL_INT_DTYPES
    + utils.BYTE_DTYPES
    + utils.BOOL_TYPES,
)
def test_logical_not(shape, dtype):
    if dtype in utils.ALL_FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    elif dtype in utils.ALL_INT_DTYPES + utils.BYTE_DTYPES:
        inp = torch.randint(-1000, 1000, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.BOOL_TYPES:
        inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.logical_not(ref_inp)
    res_out = flag_gems.logical_not(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.logical_not_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype",
    utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES + utils.BOOL_TYPES,
)
def test_logical_not_(shape, dtype):
    if dtype in utils.ALL_FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    elif dtype in utils.ALL_INT_DTYPES + utils.BYTE_DTYPES:
        inp = torch.randint(-1000, 1000, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.BOOL_TYPES:
        inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.logical_not_()
    res_out = flag_gems.logical_not_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)


# The full value-range sweep. Truthiness is what logical_not observes, so the
# zero-dense "(-1, 0)" range and the boundary ranges exercise the same paths
# as the sign-dense ones — every range must agree with ATen elementwise.
LOGICAL_NOT_RANGE_DTYPES = (
    utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES + utils.BOOL_TYPES
)


@pytest.mark.logical_not_
@pytest.mark.parametrize("dtype", LOGICAL_NOT_RANGE_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_logical_not__value_ranges(shape, dtype, value_range):
    torch.manual_seed(0)
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.logical_not_()
    res_out = flag_gems.logical_not_(inp)

    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


# ATen has no fp8 logical_not, so the reference is the truthiness of the fp32
# upcast, which is exact for every finite fp8 value (NaN counts as true, like
# every other floating dtype).
@pytest.mark.logical_not_
@pytest.mark.skipif(
    not utils.FP8_DTYPES,
    reason="float8 coverage requires PyTorch float8 support on this device",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_logical_not__float8(dtype, shape):
    torch.manual_seed(0)
    span = torch.empty(shape, dtype=torch.float64, device="cpu").uniform_()
    inp = span.to(dtype).to(flag_gems.device)

    ref_out = torch.logical_not(utils.to_reference(inp, upcast=True))
    res_out = flag_gems.logical_not_(inp)

    assert res_out is inp
    # The in-place result keeps the fp8 receiver dtype holding 0.0/1.0; the
    # comparison payload is the 0/1 cast of that.
    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)
