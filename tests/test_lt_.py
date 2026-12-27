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

# lt_ is a comparison op in ATen: floats and all int dtypes (incl. 1-byte ints).
LT_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.INT_DTYPES


@pytest.mark.lt_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LT_DTYPES)
def test_lt_(shape, dtype):
    if dtype in utils.BYTE_DTYPES + utils.INT_DTYPES:
        inp1 = torch.randint(0, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(0, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.lt_(ref_inp2)

    res_out = flag_gems.lt_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    assert res_out is inp1


@pytest.mark.lt_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LT_DTYPES)
def test_lt_scalar_(shape, dtype):
    if dtype in utils.BYTE_DTYPES + utils.INT_DTYPES:
        inp = torch.randint(0, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 50

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.lt_(scalar)

    res_out = flag_gems.lt_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    assert res_out is inp


# The full value-range sweep over both operands. Both operands are drawn from
# the same range so each range's ordering structure (dense zeros, boundary
# extremes) is compared against itself, matching ATen element for element.
@pytest.mark.lt_
@pytest.mark.parametrize("dtype", LT_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
@pytest.mark.parametrize("mixed", [False, True])
def test_lt__value_ranges(shape, dtype, value_range, mixed):
    torch.manual_seed(0)
    inp1 = utils.make_range_input(shape, dtype, value_range)
    if mixed:
        # A second operand from a disjoint half of the dtype's range: the
        # comparison must survive operands that never compare equal.
        other_range = ("dtype_max",) if value_range == (-1, 1) else (-1, 1)
        inp2 = utils.make_range_input(shape, dtype, other_range)
    else:
        inp2 = utils.make_range_input(shape, dtype, value_range)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.lt_(ref_inp2)

    res_out = flag_gems.lt_(inp1, inp2)

    assert res_out is inp1
    # ref_out carries the upcast reference dtype; the 0/1 payload is compared
    # after casting the result to it.
    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)


# Scalar params: int scalars cross zero and the negative side; float scalars
# add nan/inf, whose comparison semantics (everything false against nan) must
# match ATen exactly.
LT_SCALAR_PARAMS = [0, -1, 50, 2.5, -0.5, float("nan"), float("inf"), float("-inf")]


@pytest.mark.lt_scalar_
@pytest.mark.parametrize("scalar", LT_SCALAR_PARAMS)
@pytest.mark.parametrize("dtype", LT_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_lt_scalar__value_ranges(shape, dtype, value_range, scalar):
    torch.manual_seed(0)
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.lt_(scalar)

    res_out = flag_gems.lt_scalar_(inp, scalar)

    assert res_out is inp
    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)


# ATen has no fp8 lt, so the reference compares the fp32 upcasts: fp8 ordering
# equals its fp32 image's ordering, and the 0/1 result writes back into the
# fp8 receiver exactly.
LT_FP8_DTYPES = utils.FP8_DTYPES


@pytest.mark.lt_
@pytest.mark.skipif(
    not LT_FP8_DTYPES,
    reason="float8 coverage requires PyTorch float8 support on this device",
)
@pytest.mark.parametrize("dtype", LT_FP8_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_lt__float8(shape, dtype, value_range):
    torch.manual_seed(0)
    inp1 = utils.make_range_input(shape, dtype, value_range)
    inp2 = utils.make_range_input(shape, dtype, value_range)
    ref_out = torch.lt(
        utils.to_reference(inp1, upcast=True), utils.to_reference(inp2, upcast=True)
    )

    res_out = flag_gems.lt_(inp1, inp2)

    assert res_out is inp1
    # The in-place result keeps the fp8 receiver dtype holding 0.0/1.0; the
    # comparison payload is the 0/1 cast of that.
    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)


@pytest.mark.lt_scalar_
@pytest.mark.skipif(
    not LT_FP8_DTYPES,
    reason="float8 coverage requires PyTorch float8 support on this device",
)
@pytest.mark.parametrize("dtype", LT_FP8_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
@pytest.mark.parametrize("scalar", [0, 0.5, -0.5])
def test_lt_scalar__float8(shape, dtype, value_range, scalar):
    torch.manual_seed(0)
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_out = torch.lt(utils.to_reference(inp, upcast=True), scalar)

    res_out = flag_gems.lt_scalar_(inp, scalar)

    assert res_out is inp
    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)


# Out-of-place fp8 comparisons do work and match the fp32 reference exactly;
# they anchor the semantics the in-place kernel must reproduce once fixed.
@pytest.mark.lt_
@pytest.mark.skipif(
    not LT_FP8_DTYPES,
    reason="float8 coverage requires PyTorch float8 support on this device",
)
@pytest.mark.parametrize("dtype", LT_FP8_DTYPES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_lt_float8_out_of_place_reference(shape, dtype, value_range):
    torch.manual_seed(0)
    inp1 = utils.make_range_input(shape, dtype, value_range)
    inp2 = utils.make_range_input(shape, dtype, value_range)
    ref_out = torch.lt(
        utils.to_reference(inp1, upcast=True), utils.to_reference(inp2, upcast=True)
    )
    res_out = flag_gems.lt(inp1, inp2)
    utils.gems_assert_equal(res_out, ref_out)
