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
from ._op_spec_utils import (
    SPEC_BROADCAST_SHAPE_PAIRS,
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_int_input,
)

# lcm_ runs lcm in place: integer-only, mirrors the test_lcm.py grid with the
# in-place contract added (result identity + self mutation).
SPEC_LCM_DTYPES = [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]

_SPECIAL_VALUES = [0, 1, -1, 2, -2, 3, 5, 7, 9, 16, 64, 97, 100, 128]


def _special_tensor(dtype, shape, values):
    numel = 1
    for s in shape:
        numel *= s
    if numel == 0:
        return torch.empty(shape, dtype=dtype, device=flag_gems.device)
    vals = torch.tensor(values, dtype=torch.int64)
    vals = vals.repeat((numel + len(vals) - 1) // len(vals))[:numel]
    info = torch.iinfo(dtype)
    vals = vals.clamp(int(info.min), int(info.max))
    return vals.reshape(shape).to(dtype).to(flag_gems.device)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_lcm__spec_ranges(shape, dtype, value_range):
    # Type-1 x Type-2 x Type-3 grid for the in-place op; the input tensor must
    # be mutated in place and returned.
    _, low, high = value_range
    inp1 = spec_int_input(dtype, shape, low, high)
    inp2 = spec_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.lcm_(ref_inp2)
    res_out = flag_gems.lcm_(inp1, inp2)

    assert res_out is inp1
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_lcm__special_values(shape, dtype):
    # Zero / ±1 / power-of-two / prime payloads through the in-place path.
    for values in _SPECIAL_VALUES, [0, 1], [-1, 1]:
        inp1 = _special_tensor(dtype, shape, values)
        inp2 = _special_tensor(dtype, shape, values[::-1])
        ref_out = utils.to_reference(inp1.clone()).lcm_(utils.to_reference(inp2))
        res_out = flag_gems.lcm_(inp1, inp2)
        assert res_out is inp1
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_lcm__dtype_boundaries(dtype):
    # Overflow-wrap payloads in place: the wrapped product must come back with
    # the magnitude ATen reports, INT_MIN pairs stay INT_MIN.
    info = torch.iinfo(dtype)
    low = int(info.min)
    if dtype is torch.int64:
        a_vals = [2**62, -(2**62), low, low, 0, 1]
        b_vals = [3, 3, 0, 1, low, low]
        expected = [2**62, 2**62, 0, low, 0, low]
    else:
        a_vals = [2**30 + 1, 2**30, low, low, 0, 1]
        b_vals = [3, 3, 0, 1, low, low]
        expected = [1073741821, 1073741824, 0, low, 0, low]
    a = torch.tensor(a_vals, dtype=dtype, device=flag_gems.device)
    b = torch.tensor(b_vals, dtype=dtype, device=flag_gems.device)
    expected_t = torch.tensor(expected, dtype=dtype)
    res = flag_gems.lcm_(a, b)
    assert res is a
    utils.gems_assert_equal(a, expected_t)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape_pair", SPEC_BROADCAST_SHAPE_PAIRS)
def test_lcm__spec_broadcast(shape_pair, dtype):
    # Type-4 broadcast in place: B expands against full-size A; the storage
    # and shape of A must be preserved.
    shape_a, shape_b = shape_pair
    inp1 = spec_int_input(dtype, shape_a, -128, 128)
    inp2 = spec_int_input(dtype, shape_b, -128, 128)
    ref_out = utils.to_reference(inp1.clone()).lcm_(utils.to_reference(inp2))
    res_out = flag_gems.lcm_(inp1, inp2)

    assert res_out is inp1
    assert res_out.shape == shape_a
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize(
    "pair",
    [("int8", "int32"), ("uint8", "int64"), ("int16", "int32"), ("int32", "int64")],
)
def test_lcm__mixed_dtypes(dtype, pair):
    # Mixed-dtype promotion in place: self keeps its dtype, values follow the
    # ATen-promoted common dtype.
    d1 = getattr(torch, pair[0])
    d2 = getattr(torch, pair[1])
    inp1 = spec_int_input(d1, (64,), -100, 100)
    inp2 = spec_int_input(d2, (64,), -100, 100)
    ref_out = utils.to_reference(inp1.clone()).lcm_(utils.to_reference(inp2))
    res_out = flag_gems.lcm_(inp1, inp2)
    assert res_out.dtype == inp1.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("shape", [s for s in SPEC_SHAPES if len(s) >= 2])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_lcm__noncontiguous_self(shape, dtype):
    # In-place on a transposed view: the strided storage must be updated in
    # place with ATen's values.
    rows, cols = shape[0], shape[-1]
    base1 = spec_int_input(dtype, (rows, cols), -100, 100)
    base2 = spec_int_input(dtype, (rows, cols), -100, 100)
    inp1 = base1.t()
    ref_out = utils.to_reference(base1.t().clone()).lcm_(utils.to_reference(base2.t()))
    res_out = flag_gems.lcm_(inp1, base2.t())
    assert res_out is inp1
    assert not res_out.is_contiguous()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (3, 0), ()])
def test_lcm__empty(shape, dtype):
    # 0-numel shapes return the tensor untouched without a kernel launch; the
    # () shape has one element and must match ATen's lcm of empty==empty==0.
    inp1 = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_out = utils.to_reference(inp1.clone()).lcm_(utils.to_reference(inp2))
    res_out = flag_gems.lcm_(inp1, inp2)
    assert res_out is inp1
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
def test_lcm__self_inverse(dtype):
    # lcm_(a, a) leaves |a| in the buffer, extremes included.
    info = torch.iinfo(dtype)
    inp = spec_int_input(dtype, (257,), int(info.min), int(info.max))
    expected = utils.to_reference(inp).abs()
    res_out = flag_gems.lcm_(inp, inp)
    assert res_out is inp
    utils.gems_assert_equal(res_out, expected)
