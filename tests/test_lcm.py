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

# lcm is integer-only: the host wrapper rejects float/bool the same way ATen
# does, so the grid sweeps every supported integer dtype.
SPEC_LCM_DTYPES = [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]

# Special payloads: zeros, ones, units, powers of two, primes and the dtype's
# extreme — each class stresses a different gcd/lcm branch.
_SPECIAL_VALUES = [0, 1, -1, 2, -2, 3, 5, 7, 9, 16, 64, 97, 100, 128]
_SPECIAL_DTYPES = [torch.int32, torch.int64]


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


@pytest.mark.lcm
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_lcm_spec_ranges(shape, dtype, value_range):
    # Type-1 x Type-2 x Type-3 grid: all five value ranges across 0-5 dim
    # shapes for every integer dtype, compared exactly against ATen.
    _, low, high = value_range
    inp1 = spec_int_input(dtype, shape, low, high)
    inp2 = spec_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.lcm(ref_inp1, ref_inp2)
    res_out = flag_gems.lcm(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_lcm_special_values(shape, dtype):
    # Zero / ±1 / unit / power-of-two / prime payloads hit every gcd branch
    # (either operand zero, gcd==1, shared powers of two, coprime primes).
    for values in _SPECIAL_VALUES, [0, 1], [-1, 1]:
        inp1 = _special_tensor(dtype, shape, values)
        inp2 = _special_tensor(dtype, shape, values[::-1])
        ref_out = torch.lcm(utils.to_reference(inp1), utils.to_reference(inp2))
        res_out = flag_gems.lcm(inp1, inp2)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_lcm_dtype_boundaries(dtype):
    # Overflow-wrap payloads: products that exceed the dtype width must come
    # back with the magnitude ATen reports (abs of the wrapped pattern), and
    # INT_MIN pairs keep ATen's INT_MIN saturation.
    info = torch.iinfo(dtype)
    low = int(info.min)
    if dtype is torch.int64:
        a_vals = [2**62, -(2**62), 3 * 2**61, low, low, 0, 1]
        b_vals = [3, 3, 5, 0, 1, low, low]
        expected = [
            2**62,
            2**62,
            2**61,  # true lcm 15*2**61 wraps; ATen reports the wrapped magnitude
            0,
            low,
            0,
            low,
        ]
    else:
        a_vals = [2**30 + 1, 2**30, 46341, low, low, 0, 1, 46341]
        b_vals = [3, 3, 46340, 0, 1, low, low, 46341]
        expected = [
            1073741821,
            1073741824,
            2147441940,
            0,
            low,
            0,
            low,
            46341,
        ]
    a = torch.tensor(a_vals, dtype=dtype, device=flag_gems.device)
    b = torch.tensor(b_vals, dtype=dtype, device=flag_gems.device)
    expected_t = torch.tensor(expected, dtype=dtype)
    utils.gems_assert_equal(flag_gems.lcm(a, b), expected_t)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape_pair", SPEC_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("order", ["tensor_tensor", "tensor_broadcast"])
def test_lcm_spec_broadcast(shape_pair, dtype, order):
    # Type-4 broadcast: both operands full-size, then B expanding against the
    # full-size A. Integer inputs stay inside a range where the exact lcm is
    # well-defined per element.
    shape_a, shape_b = (
        shape_pair
        if order == "tensor_tensor"
        else (
            shape_pair[0],
            shape_pair[1][-1:],
        )
    )
    inp1 = spec_int_input(dtype, shape_a, -128, 128)
    inp2 = spec_int_input(dtype, shape_b, -128, 128)
    ref_out = torch.lcm(utils.to_reference(inp1), utils.to_reference(inp2))
    res_out = flag_gems.lcm(inp1, inp2)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize(
    "pair",
    [("int8", "int32"), ("uint8", "int64"), ("int16", "int32"), ("int32", "int64")],
)
def test_lcm_mixed_dtypes(dtype, pair):
    # Mixed-dtype promotion: lcm must run in the ATen-promoted common dtype.
    d1 = getattr(torch, pair[0])
    d2 = getattr(torch, pair[1])
    inp1 = spec_int_input(d1, (64,), -100, 100)
    inp2 = spec_int_input(d2, (64,), -100, 100)
    ref_out = torch.lcm(utils.to_reference(inp1), utils.to_reference(inp2))
    res_out = flag_gems.lcm(inp1, inp2)
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("shape", [s for s in SPEC_SHAPES if s])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_lcm_noncontiguous(shape, dtype):
    # Transposed views force strided loads through the elementwise kernel; the
    # result must still be a fresh contiguous tensor with ATen's values.
    base1 = spec_int_input(
        dtype, (shape[-1], shape[0] if len(shape) > 1 else 1), -100, 100
    )
    base2 = spec_int_input(
        dtype, (shape[-1], shape[0] if len(shape) > 1 else 1), -100, 100
    )
    inp1 = base1.t() if len(shape) > 1 else base1
    inp2 = base2.t() if len(shape) > 1 else base2
    ref_out = torch.lcm(utils.to_reference(inp1), utils.to_reference(inp2))
    res_out = flag_gems.lcm(inp1, inp2)
    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (3, 0), (2, 0, 4), ()])
def test_lcm_empty(shape, dtype):
    # numel == 0 must return an empty result without launching the kernel;
    # () has numel 1 but no dimensions.
    inp1 = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.lcm(utils.to_reference(inp1), utils.to_reference(inp2))
    res_out = flag_gems.lcm(inp1, inp2)
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("dtype", SPEC_LCM_DTYPES)
def test_lcm_self_inverse(dtype):
    # lcm(a, a) == |a| for every value including dtype extremes.
    info = torch.iinfo(dtype)
    inp = spec_int_input(dtype, (257,), int(info.min), int(info.max))
    ref_inp = utils.to_reference(inp)
    ref_out = torch.lcm(ref_inp, ref_inp)
    res_out = flag_gems.lcm(inp, inp)
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(res_out, ref_inp.abs())


@pytest.mark.lcm
@pytest.mark.parametrize("call", ["float", "bool", "mixed_bool"])
def test_lcm_rejects_non_integer(call):
    # float/bool are rejected with the same error class ATen raises; the
    # wrapper must fail cleanly rather than silently computing something.
    if call == "float":
        a = torch.ones(4, dtype=torch.float32, device=flag_gems.device)
        b = torch.ones(4, dtype=torch.float32, device=flag_gems.device)
    elif call == "bool":
        a = torch.ones(4, dtype=torch.bool, device=flag_gems.device)
        b = torch.ones(4, dtype=torch.bool, device=flag_gems.device)
    else:
        # ATen's int+bool promotion computes in the integer dtype, so only the
        # all-float pair is rejected cleanly.
        pytest.skip("int/bool promotion is accepted by both sides")
    with pytest.raises(TypeError):
        flag_gems.lcm(a, b)
