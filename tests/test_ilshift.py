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

# Bitwise ops need integer-only shapes, extracted from shared hand-tuned test suite
INPLACE_BITWISE_SHAPES = [
    ((512, 1024), (512, 1024)),
    ((256, 512), (1, 512)),
    ((256, 512), (256, 1)),
    ((1024,), ()),
]


@pytest.mark.ilshift
@pytest.mark.parametrize("shapes", INPLACE_BITWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + [torch.uint8])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_ilshift(shapes, dtype):
    """Exercise the registered ``__ilshift__`` operator (``a <<= b``) directly."""
    shape_a, shape_b = shapes
    res_a = torch.randint(0, 100, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    res_b = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(flag_gems.device)
    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__ilshift__(ref_b)
    out = flag_gems.__ilshift__(res_a, res_b)

    assert out is res_a
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.ilshift
@pytest.mark.parametrize("shapes", INPLACE_BITWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("dtype", [torch.int8])
def test_ilshift_int8(shapes, dtype):
    shape_a, shape_b = shapes
    res_a = torch.randint(-100, 100, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    res_b = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(flag_gems.device)
    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__ilshift__(ref_b)
    out = flag_gems.__ilshift__(res_a, res_b)

    assert out is res_a
    utils.gems_assert_close(res_a, ref_a, dtype)


# ---------------------------------------------------------------------------
# ilshift spec grid
#
# ilshift (bitwise_left_shift_) is integer-only: floats and fp8 have no shift
# semantics and ATen rejects them, so the dtype sweep covers int8/uint8/
# int16/int32/int64. Shapes are the spec's REQUIRED_SHAPES (0-5 dims); the
# value-range grid follows the operator-test spec adapted to the shift domain:
# the shifted operand uses the spec's five ranges clamped to the dtype, and the
# shift count stays in [0, dtype_bits) so the ATen reference itself is defined.
# ---------------------------------------------------------------------------

ILSHIFT_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (257,),  # regular 1-dim
    (257, 257),  # regular 2-dim
    (20, 17, 15),  # regular 3-dim
    (16, 17, 17, 33),  # 4-dim
    (16, 7, 9, 11, 13),  # 5-dim
]

ILSHIFT_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

ILSHIFT_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
]

# Spec type-4 broadcast pairs over the integer dtypes: 1-dim and multi-dim
# right operands against full-size left operands.
ILSHIFT_BROADCAST_SHAPE_PAIRS = [
    ((257, 257), (1, 257)),
    ((257, 257), (257, 1)),
    ((257, 257), (257,)),
    ((20, 17, 15), (1, 17, 15)),
    ((20, 17, 15), (17, 15)),
    ((20, 17, 15), (15,)),
    ((16, 17, 17, 33), (1, 17, 1, 33)),
    ((16, 17, 17, 33), (17, 33)),
    ((16, 7, 9, 11, 13), (1, 1, 9, 1, 13)),
    ((16, 7, 9, 11, 13), (11, 13)),
    ((16, 7, 9, 11, 13), (13,)),
]

# Scalar shift-count params (spec type-5 int grid): positive / negative is not
# representable (ATen raises), zero and the dtype's bit-width boundary are.
ILSHIFT_SCALAR_SHIFTS = [
    ("shift_zero", 0),
    ("shift_one", 1),
    ("shift_half", 3),
]


def _make_shift_input(dtype, shape, low, high):
    """Sample an integer tensor in [low, high] with both ends pinned."""
    if high is None:
        high = torch.iinfo(dtype).max
    if low is None:
        low = torch.iinfo(dtype).min
    info = torch.iinfo(dtype)
    low = max(int(low), int(info.min))
    high = min(int(high), int(info.max))
    low = min(low, high)
    high = min(high, torch.iinfo(torch.int64).max - 1)
    inp = torch.randint(low, high + 1, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    if inp.numel() > 1:
        edges = torch.tensor([low, high], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[:2] = edges
    return inp


@pytest.mark.ilshift
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("shape", ILSHIFT_SHAPES)
@pytest.mark.parametrize("dtype", ILSHIFT_DTYPES)
@pytest.mark.parametrize("value_range", ILSHIFT_VALUE_RANGES)
def test_ilshift_range(shape, dtype, value_range):
    _, low, high = value_range
    res_a = _make_shift_input(dtype, shape, low, high)
    # Shift counts stay in [0, bits) so the ATen reference is defined; a
    # broadcast () count shifts every element by the same amount.
    bits = torch.iinfo(dtype).bits
    res_b = torch.randint(0, bits, (), dtype=dtype, device="cpu").to(flag_gems.device)
    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__ilshift__(ref_b)
    res_a = flag_gems.bitwise_left_shift_(res_a, res_b)
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.ilshift
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("shape", ILSHIFT_SHAPES)
@pytest.mark.parametrize("dtype", ILSHIFT_DTYPES)
def test_ilshift_broadcast_shift_counts(shape, dtype):
    # Element-wise shift counts drawn from [0, bits) as a full-size tensor,
    # exercising every shift distance against the same left operand.
    bits = torch.iinfo(dtype).bits
    res_a = _make_shift_input(dtype, shape, None, None)
    res_b = torch.randint(0, bits, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__ilshift__(ref_b)
    res_a = flag_gems.bitwise_left_shift_(res_a, res_b)
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.ilshift
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("shape_pair", ILSHIFT_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", ILSHIFT_DTYPES)
def test_ilshift_broadcast(shape_pair, dtype):
    # Spec type-4 broadcast: the right (count) operand expands against the
    # full-size left operand.
    shape_a, shape_b = shape_pair
    bits = torch.iinfo(dtype).bits
    res_a = _make_shift_input(dtype, shape_a, None, None)
    res_b = torch.randint(0, bits, shape_b, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__ilshift__(ref_b)
    res_a = flag_gems.bitwise_left_shift_(res_a, res_b)
    assert res_a.shape == shape_a
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.ilshift
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("shape", ILSHIFT_SHAPES)
@pytest.mark.parametrize("dtype", ILSHIFT_DTYPES)
@pytest.mark.parametrize("param", ILSHIFT_SCALAR_SHIFTS)
def test_ilshift_scalar_shift(shape, dtype, param):
    # Spec type-5 int params: scalar shift counts at 0 / 1 / mid-bit boundaries.
    _, shift = param
    bits = torch.iinfo(dtype).bits
    if shift >= bits:
        pytest.skip("shift count exceeds this dtype's bit width")
    res_a = _make_shift_input(dtype, shape, None, None)
    ref_a = utils.to_reference(res_a.clone())

    ref_a.__ilshift__(shift)
    res_a = flag_gems.bitwise_left_shift_(res_a, shift)
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.ilshift
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
@pytest.mark.parametrize("dtype", ILSHIFT_DTYPES)
@pytest.mark.parametrize("value_range", ILSHIFT_VALUE_RANGES)
def test_ilshift_zero_count_range(dtype, value_range):
    # Shifting by 0 must return the operand unchanged for every value range,
    # including the dtype's extremes.
    _, low, high = value_range
    res_a = _make_shift_input(dtype, (256,), low, high)
    ref_a = utils.to_reference(res_a.clone())

    ref_a.__ilshift__(0)
    res_a = flag_gems.bitwise_left_shift_(res_a, 0)
    utils.gems_assert_close(res_a, ref_a, dtype)
