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


@pytest.mark.eq_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_eq_(shape, dtype):
    inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.eq_(ref_inp2)

    res_out = flag_gems.eq_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.eq_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_eq_scalar_(shape, dtype):
    inp = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.eq_(scalar)

    res_out = flag_gems.eq_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


# ---------------------------------------------------------------------------
# eq_ / eq_scalar_ spec grid
#
# In-place equality: the boolean result is stored back into the self tensor,
# so every dtype the kernel accepts is fair game (0.0/1.0 round-trip through
# every destination dtype).  Value-range grid follows the operator-test spec
# with both ends pinned.
# ---------------------------------------------------------------------------

EQ_INPLACE_SPEC_SHAPES = utils.POINTWISE_SHAPES

EQ_INPLACE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

EQ_INPLACE_SPEC_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
] + utils.FP8_DTYPES


def _make_eq_inplace_input(dtype, shape, low, high):
    """Sample an eq_ operand in [low, high] with both ends pinned."""
    if dtype.is_floating_point:
        if high is None:
            high = float(torch.finfo(dtype).max)
        if low is None:
            low = float(torch.finfo(dtype).min)
        values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
        # Two-sided linear map: values in [0, 0.5] cover [low, 0] and values
        # in [0.5, 1) cover [0, high], so no intermediate exceeds the larger
        # endpoint magnitude (a single low + values*(high-low) overflows fp32
        # when the range spans the full dtype, e.g. bf16 [min, max]).
        inp = torch.empty_like(values)
        lower = values < 0.5
        inp[lower] = low + values[lower] * 2 * (0.0 - low)
        inp[~lower] = (values[~lower] - 0.5) * 2 * high
        inp = inp.to(dtype)
        if inp.numel() > 1:
            edges = torch.tensor(
                [low, high], dtype=torch.float32, device=flag_gems.device
            ).to(dtype)
            inp.view(-1)[:2] = edges
        return inp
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


@pytest.mark.eq_
@pytest.mark.parametrize("shape", EQ_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", EQ_INPLACE_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", EQ_INPLACE_VALUE_RANGES)
def test_eq__range(shape, dtype, value_range):
    # In-place tensor-tensor equality over the five spec value ranges: the
    # boolean result lands back in the self tensor as 0/1 of that dtype.
    _, low, high = value_range
    inp1 = _make_eq_inplace_input(dtype, shape, low, high)
    inp2 = _make_eq_inplace_input(dtype, shape, low, high)
    snapshot1 = inp1.cpu().clone()
    snapshot2 = inp2.cpu().clone()

    res_out = flag_gems.eq_(inp1, inp2)

    assert res_out is inp1
    assert res_out.dtype == dtype
    # ATen eq_ stores the boolean result into the self tensor's dtype.
    ref_out = torch.ops.aten.eq_(snapshot1, snapshot2)
    utils.gems_assert_equal(inp1.cpu(), ref_out)


@pytest.mark.eq_
@pytest.mark.parametrize("shape", EQ_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", EQ_INPLACE_SPEC_DTYPES)
def test_eq__self_compare(shape, dtype):
    # x eq_ x is all-true for every value range (NaN would break this, but the
    # range grid never produces NaN).
    inp = _make_eq_inplace_input(dtype, shape, None, None)
    res_out = flag_gems.eq_(inp, inp)

    assert res_out is inp
    if dtype.is_floating_point:
        assert bool((inp.float() != 0).sum() == inp.numel()) or inp.numel() == 0
    else:
        assert bool((inp != 0).all()) or inp.numel() == 0


# Spec type-4 broadcast pairs: only the right (other) operand broadcasts; the
# self tensor keeps its shape.
EQ_INPLACE_BROADCAST_SHAPE_PAIRS = [
    ((1024, 1024), (1024, 1)),
    ((1024, 1024), (1, 1024)),
    ((1024, 1024), (1024,)),
    ((20, 320, 15), (20, 1, 15)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (15,)),
    ((16, 128, 64, 60), (1, 128, 1, 60)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 7, 57, 32, 29), (1, 1, 57, 1, 29)),
    ((16, 7, 57, 32, 29), (32, 29)),
    ((16, 7, 57, 32, 29), (29,)),
]

EQ_INPLACE_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
] + utils.FP8_DTYPES


@pytest.mark.eq_
@pytest.mark.parametrize("shape_pair", EQ_INPLACE_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", EQ_INPLACE_BROADCAST_DTYPES)
def test_eq__broadcast(shape_pair, dtype):
    # The right operand broadcasts against the full-size self tensor.
    shape_a, shape_b = shape_pair
    inp1 = _make_eq_inplace_input(dtype, shape_a, -1.0, 1.0)
    inp2 = _make_eq_inplace_input(dtype, shape_b, -1.0, 1.0)
    snapshot1 = inp1.cpu().clone()
    snapshot2 = inp2.cpu().clone()

    res_out = flag_gems.eq_(inp1, inp2)

    assert res_out is inp1
    assert inp1.shape == shape_a
    ref_out = torch.ops.aten.eq_(snapshot1, snapshot2)
    utils.gems_assert_equal(inp1.cpu(), ref_out)


@pytest.mark.eq_scalar_
@pytest.mark.parametrize("shape", EQ_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", EQ_INPLACE_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", EQ_INPLACE_VALUE_RANGES)
def test_eq_scalar__range(shape, dtype, value_range):
    # In-place scalar equality over the five spec value ranges.
    _, low, high = value_range
    inp = _make_eq_inplace_input(dtype, shape, low, high)
    snapshot = inp.cpu().clone()
    if high is None:
        scalar = low
    elif low is None:
        scalar = 0.0 if high == 0 else high
    else:
        scalar = low

    res_out = flag_gems.eq_scalar_(inp, scalar)

    assert res_out is inp
    assert res_out.dtype == dtype
    ref_out = torch.ops.aten.eq_(snapshot, scalar)
    utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.eq_scalar_
@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.float16, torch.bfloat16]
)
def test_eq_scalar__wrapped_number(dtype):
    # ATen wraps an out-of-window scalar into the tensor's dtype before the
    # in-place comparison; the 0/1 result lands in the self tensor's dtype.
    if dtype is torch.int8:
        inp = torch.tensor([-1, 0, 1], dtype=dtype, device=flag_gems.device)
        scalar = 255
    elif dtype is torch.uint8:
        inp = torch.tensor([0, 255], dtype=dtype, device=flag_gems.device)
        scalar = -1  # wraps to 255
    else:
        inp = torch.tensor([2048.0], dtype=dtype, device=flag_gems.device)
        scalar = 2049
    snapshot = inp.cpu().clone()

    res_out = flag_gems.eq_scalar_(inp, scalar)

    assert res_out is inp
    ref_out = torch.ops.aten.eq_(snapshot, scalar)
    utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.eq_scalar_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.FP8_DTYPES)
@pytest.mark.parametrize(
    "scalar",
    [0, -1, 1, 0.0, -0.0, float("nan"), float("inf"), float("-inf")],
)
def test_eq_scalar__special_scalars(dtype, scalar):
    # bool/int/float scalar boundaries through the in-place scalar entry.
    if flag_gems.vendor_name == "enflame" and dtype in utils.FP8_DTYPES:
        pytest.skip(
            "enflame topsaten aten::eq_.Scalar returns NOT_SUPPORT for fp8 tensors"
        )
    inp = _make_eq_inplace_input(dtype, (16, 16), -1.0, 1.0)
    snapshot = inp.float().cpu().clone()

    res_out = flag_gems.eq_scalar_(inp, scalar)

    assert res_out is inp
    # ATen eq_ on a float8 self tensor works natively on CUDA; for other
    # dtypes the reference is the direct in-place op.
    ref_out = torch.ops.aten.eq_(snapshot.to(dtype).to(flag_gems.device), scalar)
    utils.gems_assert_equal(inp.cpu(), ref_out.cpu())
