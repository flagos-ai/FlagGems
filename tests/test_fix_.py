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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp, True)

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    # In-place: result and the mutated input must match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fix__byte(shape, dtype):
    # ATen fix_ accepts integer dtypes and leaves them unchanged.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "ascend":
        ref_inp = ref_inp.cpu()

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)


# ---------------------------------------------------------------------------
# fix_ spec grid
#
# fix_ is the in-place twin of fix: truncation toward zero for floats and a
# no-op for integers.  All five spec value ranges sit inside the valid domain.
# ---------------------------------------------------------------------------

FIX_INPLACE_SPEC_SHAPES = utils.POINTWISE_SHAPES

FIX_INPLACE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

FIX_INPLACE_SPEC_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
] + utils.FP8_DTYPES


def _make_fix_inplace_input(dtype, shape, low, high):
    """Sample a fix_ operand in [low, high] with both ends pinned."""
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


@pytest.mark.fix_
@pytest.mark.parametrize("shape", FIX_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FIX_INPLACE_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FIX_INPLACE_VALUE_RANGES)
def test_fix__range(shape, dtype, value_range):
    # In-place truncation toward zero over the five spec value ranges. fp8
    # has no ATen fix_ kernel; the reference is the float32 upcast, quantized
    # back to the fp8 dtype so both sides carry identical output rounding.
    _, low, high = value_range
    inp = _make_fix_inplace_input(dtype, shape, low, high)
    if dtype.is_floating_point:
        snapshot = inp.float().cpu().clone()
    else:
        # int32 values above 2**24 lose precision in fp32; the reference for
        # integer dtypes runs on the original values.
        snapshot = inp.cpu().clone()

    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    assert res_out.dtype == dtype
    ref_out = torch.fix(snapshot).to(dtype)
    if dtype.is_floating_point:
        utils.gems_assert_close(
            inp.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
        )
    else:
        utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.fix_
@pytest.mark.parametrize("shape", FIX_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_fix__integer_identity(shape, dtype):
    # Integer dtypes pass through fix_ unchanged, including the dtype extremes.
    inp = _make_fix_inplace_input(dtype, shape, None, None)
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_equal(res_out, utils.to_reference(inp))
    assert res_out.dtype == dtype


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.FP8_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("nan", [float("nan"), -1.5, 0.0, 2.5]),
        ("signed_zero", [-0.0, 0.0, -1.5, 1.5]),
        ("mixed", [float("nan"), -0.5, 0.5, -0.0]),
    ],
)
def test_fix__special_values(dtype, scenario, payload):
    # NaN propagates through trunc and -0.0 stays -0.0 for the negative
    # branch. The reference runs in fp32 for fp8 (no ATen fix_ kernel there).
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device).to(dtype)
    snapshot = inp.float().cpu().clone()
    ref_out = torch.fix(snapshot).to(dtype)
    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    utils.gems_assert_close(
        inp.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("inf", [float("inf"), float("-inf"), 0.0, -0.0]),
        ("mixed", [float("nan"), float("inf"), float("-inf"), -0.5, 0.5]),
    ],
)
def test_fix__infinite_values(dtype, scenario, payload):
    # +-inf propagate through trunc for the regular float dtypes (fp8 is
    # covered by the finite payload grid above).
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_out = torch.fix(inp.float().cpu()).to(dtype)
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_close(
        res_out.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_fix__noncontiguous(dtype):
    # A sliced input is materialized before the flat-offset kernel runs and
    # written back into the self tensor.
    if dtype.is_floating_point:
        inp = torch.randn(8, 18, dtype=dtype, device=flag_gems.device) * 10
        inp = inp[::2, ::3]
        snapshot = inp.float().cpu().clone()
    else:
        # randn has no int64 kernel on CUDA; integers pass through fix_
        # unchanged, so the sliced layout is what this case exercises.
        inp = utils.randint_in_range((8, 18), dtype).to(flag_gems.device)[::2, ::3]
        snapshot = inp.cpu().clone()

    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    ref_out = torch.fix(snapshot)
    if dtype.is_floating_point:
        utils.gems_assert_close(inp.float().cpu(), ref_out.float().cpu(), torch.float32)
    else:
        utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_fix__empty_and_zero_dim(dtype):
    # Empty and 0-dim tensors: nothing to truncate, shape is preserved.
    empty = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.fix_(empty)
    assert res_out.shape == empty.shape

    zero_dim = torch.tensor(
        -1.5 if dtype.is_floating_point else -2, dtype=dtype, device=flag_gems.device
    )
    res_out = flag_gems.fix_(zero_dim)
    utils.gems_assert_equal(res_out, torch.fix(zero_dim.cpu()))
