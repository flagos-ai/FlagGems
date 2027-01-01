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


@pytest.mark.fix
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.fix(ref_inp)
    res_out = flag_gems.fix(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fix
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fix_byte(shape, dtype):
    # ATen fix accepts integer dtypes and leaves them unchanged.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp)
    if flag_gems.vendor_name == "ascend":
        ref_inp = ref_inp.cpu()

    ref_out = torch.fix(ref_inp)
    res_out = flag_gems.fix(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fix
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_fix_float64_keeps_every_bit():
    # float32 has neither the resolution nor the range of float64: the first
    # value lies closer to a whole number than its resolution.
    inp = torch.tensor(
        [-1 + 2.0**-30, -0.5, 2.0**53 + 2.0, -(2.0**53 + 2.0), 1e300, -1e300],
        dtype=torch.float64,
        device=flag_gems.device,
    )

    ref_out = torch.fix(utils.to_reference(inp))
    res_out = flag_gems.fix(inp)

    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# fix spec grid
#
# fix truncates toward zero for floats and leaves integers unchanged, so all
# five spec value ranges are inside the valid domain for every dtype.  ATen
# has no fix kernel for fp8 or bool, so those references run through float32
# (truncation is exact for every fp8 value).
# ---------------------------------------------------------------------------

FIX_SPEC_SHAPES = utils.POINTWISE_SHAPES

FIX_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

FIX_SPEC_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
] + utils.FP8_DTYPES


def _make_fix_input(dtype, shape, low, high):
    """Sample a fix operand in [low, high] with both ends pinned."""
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


@pytest.mark.fix
@pytest.mark.parametrize("shape", FIX_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FIX_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FIX_VALUE_RANGES)
def test_fix_range(shape, dtype, value_range):
    # Truncation toward zero over the five spec value ranges. fp8 has no ATen
    # fix kernel; the reference is the float32 upcast, quantized back to the
    # fp8 dtype so both sides carry identical output rounding.
    if flag_gems.vendor_name == "ascend" and not dtype.is_floating_point:
        # The reference calls torch.fix on the device, and CANN's aclnnTrunc
        # rejects every integer dtype (161002: "Tensor self not implemented for
        # DT_INT8/DT_UINT8/DT_INT32/DT_INT64, should be in dtype support list
        # [DT_FLOAT, DT_FLOAT16, DT_BFLOAT16]"), so the FlagGems result is
        # never compared.  Integer identity is covered by
        # test_fix_integer_identity, which uses no device reference.
        pytest.skip("aclnnTrunc rejects integer inputs on Ascend")
    _, low, high = value_range
    inp = _make_fix_input(dtype, shape, low, high)
    if dtype in utils.FP8_DTYPES:
        # The reference stays on CPU: with --ref cpu the assertion moves the
        # result there, so an on-device reference would mismatch devices.
        ref_out = torch.fix(inp.float().cpu()).to(dtype)
        res_out = flag_gems.fix(inp)
        utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)
    else:
        ref_inp = utils.to_reference(inp)
        if flag_gems.vendor_name == "ascend" and not dtype.is_floating_point:
            # aclnnTrunc accepts floating inputs only.
            ref_inp = ref_inp.cpu()
        ref_out = torch.fix(ref_inp)
        res_out = flag_gems.fix(inp)
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fix
@pytest.mark.parametrize("shape", FIX_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_fix_integer_identity(shape, dtype):
    # Integer dtypes pass through fix unchanged, including the dtype extremes.
    inp = _make_fix_input(dtype, shape, None, None)
    res_out = flag_gems.fix(inp)

    utils.gems_assert_equal(res_out, utils.to_reference(inp))
    assert res_out.dtype == dtype


@pytest.mark.fix
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.FP8_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("nan", [float("nan"), -1.5, 0.0, 2.5]),
        ("signed_zero", [-0.0, 0.0, -1.5, 1.5]),
        ("mixed", [float("nan"), -0.5, 0.5, -0.0]),
    ],
)
def test_fix_special_values(dtype, scenario, payload):
    # NaN propagates through trunc and -0.0 stays -0.0 for the negative
    # branch. The reference runs in fp32 for fp8 (no ATen fix kernel there).
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_out = torch.fix(inp.float().cpu()).to(dtype)
    res_out = flag_gems.fix(inp)

    utils.gems_assert_close(
        res_out.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.fix
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("inf", [float("inf"), float("-inf"), 0.0, -0.0]),
        ("mixed", [float("nan"), float("inf"), float("-inf"), -0.5, 0.5]),
    ],
)
def test_fix_infinite_values(dtype, scenario, payload):
    # +-inf propagate through trunc for the regular float dtypes (fp8 is
    # covered by the finite payload grid above).
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_out = torch.fix(inp.float().cpu()).to(dtype)
    res_out = flag_gems.fix(inp)

    utils.gems_assert_close(
        res_out.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.fix
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_fix_noncontiguous(dtype):
    # A sliced input is materialized before the flat-offset kernel runs; the
    # result is a dense tensor with the input's shape.
    inp = (
        utils.randint_in_range((8, 18), dtype).to(flag_gems.device) * 0
        + torch.arange(144, dtype=torch.int64, device=flag_gems.device).reshape(8, 18)
    )[::2, ::3].to(dtype)
    if dtype.is_floating_point:
        inp = inp.float() / 3
        inp = inp.to(dtype)
    ref_out = torch.fix(inp.cpu())

    res_out = flag_gems.fix(inp)

    assert res_out.is_contiguous()
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fix
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_fix_empty_and_zero_dim(dtype):
    # Empty and 0-dim tensors: nothing to truncate, shape is preserved.
    empty = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.fix(empty)
    assert res_out.shape == empty.shape

    if flag_gems.vendor_name == "ascend" and not dtype.is_floating_point:
        # See test_fix_range: the native reference cannot run for integers.
        pytest.skip("aclnnTrunc rejects integer inputs on Ascend")

    zero_dim = torch.tensor(
        -1.5 if dtype.is_floating_point else -2, dtype=dtype, device=flag_gems.device
    )
    res_out = flag_gems.fix(zero_dim)
    utils.gems_assert_equal(res_out, torch.fix(zero_dim.cpu()))
