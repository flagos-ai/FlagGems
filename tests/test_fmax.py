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

FMAX_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES


def _make_fmax_input(shape, dtype):
    # randn only supports float dtypes, so build in fp32 and cast down.
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return x.to(dtype)


@pytest.mark.fmax
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    # ATen fmax is not implemented for fp8; the reference computed after an
    # upcast is exactly equivalent (fmax is an elementwise selection).
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


@pytest.mark.fmax
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax_with_nan(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    # Inject NaN values into both inputs at different positions. NaN injection
    # happens on an fp32 view so it also covers fp8 inputs.
    nan_mask1 = torch.rand(shape, device=flag_gems.device) < 0.2
    nan_mask2 = torch.rand(shape, device=flag_gems.device) < 0.2
    inp1 = torch.where(nan_mask1, float("nan"), inp1.float()).to(dtype)
    inp2 = torch.where(nan_mask2, float("nan"), inp2.float()).to(dtype)
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out, equal_nan=True)


@pytest.mark.fmax_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax_out(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.empty_like(ref_inp1)
    torch.fmax(ref_inp1, ref_inp2, out=ref_out)
    res_out = torch.empty_like(inp1)
    flag_gems.fmax_out(inp1, inp2, out=res_out)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


# ---------------------------------------------------------------------------
# fmax / fmax_out spec grid
#
# fmax returns the element-wise maximum ignoring NaNs: all five spec value
# ranges are inside the valid domain for every dtype, and a NaN in either
# operand yields the other operand.  fp8 has no ATen fmax kernel, so the
# reference runs through float32 (the max selection is exact in fp32).
# ---------------------------------------------------------------------------

FMAX_SPEC_SHAPES = utils.POINTWISE_SHAPES

FMAX_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

FMAX_SPEC_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
] + utils.FP8_DTYPES


def _make_fmax_spec_input(dtype, shape, low, high):
    """Sample an fmax operand in [low, high] with both ends pinned."""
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


def _fmax_ref_dtype(dtype):
    # ATen fmax is not implemented for fp8; the reference computed after an
    # upcast is exactly equivalent (fmax is an elementwise selection).
    return torch.float32 if dtype in utils.FP8_DTYPES else dtype


@pytest.mark.fmax
@pytest.mark.parametrize("shape", FMAX_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FMAX_VALUE_RANGES)
def test_fmax_range(shape, dtype, value_range):
    # Element-wise maximum over the five spec value ranges.
    _, low, high = value_range
    inp1 = _make_fmax_spec_input(dtype, shape, low, high)
    inp2 = _make_fmax_spec_input(dtype, shape, low, high)
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


# Spec type-4 broadcast pairs: 1-dim and multi-dim right operands against
# full-size left operands over the spec shapes.
FMAX_BROADCAST_SHAPE_PAIRS = [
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

FMAX_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
] + utils.FP8_DTYPES


@pytest.mark.fmax
@pytest.mark.parametrize("shape_pair", FMAX_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", FMAX_BROADCAST_DTYPES)
def test_fmax_broadcast(shape_pair, dtype):
    # The right operand broadcasts against the full-size left operand.
    shape_a, shape_b = shape_pair
    inp1 = _make_fmax_spec_input(dtype, shape_a, -1.0, 1.0)
    inp2 = _make_fmax_spec_input(dtype, shape_b, -1.0, 1.0)
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    assert res_out.shape == shape_a
    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


@pytest.mark.fmax
@pytest.mark.parametrize("shape", FMAX_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_SPEC_DTYPES)
def test_fmax_nan_injection_grid(shape, dtype):
    # NaN in either operand yields the other operand; NaN in both stays NaN.
    inp1 = _make_fmax_spec_input(dtype, shape, -1.0, 1.0)
    inp2 = _make_fmax_spec_input(dtype, shape, -1.0, 1.0)
    # Inject NaN on an fp32 view so it also covers fp8 inputs.
    nan_mask1 = torch.rand(shape, device=flag_gems.device) < 0.2
    nan_mask2 = torch.rand(shape, device=flag_gems.device) < 0.2
    inp1 = torch.where(nan_mask1, float("nan"), inp1.float()).to(dtype)
    inp2 = torch.where(nan_mask2, float("nan"), inp2.float()).to(dtype)
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out, equal_nan=True)


@pytest.mark.fmax
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.FP8_DTYPES)
@pytest.mark.parametrize(
    "payload_a,payload_b",
    [
        ([float("nan"), 1.0, 0.0], [1.0, float("nan"), float("nan")]),
        ([-0.0, 0.0, 1.0], [0.0, -0.0, -1.0]),
    ],
)
def test_fmax_special_values(dtype, payload_a, payload_b):
    # fmax(NaN, x) = x and fmax(x, NaN) = x; -0.0 vs 0.0 compares equal so
    # the returned zero's sign matches the CUDA ATen behavior. fp8 payload
    # values stay finite (the kernel's fp8 output cast saturates +-inf to
    # the dtype max, which has no ATen counterpart to compare against).
    inp1 = torch.tensor(payload_a, dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    inp2 = torch.tensor(payload_b, dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out, equal_nan=True)


@pytest.mark.fmax_out
@pytest.mark.parametrize("shape", FMAX_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FMAX_VALUE_RANGES)
def test_fmax_out_range(shape, dtype, value_range):
    # The out variant writes the same result into a caller-provided tensor.
    _, low, high = value_range
    inp1 = _make_fmax_spec_input(dtype, shape, low, high)
    inp2 = _make_fmax_spec_input(dtype, shape, low, high)
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.empty_like(ref_inp1)
    torch.fmax(ref_inp1, ref_inp2, out=ref_out)
    res_out = torch.empty_like(inp1)
    flag_gems.fmax_out(inp1, inp2, out=res_out)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


@pytest.mark.fmax_out
@pytest.mark.parametrize("shape_pair", FMAX_BROADCAST_SHAPE_PAIRS[:6])
@pytest.mark.parametrize("dtype", FMAX_BROADCAST_DTYPES)
def test_fmax_out_broadcast(shape_pair, dtype):
    # The out tensor is the broadcasted shape; the operands keep theirs.
    shape_a, shape_b = shape_pair
    inp1 = _make_fmax_spec_input(dtype, shape_a, -1.0, 1.0)
    inp2 = _make_fmax_spec_input(dtype, shape_b, -1.0, 1.0)
    ref_dtype = _fmax_ref_dtype(dtype)
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.empty(shape_a, dtype=ref_dtype, device=ref_inp1.device)
    torch.fmax(ref_inp1, ref_inp2, out=ref_out)
    res_out = torch.empty(shape_a, dtype=dtype, device=flag_gems.device)
    flag_gems.fmax_out(inp1, inp2, out=res_out)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


@pytest.mark.fmax_out
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fmax_out_strided(dtype):
    # A strided out tensor is filled elementwise through its strides.
    inp1 = torch.randn(4, 5, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(4, 5, dtype=dtype, device=flag_gems.device)
    out = torch.empty(8, 5, dtype=dtype, device=flag_gems.device)[::2]

    flag_gems.fmax_out(inp1, inp2, out=out)

    ref_out = torch.fmax(inp1.cpu(), inp2.cpu())
    utils.gems_assert_equal(out.cpu(), ref_out)


@pytest.mark.fmax
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_fmax_empty_and_zero_dim(dtype):
    # Empty and 0-dim tensors: nothing to compare, shape is preserved.
    empty1 = torch.empty(0, dtype=dtype, device=flag_gems.device)
    empty2 = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.fmax(empty1, empty2)
    assert res_out.shape == empty1.shape

    zero_dim1 = torch.tensor(
        -1.5 if dtype.is_floating_point else -2, dtype=dtype, device=flag_gems.device
    )
    zero_dim2 = torch.tensor(
        0.5 if dtype.is_floating_point else 1, dtype=dtype, device=flag_gems.device
    )
    res_out = flag_gems.fmax(zero_dim1, zero_dim2)
    utils.gems_assert_equal(res_out, torch.fmax(zero_dim1.cpu(), zero_dim2.cpu()))
