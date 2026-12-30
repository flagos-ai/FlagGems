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


@pytest.mark.flipud
@pytest.mark.parametrize(
    "shape",
    [(0,), (1,), (7,), (0, 3), (1, 4), (2, 3), (32, 64), (4, 3, 5), (2, 3, 4, 5)],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_flipud(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)
    original = utils.to_reference(inp.clone(), False)

    expected = torch.flipud(ref_inp)
    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)
    utils.gems_assert_equal(inp, original)
    assert result.shape == inp.shape
    assert result.stride() == expected.stride()
    if inp.numel() > 0:
        assert result.data_ptr() != inp.data_ptr()


@pytest.mark.flipud
@pytest.mark.parametrize(
    ("dtype", "high"),
    [(torch.int32, 17), (torch.int64, 17), (torch.bool, 2)],
)
def test_accuracy_flipud_non_float(dtype, high):
    inp = torch.randint(0, high, (7, 11), dtype=dtype, device=flag_gems.device)
    expected = torch.flipud(utils.to_reference(inp, False))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)


def _make_flipud_low_precision_input(shape, dtype):
    # randn only supports float dtypes, so build in fp32 and cast down.
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return x.to(dtype)


@pytest.mark.flipud
@pytest.mark.parametrize("shape", [(2, 3), (32, 64), (4, 3, 5)])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_accuracy_flipud_low_precision(shape, dtype):
    inp = _make_flipud_low_precision_input(shape, dtype)
    # CPU flip is not implemented for fp8; flipping only reorders elements, so
    # the reference computed after an upcast is exactly equivalent.
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    expected = torch.flipud(utils.to_reference(inp, False).to(ref_dtype))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result.to(ref_dtype), expected)
    assert result.shape == inp.shape


@pytest.mark.flipud
@pytest.mark.skipif(
    flag_gems.vendor_name == "kunlunxin",
    reason="complex tensors are not supported on Kunlunxin XPU",
)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_accuracy_flipud_complex(dtype):
    inp = torch.randn((3, 5), dtype=dtype, device=flag_gems.device).T
    # CPU flip is not implemented for complex32; flip only reorders elements, so
    # the reference computed after an upcast is exactly equivalent.
    ref_dtype = torch.complex64 if dtype == torch.complex32 else dtype
    expected = torch.flipud(utils.to_reference(inp, False).to(ref_dtype))

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result.to(ref_dtype), expected)
    assert result.stride() == expected.stride()


@pytest.mark.flipud
def test_accuracy_flipud_autograd():
    inp = torch.randn((3, 5), device=flag_gems.device, requires_grad=True)
    weight = torch.arange(15, device=flag_gems.device).reshape(3, 5)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_weight = utils.to_reference(weight, False)

    (torch.flipud(ref_inp) * ref_weight).sum().backward()
    (flag_gems.flipud(inp) * weight).sum().backward()

    utils.gems_assert_equal(inp.grad, ref_inp.grad)


def _make_transposed(dtype):
    return torch.randn((5, 7), dtype=dtype, device=flag_gems.device).T


def _make_sliced(dtype):
    return torch.randn((12, 18), dtype=dtype, device=flag_gems.device)[::2, ::3]


def _make_expanded(dtype):
    return torch.randn((1, 9), dtype=dtype, device=flag_gems.device).expand(6, 9)


def _make_channels_last(dtype):
    return torch.randn((2, 3, 4, 5), dtype=dtype, device=flag_gems.device).to(
        memory_format=torch.channels_last
    )


@pytest.mark.flipud
@pytest.mark.parametrize(
    "make_input", [_make_transposed, _make_sliced, _make_expanded, _make_channels_last]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_flipud_noncontiguous(make_input, dtype):
    if make_input is _make_channels_last and flag_gems.vendor_name == "ascend":
        pytest.skip("channels_last memory format is not supported on NPU")
    inp = make_input(dtype)
    ref_inp = utils.to_reference(inp, False)
    expected = torch.flipud(ref_inp)

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result, expected)
    assert result.stride() == expected.stride()


@pytest.mark.flipud
def test_flipud_rejects_zero_dimensional_input():
    inp = torch.empty((), device=flag_gems.device)
    with pytest.raises(RuntimeError, match="Input must be >= 1-d"):
        torch.flipud(inp)


# ---------------------------------------------------------------------------
# flipud spec grid
#
# flipud requires >= 1 dim ("Input must be >= 1-d"), so the spec shape list
# keeps the >= 1-d entries of the operator-test grid plus an empty 1-d shape.
# An up-down flip only reorders elements, so every value range is valid for
# every dtype.
# ---------------------------------------------------------------------------

FLIPUD_SPEC_SHAPES = [
    (256,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
    (0,),  # 1-d empty
]

FLIPUD_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

FLIPUD_SPEC_DTYPES = (
    [
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.int64,
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ]
    + utils.FP8_DTYPES
    + [torch.bool]
)


def _make_flipud_input(dtype, shape, low, high):
    """Sample a flipud operand in [low, high] with both ends pinned."""
    if dtype is torch.bool:
        return torch.randint(0, 2, shape, dtype=torch.bool, device="cpu").to(
            flag_gems.device
        )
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


def _flipud_ref(inp, dtype):
    """flipud reference: CPU flip is not implemented for fp8, and flipping
    only reorders elements, so the reference computed after an upcast is
    exactly equivalent."""
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    return torch.flipud(utils.to_reference(inp, False).to(ref_dtype)), ref_dtype


@pytest.mark.flipud
@pytest.mark.parametrize("shape", FLIPUD_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FLIPUD_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FLIPUD_VALUE_RANGES)
def test_accuracy_flipud_range(shape, dtype, value_range):
    # Up-down flip over the five spec value ranges; a flip only reorders
    # elements, so every range is inside the valid domain.
    _, low, high = value_range
    inp = _make_flipud_input(dtype, shape, low, high)
    expected, ref_dtype = _flipud_ref(inp, dtype)

    result = flag_gems.flipud(inp)

    assert result.shape == inp.shape
    utils.gems_assert_equal(result.to(ref_dtype), expected)


@pytest.mark.flipud
@pytest.mark.parametrize("shape", FLIPUD_SPEC_SHAPES[:3])
@pytest.mark.parametrize("dtype", FLIPUD_SPEC_DTYPES)
def test_accuracy_flipud_identity_layout(shape, dtype):
    # A flip preserves shape and never aliases the input buffer.
    inp = _make_flipud_input(dtype, shape, -1.0, 1.0)
    original = utils.to_reference(inp)

    result = flag_gems.flipud(inp)

    assert result.shape == inp.shape
    if inp.numel() > 0:
        assert result.data_ptr() != inp.data_ptr()
    utils.gems_assert_equal(inp, original)


def _make_flipud_sliced_int(dtype):
    base = utils.randint_in_range((12, 18), dtype).to(flag_gems.device)
    return base[::2, ::3]


def _make_flipud_expanded_int(dtype):
    base = utils.randint_in_range((1, 9), dtype).to(flag_gems.device)
    return base.expand(6, 9)


@pytest.mark.flipud
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize(
    "make_input", [_make_flipud_sliced_int, _make_flipud_expanded_int]
)
def test_accuracy_flipud_range_noncontiguous(make_input, dtype):
    # Sliced / expanded views flip to the same dense result.
    inp = make_input(dtype)
    expected, ref_dtype = _flipud_ref(inp, dtype)

    result = flag_gems.flipud(inp)

    utils.gems_assert_equal(result.to(ref_dtype), expected)
    assert result.stride() == expected.stride()
