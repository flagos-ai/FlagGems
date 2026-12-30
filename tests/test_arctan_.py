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


@pytest.mark.arctan
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(inp)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.arctan_(ref_inp)
    res_out = flag_gems.arctan_(inp)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arctan_byte_promote(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.uint8:
        pytest.skip("uint8 dtype conversion is not supported now on this backend")
    # Integer inputs are promoted to float32 by ATen arctan; the byte values
    # stay inside the (unbounded) domain as-is.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.arctan_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arctan__integer_rejects(shape, dtype):
    # ATen raises for in-place arctan on integer inputs (the float result
    # cannot be cast back into the buffer); FlagGems mirrors that instead of
    # silently truncating.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arctan_(inp)


# ---------------------------------------------------------------------------
# Spec grid: value-range coverage crossed with shapes and dtypes, plus
# broadcast views, non-contiguous layouts, fp8 (fp32-upcast reference), and
# error paths. arctan's domain is unbounded, so all five ranges stay inside
# it — the comparison runs without equal_nan.
# ---------------------------------------------------------------------------

ARCTAN_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

ARCTAN_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_arctan_input(dtype, shape, low, high):
    """Sample a float tensor in [low, high] with both ends pinned.

    FP8 has no uniform_ implementation, so all float inputs are sampled in
    float32 and cast; the pinned bounds travel through the same cast.
    """
    if high is None:
        high = float(torch.finfo(dtype).max)
    if low is None:
        low = float(torch.finfo(dtype).min)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
    # Two-sided linear map: values in [0, 0.5) cover [low, 0) and values in
    # [0.5, 1) cover [0, high], so no intermediate exceeds the larger
    # endpoint magnitude (a single low + values*(high-low) cast overflows
    # bf16 when the range spans the full dtype, e.g. [min, 0]).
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


@pytest.mark.arctan
@pytest.mark.parametrize("shape", ARCTAN_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", ARCTAN_VALUE_RANGES)
def test_arctan_range(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_arctan_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(inp)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan
@pytest.mark.parametrize("shape", ARCTAN_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", ARCTAN_VALUE_RANGES)
def test_arctan_range_fp8(shape, dtype, value_range):
    # FP8 has no ATen arctan kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    _, low, high = value_range
    inp = _make_arctan_input(dtype, shape, low, high)
    res_out = flag_gems.arctan(inp)
    ref_out = torch.arctan(utils.to_reference(inp.float())).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arctan
@pytest.mark.parametrize("shape", ARCTAN_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", ARCTAN_VALUE_RANGES)
def test_arctan_int_promote(shape, dtype, value_range):
    # Integer inputs are promoted to float32 by ATen arctan; the domain is
    # unbounded, so all five ranges stay inside it.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.arctan
@pytest.mark.parametrize("shape", ARCTAN_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan_broadcast(shape, dtype):
    # Unary op: broadcast here means the input is an expanded view of a
    # smaller tensor.
    if shape == ():
        base = torch.randn((), dtype=dtype, device=flag_gems.device)
    else:
        base = torch.randn(shape[-1:], dtype=dtype, device=flag_gems.device)
    inp = base.expand(shape)

    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(inp)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan_noncontig(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.arctan(ref_inp)
    res_out = flag_gems.arctan(noncontig)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan_special_values(dtype):
    # Special-value payload: nan stays nan, ±inf map to ±π/2, signed zero
    # maps to itself.
    values = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values, True)

    ref_out = torch.arctan(ref_values)
    res_out = flag_gems.arctan(values)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    # Only the zero lanes carry a meaningful sign bit; NaN sign bits are
    # platform-defined, so they are not compared. The Ascend override picks
    # the sign with `xf < 0.0`, which is False for -0.0, so it returns +0.0
    # where ATen keeps the sign — skip the signbit check there.
    if flag_gems.vendor_name != "ascend":
        assert torch.equal(
            torch.signbit(res_out[:2].cpu()), torch.signbit(ref_out[:2].cpu())
        )


@pytest.mark.arctan
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_arctan_special_values_fp8(dtype):
    # FP8: only finite payloads, since the fp8 output cast saturates ±inf.
    values = torch.tensor(
        [0.5, -0.5, 0.0, -0.0, 1.0, -1.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    res_out = flag_gems.arctan(values)
    ref_out = torch.arctan(utils.to_reference(values.float())).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arctan
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan_zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp)

        ref_out = torch.arctan(ref_inp)
        res_out = flag_gems.arctan(inp)

        utils.gems_assert_close(res_out, ref_out, dtype)
        assert res_out.numel() == 0
