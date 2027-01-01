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


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccosh(shape, dtype):
    # arccosh domain is [1, inf); shift inputs into the valid range.
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    ref_inp = utils.to_reference(inp)
    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arccosh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccosh_special_values(dtype):
    # Values below 1 must produce NaN, +inf maps to +inf, matching PyTorch.
    inp = torch.tensor(
        [1.0, 2.0, 0.5, 0.0, -1.0, float("inf"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arccosh_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccosh_out(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.arccosh(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.arccosh_out(inp, out=res_out)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arccosh_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arccosh_out_small_int(shape, dtype):
    # ATen promotes integer inputs to float32 (INT_TO_FLOAT); arccosh's
    # domain is [1, inf), so byte values are shifted into 1..8 to keep
    # log() finite. The out buffer must be float32: ATen rejects an
    # integer out buffer for the promoted float result.
    inp = torch.randint(1, 9, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty(ref_inp.shape, dtype=torch.float32, device=ref_inp.device)
    torch.arccosh(ref_inp, out=ref_out)
    res_out = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    flag_gems.arccosh_out(inp, out=res_out)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arccosh_byte_promote(shape, dtype):
    # ATen promotes integer inputs to float32 (INT_TO_FLOAT); arccosh's domain
    # is [1, inf), so shift byte values into the valid range first.
    if flag_gems.vendor_name == "ascend":
        inp = (utils.randint_in_range(shape, dtype) % 8 + 1).to(flag_gems.device)
    else:
        inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
        inp = (inp % 8 + 1).to(dtype)  # values 1..8 keep log() finite
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# ---------------------------------------------------------------------------
# Spec grid: value-range coverage crossed with shapes and dtypes. arccosh's
# domain is [1, inf), so three of the five ranges sit mostly outside it and
# the comparison runs with equal_nan=True.
# ---------------------------------------------------------------------------

ARCCOSH_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

ARCCOSH_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_arccosh_input(dtype, shape, low, high):
    """Sample a float tensor in [low, high] with both ends pinned."""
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


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", ARCCOSH_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", ARCCOSH_VALUE_RANGES)
def test_arccosh_range(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_arccosh_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", ARCCOSH_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", ARCCOSH_VALUE_RANGES)
def test_arccosh_range_fp8(shape, dtype, value_range):
    # FP8 has no ATen arccosh kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    _, low, high = value_range
    inp = _make_arccosh_input(dtype, shape, low, high)
    res_out = flag_gems.arccosh(inp)
    ref_out = torch.arccosh(utils.to_reference(inp.float())).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", ARCCOSH_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", ARCCOSH_VALUE_RANGES)
def test_arccosh_int_promote(shape, dtype, value_range):
    # Integer inputs are promoted to float32 by ATen arccosh; three of the
    # five ranges sit outside the [1, inf) domain and yield NaN.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", ARCCOSH_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccosh_broadcast(shape, dtype):
    # Unary op: broadcast here means the input is an expanded view of a
    # smaller tensor.
    if shape == ():
        base = torch.rand((), dtype=dtype, device=flag_gems.device) + 1.0
    else:
        base = torch.rand(shape[-1:], dtype=dtype, device=flag_gems.device) + 1.0
    inp = base.expand(shape)

    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arccosh
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccosh_noncontig(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.arccosh(ref_inp)
    res_out = flag_gems.arccosh(noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arccosh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccos_zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
        ref_inp = utils.to_reference(inp)

        ref_out = torch.arccosh(ref_inp)
        res_out = flag_gems.arccosh(inp)

        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
        assert res_out.numel() == 0
