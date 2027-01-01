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


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfinv(shape, dtype):
    # erfinv input must be in range (-1, 1)
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfinv_(shape, dtype):
    # erfinv_ input must be in range (-1, 1)
    torch.manual_seed(0)
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.erfinv_()
    res_out = flag_gems.erfinv_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_erfinv_low_precision(shape, dtype):
    # Native erfinv promotes integer inputs to float32; fp8 is not implemented
    # natively on CUDA ("erfinv_cuda"), so the reference runs through float32
    # there. The input range stays inside (-1, 1).
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp = (
                torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device) / 100
            )
        else:
            inp = (
                torch.randint(-99, 100, shape, dtype=dtype, device=flag_gems.device)
                / 100
            )
    else:
        # Keep |x| <= 0.9: fp8 rounding of values near 0.99 can land exactly on
        # +/-1.0, where erfinv is +/-inf and the fp8 cast is NaN.
        inp = (
            torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            .uniform_(-0.9, 0.9)
            .to(dtype)
        )

    ref_inp = utils.to_reference(inp.float())
    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    # Gems keeps the input dtype for fp8 (integer inputs are promoted to
    # float32 by the INT_TO_FLOAT promotion). Quantize the float32 reference
    # to the same fp8 dtype so both sides carry identical output rounding.
    if dtype in utils.BYTE_DTYPES:
        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        assert res_out.dtype == dtype
        utils.gems_assert_close(
            res_out.float(), ref_out.to(dtype).float(), torch.float32
        )


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_erfinv__fp8(shape, dtype):
    # In-place erfinv keeps the self tensor's dtype. Native erfinv_ is not
    # implemented for fp8 on CUDA; FlagGems supports it, so the reference runs
    # through float32 and casts back.
    torch.manual_seed(0)
    # |x| <= 0.9 so fp8 rounding cannot land on +/-1.0 (erfinv is inf there).
    inp = (
        torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
        .uniform_(-0.9, 0.9)
        .to(dtype)
    )

    ref_inp = utils.to_reference(inp.float())
    ref_out = torch.erfinv(ref_inp).to(dtype)
    res_out = flag_gems.erfinv_(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)


# ---------------------------------------------------------------------------
# erfinv / erfinv_ spec grid
#
# erfinv is defined on (-1, 1); the spec's [0, max] and [min, 0] ranges clamp into
# the domain as [0, 1] and [-1, 0].  Integer inputs promote to float32 exactly
# like ATen, and fp8 keeps |x| <= 0.9 so the fp8 rounding cannot land on +-1.0
# (where erfinv is +-inf and the fp8 cast is NaN).
# ---------------------------------------------------------------------------

ERFINV_SPEC_SHAPES = utils.POINTWISE_SHAPES

ERFINV_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # clamps to [0, 1] inside erfinv's domain
    ("[min,0]", None, 0.0),  # clamps to [-1, 0]
]


def _make_erfinv_spec_input(dtype, shape, low, high):
    """Sample an erfinv operand clamped into (-1, 1) with both ends pinned."""
    if high is None:
        high = 1.0
    if low is None:
        low = -1.0
    low = max(low, -1.0)
    high = min(high, 1.0)
    if dtype in utils.FP8_DTYPES:
        # fp8 rounding of values near 0.99 can land exactly on +-1.0, where
        # erfinv is +-inf and the fp8 cast is NaN; stay at most 0.9.
        low = max(low, -0.9)
        high = min(high, 0.9)
        return (
            torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            .uniform_(low, high)
            .to(dtype)
        )
    if dtype.is_floating_point:
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            low, high
        )
    # Integer inputs are promoted to float32 by erfinv, exactly as ATen. A
    # degenerate range (low == high, e.g. uint8 clamped to [0, 0]) is a full
    # tensor of that single value.
    if dtype is torch.uint8:
        low, high = max(int(low), 0), min(int(high), 0xFF)
    elif dtype is torch.int8:
        low, high = max(int(low), -0x80), min(int(high), 0x7F)
    low_i, high_i = int(low), int(high)
    if low_i >= high_i:
        return torch.full(shape, low_i, dtype=dtype, device="cpu").to(flag_gems.device)
    return utils.randint_in_range(shape, dtype, low_i, high_i).to(flag_gems.device)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", ERFINV_VALUE_RANGES)
def test_erfinv_range(shape, dtype, value_range):
    # Out-of-place erfinv over the spec value ranges clamped to the domain.
    _, low, high = value_range
    inp = _make_erfinv_spec_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("value_range", ERFINV_VALUE_RANGES)
def test_erfinv_int_promotion_range(shape, dtype, value_range):
    # Integer inputs are promoted to float32 by erfinv, exactly as ATen.
    _, low, high = value_range
    inp = _make_erfinv_spec_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", ERFINV_VALUE_RANGES)
def test_erfinv_fp8_range(shape, dtype, value_range):
    # fp8 erfinv keeps the input dtype; the reference is the float32 upcast
    # of the fp8 input, compared at fp8 resolution.
    _, low, high = value_range
    inp = _make_erfinv_spec_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp.float())
    ref_out = torch.erfinv(ref_inp)

    res_out = flag_gems.erfinv(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.to(dtype).float(), torch.float32)


@pytest.mark.erfinv
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("boundary", [1.0, -1.0, 0.0]),
        ("nan_inf", [float("nan"), float("inf"), float("-inf")]),
        ("mixed", [float("nan"), 1.0, 0.5, -1.0, float("inf")]),
    ],
)
def test_erfinv_special_values(dtype, scenario, payload):
    # erfinv(+1) = +inf, erfinv(-1) = -inf, out-of-domain |x| > 1 yields NaN,
    # NaN propagates.  Both sides compare with equal_nan=True.
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", ERFINV_VALUE_RANGES)
def test_erfinv__range(shape, dtype, value_range):
    # In-place erfinv over the spec value ranges clamped to the domain; the
    # self tensor is mutated and returned.
    _, low, high = value_range
    inp = _make_erfinv_spec_input(dtype, shape, low, high)
    snapshot = inp.float().cpu().clone()

    res_out = flag_gems.erfinv_(inp)

    assert res_out is inp
    assert res_out.dtype == dtype
    ref_out = torch.erfinv(snapshot).to(dtype)
    utils.gems_assert_close(
        inp.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", ERFINV_VALUE_RANGES)
def test_erfinv__fp8_range(shape, dtype, value_range):
    # In-place fp8 erfinv: the reference is the float32 upcast, quantized back
    # to the fp8 dtype so both sides carry identical output rounding.
    _, low, high = value_range
    inp = _make_erfinv_spec_input(dtype, shape, low, high)
    snapshot = inp.float().cpu().clone()

    res_out = flag_gems.erfinv_(inp)

    assert res_out.dtype == dtype
    ref_out = torch.erfinv(snapshot).to(dtype)
    utils.gems_assert_close(inp.float().cpu(), ref_out.float().cpu(), torch.float32)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", ERFINV_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfinv_boundary_values(shape, dtype):
    # Exactly +-1.0 in every float dtype: erfinv is +-inf there (matches ATen);
    # 0.0 is the only zero of the domain.
    inp = torch.tensor([-1.0, 0.0, 1.0], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Inputs of the tail (0.9975 <= |x| < 1), for the types in which they exist: float32, and float16
# from 1 - 2 ** -11 up. bfloat16 has none below 1.
ERFINV__TAIL_INPUTS = {
    torch.float32: (0.99999, -0.999, 0.9985),
    torch.float16: (0.99951171875, -0.999755859375, 0.9998779296875),
}


@pytest.mark.erfinv_
@pytest.mark.parametrize(
    "dtype", [d for d in utils.FLOAT_DTYPES if d in ERFINV__TAIL_INPUTS]
)
@pytest.mark.parametrize("outside", [2.0, -1.5, float("nan")])
def test_erfinv__tail_input_beside_input_outside_domain(dtype, outside):
    # An input outside [-1, 1] changes its own element only. The Ascend kernel evaluates the
    # polynomial of the tail per block, so inputs of the tail and inputs outside the domain are
    # put beside each other at every offset of a block: 2 ** 13 + 5 elements, an input of the
    # tail every 37 and one outside the domain every 53 (the two strides share no divisor),
    # with +-1 at the ends.
    torch.manual_seed(0)
    host = torch.empty(2**13 + 5, dtype=torch.float32).uniform_(-0.9, 0.9)
    host[1::37], host[19::37], host[30::37] = ERFINV__TAIL_INPUTS[dtype]
    host[5::53] = outside
    host[0], host[-1] = 1.0, -1.0
    inp = host.to(dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_inp.erfinv_()
    res_out = flag_gems.erfinv_(inp)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_inp, dtype, equal_nan=True)


@pytest.mark.erfinv_
@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            [-1.5, -1.0, -0.9980577, -0.5, 0.0, 0.5, 0.99999, 1.0, 2.0],
            id="inputs-outside-the-domain-beside-the-tail",
        ),
        pytest.param([-0.9980577, 0.99999], id="the-tail-alone"),
        pytest.param([0.25, 2.0, -0.75, float("nan")], id="no-input-of-the-tail"),
    ],
)
def test_erfinv__row_with_inputs_outside_domain(row):
    # The two rows of #13146 and one without an input of the tail: +-1 give +-inf, the inputs
    # outside the domain NaN, and the other elements do not depend on their neighbours.
    inp = torch.tensor(row, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_inp.erfinv_()
    res_out = flag_gems.erfinv_(inp)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_inp, torch.float32, equal_nan=True)


@pytest.mark.erfinv_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("view", ["storage[:, 1, :]", "storage[::2]"])
def test_erfinv__view(dtype, view):
    # A tensor that is not contiguous is updated like any other, and nothing outside it changes:
    # the Ascend kernel walks one row, which of such a tensor is not the tensor itself.
    torch.manual_seed(0)
    base = torch.empty(16, dtype=torch.float32).uniform_(-0.9, 0.9).reshape(2, 2, 4)
    storage = base.to(dtype).to(flag_gems.device)
    if view == "storage[:, 1, :]":
        inp = storage[:, 1, :]
        inside = torch.zeros(2, 2, 4, dtype=torch.bool)
        inside[:, 1, :] = True
    else:
        inp = storage.reshape(-1)[::2]
        inside = torch.zeros(16, dtype=torch.bool)
        inside[::2] = True
        inside = inside.reshape(2, 2, 4)
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp.clone())

    ref_inp.erfinv_()
    res_out = flag_gems.erfinv_(inp)

    assert res_out is inp
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert torch.equal(storage.cpu()[~inside], base.to(dtype)[~inside])
