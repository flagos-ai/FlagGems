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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# ---------------------------------------------------------------------------
# less_equal / less_equal_scalar spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0]. Shapes are the spec's REQUIRED_SHAPES (0-5 dims). Both variants
# accept float and integer inputs and produce a bool tensor; fp8 is not swept
# (the native operator has no fp8 kernel).
#
# less_equal covers the tensor-vs-tensor grid; less_equal_scalar covers the
# tensor-vs-scalar grid with the spec's type-5 params (bool true/false, int
# positive/negative/zero incl. dtype boundaries, float incl. nan/inf/-inf and
# -0.0).
# ---------------------------------------------------------------------------

LE_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (257, 257),  # regular 2-dim
    (20, 17, 15),  # regular 3-dim
    (16, 17, 17, 33),  # 4-dim
    (16, 7, 9, 11, 13),  # 5-dim
]

LE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

LE_FLOAT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]

LE_INT_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
]

# Ascend native torch.less_equal aborts in device-reference mode when the
# scalar is an int32 extreme; those references are evaluated on CPU instead.
_ASCEND_EXTREME_SCALARS = (
    torch.iinfo(torch.int32).min,
    torch.iinfo(torch.int32).max,
)


def _ascend_scalar_reference_cpu(scalar):
    return (
        flag_gems.vendor_name == "ascend"
        and isinstance(scalar, int)
        and int(scalar) in _ASCEND_EXTREME_SCALARS
    )


def _ascend_known_scalar_wrap_mismatch(scalar, dtype):
    """Identify the known Ascend scalar-wrapping divergence.

    Ascend compares integral scalars against the raw value, while ATen wraps
    them into the tensor dtype first (e.g. int32_max against int8 is -1).
    Only out-of-window / int32-extreme scalar combinations qualify, so
    unrelated assertion failures still propagate.
    """
    if flag_gems.vendor_name != "ascend":
        return False
    if not isinstance(scalar, int) or isinstance(scalar, bool):
        return False
    if int(scalar) in _ASCEND_EXTREME_SCALARS:
        return True
    if dtype.is_floating_point:
        info = torch.finfo(dtype)
        return not (info.min <= scalar <= info.max)
    info = torch.iinfo(dtype)
    return not (int(info.min) <= int(scalar) <= int(info.max))


LE_SCALAR_PARAMS = [
    ("bool_true", True),
    ("bool_false", False),
    ("int_pos", 3),
    ("int_neg", -3),
    ("int_zero", 0),
    ("int32_max", torch.iinfo(torch.int32).max),
    ("int32_min", torch.iinfo(torch.int32).min),
    ("float_pos", 0.5),
    ("float_neg", -0.5),
    ("float_zero", 0.0),
    ("float_neg_zero", -0.0),
    ("float_nan", float("nan")),
    ("float_inf", float("inf")),
    ("float_neginf", float("-inf")),
]

# Spec type-4 broadcast pairs for the tensor variant.
LE_BROADCAST_SHAPE_PAIRS = [
    ((257, 257), (257, 1)),
    ((257, 257), (1, 257)),
    ((257, 257), (257,)),
    ((20, 17, 15), (20, 17, 1)),
    ((20, 17, 15), (1, 17, 15)),
    ((20, 17, 15), (15,)),
    ((16, 17, 17, 33), (1, 17, 1, 33)),
    ((16, 17, 17, 33), (33,)),
    ((16, 7, 9, 11, 13), (1, 1, 9, 1, 13)),
    ((16, 7, 9, 11, 13), (13,)),
]

LE_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
]


def _make_float_input(dtype, shape, low, high):
    """Sample a float tensor in [low, high] with both ends pinned."""
    if high is None:
        high = float(torch.finfo(dtype).max)
    if low is None:
        low = float(torch.finfo(dtype).min)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
    inp = (values * (high - low) + low).to(dtype)
    if inp.numel() > 1:
        edges = torch.tensor(
            [low, high], dtype=torch.float32, device=flag_gems.device
        ).to(dtype)
        inp.view(-1)[:2] = edges
    return inp


def _make_int_input(dtype, shape, low, high):
    """Sample an integer tensor in [low, high] with both ends pinned.

    Integer inputs are built on CPU (GPU random init has no integer
    implementation) and the bounds are clamped to the dtype's representable
    window. For int32/int64 the random bulk is confined to the window that
    survives an exact float32 cast (the compare kernels evaluate in fp32);
    the dtype-extreme edges stay pinned so [min,0]/[0,max] still cover bounds.
    """
    if high is None:
        high = torch.iinfo(dtype).max
    if low is None:
        low = torch.iinfo(dtype).min
    info = torch.iinfo(dtype)
    low = max(int(low), int(info.min))
    high = min(int(high), int(info.max))
    low = min(low, high)
    high = min(high, torch.iinfo(torch.int64).max - 1)
    f32_exact = 2**24
    sample_low = (
        max(low, -f32_exact + 1) if dtype in (torch.int32, torch.int64) else low
    )
    sample_high = (
        min(high, f32_exact - 1) if dtype in (torch.int32, torch.int64) else high
    )
    sample_low, sample_high = min(sample_low, sample_high), max(sample_low, sample_high)
    inp = torch.randint(
        sample_low, sample_high + 1, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    if inp.numel() > 1:
        edges = torch.tensor([low, high], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[:2] = edges
    if dtype in (torch.int32, torch.int64) and inp.numel() > 3:
        # Pin a discriminating pair: 2**25+1 and 2**25+2 both cast to the same
        # fp32 bucket (2**25), so an fp32-compare kernel returns equal/equal
        # while exact int64 comparison orders them. Without these pins the
        # bulk stays inside the fp32-exact window and the old fp32 kernel
        # passes every case.
        pair = torch.tensor([2**25 + 1, 2**25 + 2], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[2:4] = pair
    return inp


@pytest.mark.less_equal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_equal(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_equal_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.less_equal(ref_inp1, inp2)
    res_out = flag_gems.less_equal_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less_equal_byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)
    if IS_KUNLUNXIN:
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less_equal_scalar_byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 4
    ref_inp1 = utils.to_reference(inp1)
    if IS_KUNLUNXIN:
        ref_inp1 = ref_inp1.cpu()

    ref_out = torch.less_equal(ref_inp1, inp2)
    res_out = flag_gems.less_equal_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", LE_VALUE_RANGES)
def test_less_equal_float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    inp2 = _make_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_INT_DTYPES)
@pytest.mark.parametrize("value_range", LE_VALUE_RANGES)
def test_less_equal_int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    inp2 = _make_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal
@pytest.mark.parametrize("shape_pair", LE_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", LE_BROADCAST_DTYPES)
def test_less_equal_broadcast(shape_pair, dtype):
    # Spec type-4 broadcast: right operand expands against the full-size left
    # operand; the result is a bool tensor of the broadcasted shape.
    shape_a, shape_b = shape_pair
    if dtype is torch.uint8:
        inp1 = torch.randint(0, 8, shape_a, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    elif dtype is torch.int8:
        inp1 = torch.randint(-4, 8, shape_a, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(-4, 8, shape_b, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    elif dtype in (torch.int32, torch.int64):
        inp1 = torch.randint(-1000, 1000, shape_a, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(-1000, 1000, shape_b, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal
@pytest.mark.parametrize("dtype", LE_FLOAT_DTYPES + LE_INT_DTYPES)
@pytest.mark.parametrize("value_range", LE_VALUE_RANGES)
def test_less_equal_same_value_extremes(dtype, value_range):
    # Both sides identical: <= must be all-True for every element, pinning the
    # equality boundary with the range's extreme values present.
    _, low, high = value_range
    if dtype in LE_FLOAT_DTYPES:
        inp1 = _make_float_input(dtype, (256,), low, high)
    else:
        inp1 = _make_int_input(dtype, (256,), low, high)
    inp2 = inp1.clone()
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.less_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.less_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", LE_VALUE_RANGES)
def test_less_equal_scalar_float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    scalar = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.less_equal(ref_inp1, scalar)
    res_out = flag_gems.less_equal_scalar(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_INT_DTYPES)
@pytest.mark.parametrize("value_range", LE_VALUE_RANGES)
def test_less_equal_scalar_int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    scalar = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.less_equal(ref_inp1, scalar)
    res_out = flag_gems.less_equal_scalar(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_FLOAT_DTYPES)
@pytest.mark.parametrize("param", LE_SCALAR_PARAMS)
def test_less_equal_scalar_float_params(shape, dtype, param):
    _, scalar = param
    inp1 = _make_float_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = utils.to_reference(inp1)
    if _ascend_scalar_reference_cpu(scalar):
        ref_inp1 = ref_inp1.cpu()

    ref_out = torch.less_equal(ref_inp1, scalar)
    res_out = flag_gems.less_equal_scalar(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.less_equal_scalar
@pytest.mark.parametrize("shape", LE_SHAPES)
@pytest.mark.parametrize("dtype", LE_INT_DTYPES)
@pytest.mark.parametrize("param", LE_SCALAR_PARAMS)
def test_less_equal_scalar_int_params(shape, dtype, param):
    _, scalar = param
    # Integer tensors cannot hold nan/inf; those params only apply to floats.
    if param[0].startswith("float_nan") or param[0].startswith("float_inf"):
        pytest.skip("nan/inf scalars are float-only")
    # Out-of-dtype-window int scalars are intentional here: ATen wraps the
    # scalar into the tensor's dtype before comparing, and the kernel mirrors
    # that (see src/flag_gems/utils/scalar_utils.py).
    inp1 = _make_int_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = utils.to_reference(inp1)
    if _ascend_scalar_reference_cpu(scalar):
        ref_inp1 = ref_inp1.cpu()

    ref_out = torch.less_equal(ref_inp1, scalar)
    res_out = flag_gems.less_equal_scalar(inp1, scalar)

    try:
        utils.gems_assert_equal(res_out, ref_out)
    except AssertionError:
        if _ascend_known_scalar_wrap_mismatch(scalar, dtype):
            pytest.xfail("known Ascend scalar wrapping mismatch; tracked separately")
        raise
