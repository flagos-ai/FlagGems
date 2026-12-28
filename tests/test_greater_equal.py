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

# ---------------------------------------------------------------------------
# greater_equal_ spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0]. Shapes are the spec's REQUIRED_SHAPES (0-5 dims). greater_equal_
# accepts float and integer inputs and produces a bool tensor, so the dtype
# sweep is float (fp16/bf16/fp32) plus int8/uint8 and int32/int64. fp8 is not
# covered: the kernel rejects it explicitly (see
# src/flag_gems/ops/greater_equal.py).
#
# Scalar params cover the spec's type-5 grid: bool true/false, int
# (positive/negative/zero, incl. dtype-boundary values), and float
# (positive/negative/0.0/-0.0, incl. nan/inf/-inf).
# ---------------------------------------------------------------------------

GE_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (257, 257),  # regular 2-dim
    (20, 17, 15),  # regular 3-dim
    (16, 17, 17, 33),  # 4-dim
    (16, 7, 9, 11, 13),  # 5-dim
]

GE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

GE_FLOAT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]

GE_INT_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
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
    window (uint8 cannot hold -1, so [-1,0] degenerates to [0,0]; int64's
    exclusive upper bound must stay inside torch.randint's signed window).

    For int32/int64 the random bulk is additionally confined to the window
    that survives an exact float32 cast (the compare kernels evaluate in
    fp32): values beyond 2**24 would round into buckets and make the
    element-wise comparison order-dependent. The dtype-extreme edges stay
    pinned, so the [min,0]/[0,max] ranges are still covered at their bounds.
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
        # Pin the true range edges (not the sampling window) so dtype extremes
        # travel through the kernel.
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


# Spec type-5 scalar params: bool, int (positive/negative/zero/boundary) and
# float (positive/negative/0.0/-0.0/boundary, incl. nan/inf).
GE_SCALAR_PARAMS = [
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


@pytest.mark.greater_equal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_greater_equal(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.greater_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.greater_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_greater_equal_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.greater_equal(ref_inp1, inp2)
    res_out = flag_gems.greater_equal_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_greater_equal_scalar_byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 4
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.greater_equal(ref_inp1, inp2)
    res_out = flag_gems.greater_equal_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_greater_equal_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.greater_equal_(ref_inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_greater_equal__byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.greater_equal_(ref_inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_greater_equal__byte_scalar(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 4
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_greater_equal_scalar_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(inp2)
    res_out = flag_gems.greater_equal_scalar_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_greater_equal_scalar__byte(shape, dtype):
    # In-place compare with an integral tensor keeps the tensor dtype.
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 4
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(inp2)
    res_out = flag_gems.greater_equal_scalar_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", GE_VALUE_RANGES)
def test_greater_equal__float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    inp2 = _make_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.greater_equal_(ref_inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_INT_DTYPES)
@pytest.mark.parametrize("value_range", GE_VALUE_RANGES)
def test_greater_equal__int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    inp2 = _make_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.greater_equal_(ref_inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_FLOAT_DTYPES)
@pytest.mark.parametrize("param", GE_SCALAR_PARAMS)
def test_greater_equal__float_scalar_params(shape, dtype, param):
    _, scalar = param
    inp1 = _make_float_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(scalar)
    res_out = flag_gems.greater_equal_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_INT_DTYPES)
@pytest.mark.parametrize("param", GE_SCALAR_PARAMS)
def test_greater_equal__int_scalar_params(shape, dtype, param):
    _, scalar = param
    # Integer tensors cannot hold nan/inf; those params only apply to floats.
    if param[0].startswith("float_nan") or param[0].startswith("float_inf"):
        pytest.skip("nan/inf scalars are float-only")
    # Out-of-dtype-window int scalars are intentional here: ATen wraps the
    # scalar into the tensor's dtype before comparing, and the kernel mirrors
    # that (see src/flag_gems/utils/scalar_utils.py).
    inp1 = _make_int_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(scalar)
    res_out = flag_gems.greater_equal_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize("dtype", GE_FLOAT_DTYPES + GE_INT_DTYPES)
@pytest.mark.parametrize("value_range", GE_VALUE_RANGES)
def test_greater_equal__same_value_extremes(dtype, value_range):
    # Both sides equal: the result is all-True for every element, exercising
    # the equality boundary (>=) rather than the strict compare path.
    _, low, high = value_range
    if dtype in GE_FLOAT_DTYPES:
        inp1 = _make_float_input(dtype, (256,), low, high)
    else:
        inp1 = _make_int_input(dtype, (256,), low, high)
    inp2 = inp1.clone()
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.greater_equal_(ref_inp2)
    res_out = flag_gems.greater_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.greater_equal_scalar_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", GE_VALUE_RANGES)
def test_greater_equal_scalar__float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    # greater_equal_scalar_ takes a scalar other; use the range midpoint.
    scalar = 0.0
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(scalar)
    res_out = flag_gems.greater_equal_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_scalar_
@pytest.mark.parametrize("shape", GE_SHAPES)
@pytest.mark.parametrize("dtype", GE_INT_DTYPES)
@pytest.mark.parametrize("value_range", GE_VALUE_RANGES)
def test_greater_equal_scalar__int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    # greater_equal_scalar_ takes a scalar other; use the range midpoint.
    scalar = 0
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(scalar)
    res_out = flag_gems.greater_equal_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.greater_equal_
@pytest.mark.parametrize(
    "dtype,scalar",
    [
        # bin913 repro: ATen wraps 2049 to fp16 (2048.0), so native returns
        # True; the unwrapped fp32 path would return False.
        (torch.float16, 2049),
        # 2050 wraps to 2048.0 too? No: fp16 rounds 2050 to 2048 (nearest even
        # multiple of the 2048-2052 bin), native returns False — pinned to keep
        # the boundary two-sided.
        (torch.float16, 2050),
        # Overflow saturates to +inf: native 2048 >= inf is False.
        (torch.float16, 65520),
        # fp16 max itself is exact.
        (torch.float16, 65504),
        # Negative overflow saturates to -inf: native 2048 >= -inf is True.
        (torch.float16, -70000),
        # bf16 rounds 2**40+1 to 2**40.
        (torch.bfloat16, 2**40 + 1),
        # Negative bf16 overflow saturates to -inf: native 1 >= -inf is True.
        (torch.bfloat16, -(2**40 + 1)),
        # fp32 holds every Python int exactly: no wrap, native False.
        (torch.float32, 2049),
        # Integer wrap unchanged: 200 wraps to -56 in int8, native True.
        (torch.int8, 200),
    ],
)
def test_greater_equal__int_scalar_float_wrap(dtype, scalar):
    # An int scalar compared against a floating tensor follows ATen's
    # wrapped-number semantics: the scalar is converted to the tensor's dtype
    # (IEEE round-to-nearest, saturation to +-inf on overflow) before the
    # compare, exactly as wrap_scalar_to_dtype does
    # (src/flag_gems/utils/scalar_utils.py).
    inp1 = torch.zeros(4, dtype=dtype, device=flag_gems.device)
    inp1[0] = torch.finfo(dtype).max if dtype.is_floating_point else 1
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.greater_equal_(scalar)
    res_out = flag_gems.greater_equal_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)
