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


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


# ---------------------------------------------------------------------------
# lift / lift_out spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0]. Shapes are the spec's REQUIRED_SHAPES (0-5 dims). lift is a
# metadata-only identity, so every dtype the tensor library exposes is valid,
# and the value comparison is bit-exact (the pre-existing low-precision tests
# compare raw uint8 views for exactly this reason).
#
# fp8 is covered here per the operator-support matrix: lift/lift_out are the
# only operators of this batch whose native kernels accept fp8_e4m3/fp8_e5m2.
# ---------------------------------------------------------------------------

LIFT_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

LIFT_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

LIFT_FLOAT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]

LIFT_INT_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
]

LIFT_DTYPES = LIFT_FLOAT_DTYPES + LIFT_INT_DTYPES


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
    """Sample an integer tensor in [low, high] with both ends pinned."""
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


def _make_fp8_input(dtype, shape, low, high):
    """Sample an fp8 tensor in [low, high] with both ends pinned.

    fp8 has no uniform_ implementation, so values are sampled in float32 and
    cast; the cast saturates at the format's own max, keeping every element
    inside the representable window. The bit pattern is what matters for the
    identity comparison, and the pinned edges guarantee the extreme values.
    """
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


def _assert_bits_equal(res, ref):
    """Bit-exact compare that also accepts 0-dim tensors.

    ``view(torch.uint8)`` requires a matching element size, which a 0-dim
    tensor cannot satisfy for 2-byte dtypes; flattening through ``reshape``
    sidesteps the constraint for every rank.
    """
    assert res.dtype == ref.dtype
    assert res.shape == ref.shape
    a = res.reshape(-1).view(torch.uint8) if res.numel() else res.reshape(-1)
    b = (
        ref.contiguous().reshape(-1).view(torch.uint8)
        if ref.numel()
        else ref.reshape(-1)
    )
    assert torch.equal(a, b)


@pytest.mark.lift
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_lift(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.lift_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_lift_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)
    torch.ops.aten.lift.out(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.lift_out(inp, out=res_out)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.lift
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_lift_low_precision(shape, dtype):
    # lift is a metadata-only identity: dtype, shape and values must survive
    # bit exactly, including float8 inputs.
    if dtype in utils.FP8_DTYPES:
        raw = (torch.arange(1, _numel(shape) + 1, device=flag_gems.device) % 256).to(
            torch.uint8
        )
        inp = raw.reshape(shape).view(dtype)
    else:
        inp = torch.randint(0, 8, shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp.clone())
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    # Bitwise compare: NaNs in fp8 inputs break float32 closeness checks.
    assert torch.equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.lift_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_lift_out_low_precision(shape, dtype):
    if dtype in utils.FP8_DTYPES:
        raw = (torch.arange(1, _numel(shape) + 1, device=flag_gems.device) % 256).to(
            torch.uint8
        )
        inp = raw.reshape(shape).view(dtype)
    else:
        inp = torch.randint(0, 8, shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift.out(ref_inp, out=torch.empty_like(ref_inp))
    res_out = flag_gems.lift_out(inp.clone(), out=torch.empty_like(inp))
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    assert torch.equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.lift
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", LIFT_DTYPES)
@pytest.mark.parametrize("value_range", LIFT_VALUE_RANGES)
def test_lift_value_ranges(shape, dtype, value_range):
    _, low, high = value_range
    if dtype in LIFT_FLOAT_DTYPES:
        inp = _make_float_input(dtype, shape, low, high)
    else:
        inp = _make_int_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp.clone())
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift_out
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", LIFT_DTYPES)
@pytest.mark.parametrize("value_range", LIFT_VALUE_RANGES)
def test_lift_out_value_ranges(shape, dtype, value_range):
    _, low, high = value_range
    if dtype in LIFT_FLOAT_DTYPES:
        inp = _make_float_input(dtype, shape, low, high)
    else:
        inp = _make_int_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift.out(ref_inp, out=torch.empty_like(ref_inp))
    res_out = flag_gems.lift_out(inp.clone(), out=torch.empty_like(inp))
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", LIFT_VALUE_RANGES)
def test_lift_fp8_value_ranges(shape, dtype, value_range):
    # lift is the only operator of this batch whose native kernel accepts fp8;
    # the identity must preserve the raw bits through the full value grid.
    _, low, high = value_range
    inp = _make_fp8_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp.clone())
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift_out
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", LIFT_VALUE_RANGES)
def test_lift_out_fp8_value_ranges(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_fp8_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift.out(ref_inp, out=torch.empty_like(ref_inp))
    res_out = flag_gems.lift_out(inp.clone(), out=torch.empty_like(inp))
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    assert res_out.dtype == ref_out.dtype
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", LIFT_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "param",
    [
        ("zeros", [0.0, -0.0]),
        ("inf_nan", [float("nan"), float("inf"), float("-inf")]),
        ("pos_neg", [0.5, -0.5, 1.0, -1.0]),
        ("extremes", [1e30, -1e30, 1e-30, -1e-30]),
    ],
)
def test_lift_special_value_params(shape, dtype, param):
    # Spec type-5 float params: 0.0/-0.0, nan/inf, positive/negative values and
    # magnitude extremes must all survive the identity bit-exactly.
    _, payload = param
    n = _numel(shape)
    repeats = (n // len(payload)) + 1
    values = (payload * repeats)[: max(n, 1)]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device).reshape(shape)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp.clone())
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift_out
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", LIFT_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "param",
    [
        ("zeros", [0.0, -0.0]),
        ("inf_nan", [float("nan"), float("inf"), float("-inf")]),
        ("pos_neg", [0.5, -0.5, 1.0, -1.0]),
        ("extremes", [1e30, -1e30, 1e-30, -1e-30]),
    ],
)
def test_lift_out_special_value_params(shape, dtype, param):
    _, payload = param
    n = _numel(shape)
    repeats = (n // len(payload)) + 1
    values = (payload * repeats)[: max(n, 1)]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device).reshape(shape)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift.out(ref_inp, out=torch.empty_like(ref_inp))
    res_out = flag_gems.lift_out(inp.clone(), out=torch.empty_like(inp))
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    _assert_bits_equal(res_out, ref_out)


@pytest.mark.lift
@pytest.mark.parametrize("shape", LIFT_SHAPES)
@pytest.mark.parametrize("dtype", LIFT_INT_DTYPES)
@pytest.mark.parametrize(
    "param",
    [
        ("bools", [0, 1]),
        ("boundary", [-1, 0, 1]),
        ("extremes", [-128, 127, -32768, 32767, -2147483648, 2147483647]),
    ],
)
def test_lift_int_value_params(shape, dtype, param):
    # Spec type-5 int params: bool-domain values, sign boundaries and dtype
    # extremes; out-of-range values saturate in the cast, which is fine for an
    # identity check.
    _, payload = param
    n = _numel(shape)
    repeats = (n // len(payload)) + 1
    values = (payload * repeats)[: max(n, 1)]
    inp = torch.tensor(values, dtype=torch.int64).to(dtype).to(flag_gems.device)
    inp = inp.reshape(shape)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.lift(ref_inp)
    res_out = flag_gems.lift(inp.clone())
    if ref_out.device != res_out.device:
        res_out = res_out.cpu()
    _assert_bits_equal(res_out, ref_out)
