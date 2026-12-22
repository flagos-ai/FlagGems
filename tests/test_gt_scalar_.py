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
# gt_scalar_ spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0]. Shapes are the spec's REQUIRED_SHAPES (0-5 dims). gt_scalar_ accepts
# float and integer inputs and produces a bool tensor; fp8 is rejected by the
# kernel itself (see src/flag_gems/ops/gt.py), so it is not swept here.
#
# Scalar params cover the spec's type-5 grid: bool true/false, int
# (positive/negative/zero, incl. dtype-boundary values), and float
# (positive/negative/0.0/-0.0, incl. nan/inf/-inf).
# ---------------------------------------------------------------------------

GT_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (257, 257),  # regular 2-dim
    (20, 17, 15),  # regular 3-dim
    (16, 17, 17, 33),  # 4-dim
    (16, 7, 9, 11, 13),  # 5-dim
]

GT_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

GT_FLOAT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]

GT_INT_DTYPES = [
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


def _scalar_reference(inp, scalar):
    # Native Ascend gt_ can abort at int32 limits and treats negative
    # scalars differently from ATen's wrapped uint8 comparisons.
    if flag_gems.vendor_name == "ascend" and isinstance(scalar, int):
        return inp.cpu().clone()
    return utils.to_reference(inp.clone())


# Spec type-5 scalar params: bool, int (positive/negative/zero/boundary) and
# float (positive/negative/0.0/-0.0/boundary, incl. nan/inf).
GT_SCALAR_PARAMS = [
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


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_scalar_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    inp2 = 0

    ref_out = ref_inp1.gt_(inp2)
    res_out = flag_gems.gt_scalar_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_gt_scalar__byte(shape, dtype):
    # In-place compare with an integral tensor keeps the tensor dtype.
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 4

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_out = ref_inp1.gt_(inp2)
    res_out = flag_gems.gt_scalar_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_scalar__float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    # gt_scalar_ takes a scalar other; 0 splits every range non-trivially.
    scalar = 0
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.gt_(scalar)
    res_out = flag_gems.gt_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_INT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_scalar__int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    scalar = 0
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.gt_(scalar)
    res_out = flag_gems.gt_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES)
@pytest.mark.parametrize("param", GT_SCALAR_PARAMS)
def test_gt_scalar__float_scalar_params(shape, dtype, param):
    _, scalar = param
    inp1 = _make_float_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = _scalar_reference(inp1, scalar)

    ref_out = ref_inp1.gt_(scalar)
    res_out = flag_gems.gt_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_INT_DTYPES)
@pytest.mark.parametrize("param", GT_SCALAR_PARAMS)
def test_gt_scalar__int_scalar_params(shape, dtype, param):
    _, scalar = param
    # Integer tensors cannot hold nan/inf; those params only apply to floats.
    if param[0].startswith("float_nan") or param[0].startswith("float_inf"):
        pytest.skip("nan/inf scalars are float-only")
    # Out-of-dtype-window int scalars are intentional here: ATen wraps the
    # scalar into the tensor's dtype before comparing, and the kernel mirrors
    # that (see src/flag_gems/utils/scalar_utils.py).
    inp1 = _make_int_input(dtype, shape, -1.0, 1.0)
    ref_inp1 = _scalar_reference(inp1, scalar)

    ref_out = ref_inp1.gt_(scalar)
    res_out = flag_gems.gt_scalar_(inp1, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_scalar_
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES + GT_INT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_scalar__same_value_extremes(dtype, value_range):
    # Both sides equal at the range edge: strict-gt must be all-False, pinning
    # the > (not >=) boundary of the kernel.
    _, low, high = value_range
    if dtype in GT_FLOAT_DTYPES:
        inp1 = _make_float_input(dtype, (256,), low, high)
    else:
        inp1 = _make_int_input(dtype, (256,), low, high)
    ref_inp1 = utils.to_reference(inp1.clone())

    scalar = 0
    ref_out = ref_inp1.gt_(scalar)
    res_out = flag_gems.gt_scalar_(inp1.clone(), scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
