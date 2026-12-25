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

import logging

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# ---------------------------------------------------------------------------
# gt_tensor_ spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0]. Shapes are the spec's REQUIRED_SHAPES (0-5 dims). gt_tensor_ accepts
# float and integer inputs and produces a bool tensor; fp8 is rejected by the
# kernel itself (see src/flag_gems/ops/gt.py), so it is not swept here.
#
# The broadcast group covers the spec's type-4 grid: 1-dim and multi-dim
# broadcasting against a full-size left operand, over bf16/fp16/int32/int64/
# int8/uint8.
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

# Spec type-4 broadcast shapes: the right operand broadcasts against the left
# one along every trailing dimension. 1-dim broadcast and multi-dim broadcast
# are both represented, on 2/3/4/5-dim full shapes.
GT_BROADCAST_SHAPE_PAIRS = [
    ((257, 257), (257, 1)),  # multi-dim, inner axis
    ((257, 257), (1, 257)),  # multi-dim, outer axis
    ((257, 257), (257,)),  # 1-dim broadcast onto 2-dim
    ((257, 257), ()),  # 0-dim broadcast
    ((20, 17, 15), (20, 17, 1)),
    ((20, 17, 15), (20, 1, 15)),
    ((20, 17, 15), (1, 17, 15)),
    ((20, 17, 15), (17, 15)),  # multi-dim leading-1 broadcast
    ((20, 17, 15), (15,)),  # 1-dim broadcast onto 3-dim
    ((16, 17, 17, 33), (16, 17, 17, 1)),
    ((16, 17, 17, 33), (1, 17, 1, 33)),
    ((16, 17, 17, 33), (17, 33)),  # multi-dim trailing broadcast
    ((16, 17, 17, 33), (33,)),  # 1-dim broadcast onto 4-dim
    ((16, 7, 9, 11, 13), (16, 7, 9, 11, 1)),
    ((16, 7, 9, 11, 13), (1, 1, 9, 1, 13)),
    ((16, 7, 9, 11, 13), (11, 13)),  # multi-dim trailing broadcast
    ((16, 7, 9, 11, 13), (13,)),  # 1-dim broadcast onto 5-dim
]

GT_BROADCAST_DTYPES = [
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


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_tensor_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_gt_tensor__byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_tensor__float_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_float_input(dtype, shape, low, high)
    inp2 = _make_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape", GT_SHAPES)
@pytest.mark.parametrize("dtype", GT_INT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_tensor__int_range(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = _make_int_input(dtype, shape, low, high)
    inp2 = _make_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape_pair", GT_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", GT_BROADCAST_DTYPES)
def test_gt_tensor__broadcast(shape_pair, dtype):
    # Spec type-4 broadcast: right operand expands against the full-size left
    # operand. The in-place result must equal the out-of-place ATen compare.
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

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("shape_pair", [((), ()), ((1,), (1,)), ((256,), (256,))])
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES)
def test_gt_tensor__small_shapes_float(shape_pair, dtype):
    # Edge shapes with both sides the same size: 0-dim vs 0-dim, single element,
    # and a small 1-dim compare.
    shape_a, shape_b = shape_pair
    inp1 = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2.clone())

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.parametrize("dtype", GT_FLOAT_DTYPES + GT_INT_DTYPES)
@pytest.mark.parametrize("value_range", GT_VALUE_RANGES)
def test_gt_tensor__same_value_extremes(dtype, value_range):
    # Both sides identical: strict-gt must be all-False for every element,
    # pinning the > (not >=) boundary with the range's extreme values present.
    _, low, high = value_range
    if dtype in GT_FLOAT_DTYPES:
        inp1 = _make_float_input(dtype, (256,), low, high)
    else:
        inp1 = _make_int_input(dtype, (256,), low, high)
    inp2 = inp1.clone()
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gt_(ref_inp2)
    res_out = flag_gems.gt_tensor_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp1, ref_inp1)


@pytest.mark.inplace
@pytest.mark.gt_
@pytest.mark.gt_tensor_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
def test_gt_tensor__ascend_large_grid(caplog):
    rows, cols = 65537, 512
    receiver_cpu = torch.arange(rows, dtype=torch.float32).remainder(3)
    receiver_cpu = receiver_cpu[:, None].repeat(1, cols)
    other_cpu = torch.arange(cols, dtype=torch.float32).remainder(3)
    receiver = receiver_cpu.to(flag_gems.device)
    other = other_cpu.to(flag_gems.device)
    expected = receiver_cpu.gt_(other_cpu)

    with caplog.at_level(logging.DEBUG, logger="flag_gems.ops.gt"):
        with flag_gems.use_gems(include=["gt_tensor_"]):
            result = torch.ops.aten.gt_.Tensor(receiver, other)

    assert result is receiver
    assert "GEMS GT_TENSOR_" in caplog.messages
    utils.gems_assert_equal(result.cpu(), expected)
