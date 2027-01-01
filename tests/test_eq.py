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


@pytest.mark.eq
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_eq(shape, dtype):
    inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.eq(ref_inp1, ref_inp2)
    res_out = flag_gems.eq(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_eq_scalar(shape, dtype):
    inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.eq(ref_inp1, inp2)
    res_out = flag_gems.eq_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
@pytest.mark.parametrize("n", [16384, 16385, 65535, 65536])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_eq_scalar_wide_tile_boundary(n, dtype):
    inp = (torch.arange(n, dtype=torch.int64) % 13).to(dtype).to(flag_gems.device)
    ref_out = torch.eq(inp.cpu(), 7)
    res_out = flag_gems.eq_scalar(inp, 7)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_eq_scalar_zero_dim_tensor_operand(dtype):
    inp_cpu = torch.tensor([1.0, 2.0, 3.0], dtype=dtype)
    scalar_cpu = torch.tensor(2.0, dtype=dtype)
    inp = inp_cpu.to(flag_gems.device)
    scalar = scalar_cpu.to(flag_gems.device)

    ref_out = torch.eq(inp_cpu, scalar_cpu)
    res_out = flag_gems.eq_scalar(inp, scalar)

    utils.gems_assert_equal(res_out.cpu(), ref_out)


@pytest.mark.eq_scalar
def test_eq_scalar_rank1_tensor_operand():
    # Rank>0 tensor operands must keep tensor promotion and broadcast shape
    # instead of being folded into a scalar of A's dtype.
    inp_cpu = torch.tensor([1.0], dtype=torch.bfloat16)
    other_cpu = torch.tensor([1.001], dtype=torch.float32)
    inp = inp_cpu.to(flag_gems.device)
    other = other_cpu.to(flag_gems.device)

    ref_out = torch.eq(inp_cpu, other_cpu)
    res_out = flag_gems.eq_scalar(inp, other)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out.cpu(), ref_out)

    # 0-D A against shape-(1,) B keeps the broadcast result shape.
    a_cpu = torch.tensor(1.0, dtype=torch.bfloat16)
    b_cpu = torch.tensor([1.0], dtype=torch.bfloat16)
    a = a_cpu.to(flag_gems.device)
    b = b_cpu.to(flag_gems.device)

    ref_out = torch.eq(a_cpu, b_cpu)
    res_out = flag_gems.eq_scalar(a, b)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out.cpu(), ref_out)


@pytest.mark.eq
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_eq_integer_precision(dtype, strided):
    # FP32 rounds 2**24 and 2**24 + 1 to the same value, so comparing in FP32
    # would report distinct integer ids as equal.
    inp1_cpu = torch.tensor([2**24, 2**24 + 1, 2**24 + 2], dtype=dtype)
    inp2_cpu = torch.full_like(inp1_cpu, 2**24 + 1)
    inp1 = inp1_cpu.to(flag_gems.device)
    inp2 = inp2_cpu.to(flag_gems.device)
    if strided:
        storage = torch.empty(2 * inp1.numel(), dtype=dtype, device=flag_gems.device)
        storage[::2].copy_(inp1)
        inp1 = storage[::2]

    ref_out = torch.eq(inp1_cpu, inp2_cpu)
    res_out = flag_gems.eq(inp1, inp2).cpu()

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_eq_scalar_integer_precision(dtype):
    inp1_cpu = torch.tensor([2**24, 2**24 + 1, 2**24 + 2], dtype=dtype)
    inp1 = inp1_cpu.to(flag_gems.device)

    ref_out = torch.eq(inp1_cpu, 2**24 + 1)
    res_out = flag_gems.eq_scalar(inp1, 2**24 + 1).cpu()

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
def test_eq_scalar_float_scalar():
    # A floating-point scalar must not be truncated to an integer.
    inp1_cpu = torch.tensor([1, 2, 3], dtype=torch.int64)
    inp1 = inp1_cpu.to(flag_gems.device)

    ref_out = torch.eq(inp1_cpu, 2.5)
    res_out = flag_gems.eq_scalar(inp1, 2.5).cpu()

    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# eq spec grid
#
# Elementwise equality accepts every numeric dtype, so the sweep covers
# int8/uint8/int32/int64/bool, the float dtypes and both fp8 flavors.  The
# value-range grid follows the operator-test spec: five ranges with both ends
# pinned to the dtype's extremes (an integer range degenerates where the dtype
# cannot represent an endpoint, e.g. uint8 in [-1, 0]).
# ---------------------------------------------------------------------------

EQ_SPEC_SHAPES = utils.POINTWISE_SHAPES

EQ_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

EQ_SPEC_DTYPES = (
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


def _make_eq_input(dtype, shape, low, high):
    """Sample an eq operand in [low, high] with both ends pinned."""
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


@pytest.mark.eq
@pytest.mark.parametrize("shape", EQ_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", EQ_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", EQ_VALUE_RANGES)
def test_eq_range(shape, dtype, value_range):
    # Tensor-tensor equality over the five spec value ranges. Equality is an
    # exact elementwise selection, so every range is inside the valid domain.
    _, low, high = value_range
    inp1 = _make_eq_input(dtype, shape, low, high)
    inp2 = _make_eq_input(dtype, shape, low, high)
    # fp8 has no ATen eq kernel on CPU; the comparison is exact in fp32, where
    # every fp8 value is representable.
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.eq(ref_inp1, ref_inp2)
    res_out = flag_gems.eq(inp1, inp2)

    assert res_out.dtype == torch.bool
    utils.gems_assert_equal(res_out, ref_out)


# Spec type-4 broadcast pairs: 1-dim and multi-dim right operands against
# full-size left operands over the spec shapes.
EQ_BROADCAST_SHAPE_PAIRS = [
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

EQ_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
] + utils.FP8_DTYPES


@pytest.mark.eq
@pytest.mark.parametrize("shape_pair", EQ_BROADCAST_SHAPE_PAIRS)
@pytest.mark.parametrize("dtype", EQ_BROADCAST_DTYPES)
def test_eq_broadcast(shape_pair, dtype):
    # The right operand broadcasts against the full-size left operand.
    shape_a, shape_b = shape_pair
    inp1 = _make_eq_input(dtype, shape_a, -1.0, 1.0)
    inp2 = _make_eq_input(dtype, shape_b, -1.0, 1.0)
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.eq(ref_inp1, ref_inp2)
    res_out = flag_gems.eq(inp1, inp2)

    assert res_out.shape == shape_a
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq
@pytest.mark.parametrize("dtype", EQ_SPEC_DTYPES)
def test_eq_special_values(dtype):
    # NaN compares unequal to itself on both sides; -0.0 == 0.0. Only float
    # and fp8 dtypes can hold NaN/inf payloads; integer dtypes use the zero
    # and sign boundary values instead.
    float_payload = [0.0, -0.0, 1.0, -1.0, float("nan"), float("inf"), float("-inf")]
    if dtype is torch.bool:
        inp1 = torch.tensor([True, False], dtype=dtype, device=flag_gems.device)
    elif dtype.is_floating_point or dtype in utils.FP8_DTYPES:
        inp1 = torch.tensor(
            float_payload, dtype=torch.float32, device=flag_gems.device
        ).to(dtype)
    else:
        info = torch.iinfo(dtype)
        inp1 = torch.tensor(
            [0, -1, 1, info.min, info.max], dtype=dtype, device=flag_gems.device
        )
    inp2 = inp1.clone()
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.eq(ref_inp1, ref_inp2)
    res_out = flag_gems.eq(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.eq_scalar
@pytest.mark.parametrize("shape", EQ_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", EQ_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", EQ_VALUE_RANGES)
def test_eq_scalar_range(shape, dtype, value_range):
    # Scalar operand drawn from the same value range as the tensor.
    _, low, high = value_range
    inp = _make_eq_input(dtype, shape, low, high)
    if dtype is torch.bool:
        scalar = True
    elif high is None:
        scalar = low
    elif low is None:
        scalar = 0.0 if high == 0 else high
    else:
        scalar = low
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp = utils.to_reference(inp).to(ref_dtype)
    if (
        ref_dtype is not dtype
        and not dtype.is_floating_point
        and dtype is not torch.bool
    ):
        # int tensors promote the scalar comparison to floating point in ATen
        ref_scalar = float(scalar)
    else:
        ref_scalar = scalar

    ref_out = torch.eq(ref_inp, ref_scalar)
    res_out = flag_gems.eq_scalar(inp, scalar)

    assert res_out.dtype == torch.bool
    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.eq_scalar
@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.float16, torch.bfloat16]
)
def test_eq_scalar_wrapped_number(dtype):
    # ATen wraps an out-of-window scalar into the tensor's dtype before the
    # comparison: int8 tensor(-1) == 255 is True, fp16 tensor(2048) == 2049 is
    # True (2049 rounds to 2048.0 in fp16).
    if dtype is torch.int8:
        inp = torch.tensor([-1, 0, 1], dtype=dtype, device=flag_gems.device)
        scalar = 255
    elif dtype is torch.uint8:
        inp = torch.tensor([0, 255], dtype=dtype, device=flag_gems.device)
        scalar = -1  # wraps to 255
    else:
        inp = torch.tensor([2048.0], dtype=dtype, device=flag_gems.device)
        scalar = 2049

    ref_out = torch.eq(inp.cpu(), scalar)
    res_out = flag_gems.eq_scalar(inp, scalar).cpu()

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.eq_scalar
@pytest.mark.parametrize(
    ("payload", "scalar"),
    [
        ([0.0, 1.0, -1.0], 0),
        ([0.0, 1.0, -1.0], -1),
        ([float("nan"), 1.0], float("nan")),
        ([1.0, 2.0], float("inf")),
        ([1.0, float("-inf")], float("-inf")),
        ([0.0, -0.0], -0.0),
    ],
)
def test_eq_scalar_special_values(payload, scalar):
    # bool/int/float scalar boundaries: NaN compares unequal everywhere,
    # +-inf matches only itself, -0.0 == 0.0.
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.eq(ref_inp, scalar)
    res_out = flag_gems.eq_scalar(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)
