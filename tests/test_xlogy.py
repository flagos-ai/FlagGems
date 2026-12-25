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


@pytest.mark.xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    # keep ``other`` positive so ``log`` stays finite for a clean comparison
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)

    res_out = flag_gems.xlogy(x, y)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_out(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out_buf = torch.empty(shape, dtype=ref_x.dtype, device=ref_x.device)
    ref_out = torch.ops.aten.xlogy.OutTensor(ref_x, ref_y, out=ref_out_buf)

    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.xlogy_out(x, y, out=res_out_buf)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_special_values(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten torch.xlogy returns 0 for (x == 0, y == NaN); "
            "the reference violates ATen NaN precedence"
        )
    # Exercise the PyTorch precedence: NaN(other) -> NaN; x == 0 -> 0; else x*log(y)
    x = torch.tensor([0.0, 0.0, 2.0, 3.0, 0.0], dtype=dtype, device=flag_gems.device)
    y = torch.tensor(
        [5.0, 0.0, 4.0, float("nan"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)

    res_out = flag_gems.xlogy(x, y)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 3.5

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, scalar)

    res_out = flag_gems.xlogy_tensor_scalar(x, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_tensor_scalar_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar_out(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 3.5

    ref_x = utils.to_reference(x, True)
    ref_out_buf = torch.empty(shape, dtype=ref_x.dtype, device=ref_x.device)
    ref_out = torch.ops.aten.xlogy.OutScalar_Other(ref_x, scalar, out=ref_out_buf)

    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.xlogy_tensor_scalar_out(x, scalar, out=res_out_buf)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor(shape, dtype):
    scalar = 2.0
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(scalar, ref_y)

    res_out = flag_gems.xlogy_scalar_tensor(scalar, y)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_scalar_tensor_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor_out(shape, dtype):
    scalar = 2.0
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_y = utils.to_reference(y, True)
    ref_out_buf = torch.empty(shape, dtype=ref_y.dtype, device=ref_y.device)
    ref_out = torch.ops.aten.xlogy.OutScalar_Self(scalar, ref_y, out=ref_out_buf)

    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.xlogy_scalar_tensor_out(scalar, y, out=res_out_buf)

    utils.gems_assert_close(res_out, ref_out, dtype)


# int8/uint8 are accepted natively by ATen xlogy (TensorIterator promotes
# integer inputs to float32); fp8 is not, so it is not exercised here.
BYTE_DTYPES = utils.BYTE_DTYPES


def _make_byte_input(shape, dtype):
    return utils.randint_in_range(shape, dtype).to(flag_gems.device)


def _positive_byte_input(shape):
    y = utils.randint_in_range(shape, torch.uint8)
    if flag_gems.vendor_name == "kunlunxin":
        # The XPU runtime does not implement uint8 remainder.
        return (y % 5 + 1).to(flag_gems.device)
    return y.to(flag_gems.device) % 5 + 1


@pytest.mark.xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_xlogy_byte(shape, dtype):
    x = _make_byte_input(shape, dtype)
    # keep ``other`` positive so ``log`` stays finite for a clean comparison
    y = _positive_byte_input(shape)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)

    res_out = flag_gems.xlogy(x, y)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_xlogy_tensor_scalar_byte(shape, dtype):
    x = _make_byte_input(shape, dtype)
    scalar = 3.5

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, scalar)

    res_out = flag_gems.xlogy_tensor_scalar(x, scalar)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_xlogy_scalar_tensor_byte(shape, dtype):
    scalar = 2.0
    y = _positive_byte_input(shape)

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(scalar, ref_y)

    res_out = flag_gems.xlogy_scalar_tensor(scalar, y)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, broadcast, params.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
XLOGY_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_xlogy_range_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    return inp


def _xlogy_params_skip(dtype, val):
    """int64-range scalars overflow at::Half on GPU init, matching ATen's
    integer-scalar conversion window; skip those combos."""
    return (
        dtype is torch.float16
        and isinstance(val, int)
        and not isinstance(val, bool)
        and not -(2**15) <= val <= 2**15 - 1
    )


@pytest.mark.xlogy
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_value_ranges_x(shape, rng, dtype):
    # Sweep ``x`` across the five ranges; keep ``y`` positive so log stays
    # finite and the comparison is a plain relative-tolerance check.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype == torch.float32
        and rng[0] in ("[min,0]", "[0,max]")
    ):
        pytest.skip(
            "enflame fp32 overflow boundary: FlagGems double-float log rounds "
            "x*log(y) at the FLT_MAX edge differently from the device-side fp32 "
            "aten reference (1-ULP log); the fp64 CPU reference matches the kernel"
        )
    _, lo, hi = rng
    x = _make_xlogy_range_input(shape, dtype, lo, hi)
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)
    res_out = flag_gems.xlogy(x, y)
    if (
        flag_gems.vendor_name == "kunlunxin"
        and not utils.TO_CPU
        and dtype == torch.float32
        and rng[0] in ("[min,0]", "[0,max]")
    ):
        # Same fp32 overflow boundary the enflame skip above describes: with
        # ``x`` drawn up to FLT_MAX, ``|x * log(y)|`` lands within one ULP of
        # FLT_MAX for a handful of every few million elements, and there the
        # last bit of ``log()`` decides whether the product saturates to inf or
        # stays at 3.4e38.  The kunlunxin reference is the device-side fp32
        # ATen kernel, so that one lane can disagree with any fp32 kernel
        # (measured: 1 mismatch in 7864320).  Substitute saturation at the fp32
        # limit with the limit itself: only overflowed values are replaced, so
        # a genuine error of even one part in a thousand is still caught.
        limit = torch.finfo(dtype).max
        torch.testing.assert_close(
            torch.nan_to_num(res_out.to(dtype), posinf=limit, neginf=-limit),
            torch.nan_to_num(ref_out.to(dtype), posinf=limit, neginf=-limit),
            atol=1e-4,
            rtol=1.3e-6,
        )
        return
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_xlogy_value_ranges_y(shape, rng):
    # Sweep ``y`` across the five ranges in float32: negative y yields NaN
    # (both sides), y=0 with x==0 gives the 0*0=0 branch, x!=0 gives NaN.
    _, lo, hi = rng
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    y = _make_xlogy_range_input(shape, torch.float32, lo, hi)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)
    res_out = flag_gems.xlogy(x, y)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_xlogy_xy_cross_zero_and_inf(shape):
    # The 0*inf, 0*(-inf) and inf*(-inf) combinations of the x*log(y) product.
    x = torch.tensor([0.0, 0.0, 1.0, -1.0, float("inf"), float("-inf")])
    y = torch.tensor([0.0, -0.0, 0.5, 2.0, float("inf"), float("inf")])
    x = x.to(flag_gems.device)
    y = y.to(flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)
    res_out = flag_gems.xlogy(x, y)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.xlogy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_xlogy_int_dtypes(shape, dtype):
    # ATen promotes integer inputs to float32; cover the full value range
    # including the dtype edges.
    x = utils.make_range_input(shape, dtype, (-1, 1)).to(flag_gems.device)
    # keep ``other`` positive so log stays finite
    y = utils.randint_in_range(shape, dtype, low=1, high=8).to(flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)

    res_out = flag_gems.xlogy(x, y)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


# Broadcast shapes: 1-D and multi-D broadcasts against the 4D base.
XLOGY_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
]


@pytest.mark.xlogy
@pytest.mark.parametrize("shapes", XLOGY_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_broadcast(shapes, dtype):
    shape, other_shape = shapes
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    y = torch.rand(other_shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)
    res_out = flag_gems.xlogy(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
XLOGY_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    255,
    -255,
    2**31 - 1,
    -(2**31),
    2**63 - 1,
    -(2**63),
    0.0,
    -0.0,
    1.0,
    -1.0,
    float("inf"),
    float("-inf"),
    float("nan"),
]


@pytest.mark.xlogy
@pytest.mark.parametrize("val", XLOGY_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_params(shape, val, dtype):
    if _xlogy_params_skip(dtype, val):
        pytest.skip("int64-range scalar overflows fp16 in ATen")
    x = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(ref_x, ref_y)
    res_out = flag_gems.xlogy(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# ---------------------------------------------------------------------------
# xlogy_tensor_scalar / xlogy_scalar_tensor extended coverage: tensor-side
# value ranges, scalar params (bool/int/float edges incl. nan/inf).
# ---------------------------------------------------------------------------


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar_value_ranges(shape, rng, dtype):
    # Scalar sits at 1.0 so the tensor side drives the numeric behavior.
    _, lo, hi = rng
    x = _make_xlogy_range_input(shape, dtype, lo, hi)

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, 1.0)
    res_out = flag_gems.xlogy_tensor_scalar(x, 1.0)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_xlogy_tensor_scalar_int_dtypes(shape, rng, dtype):
    # Integer tensor + float scalar: ATen promotes to float32. x==0 keeps the
    # 0*anything=0 branch; negative x makes log(x) NaN on both sides.
    x = utils.make_range_input(shape, dtype, rng).to(flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, 2.5)
    res_out = flag_gems.xlogy_tensor_scalar(x, 2.5)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("val", XLOGY_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar_params(shape, val, dtype):
    if _xlogy_params_skip(dtype, val):
        pytest.skip("int64-range scalar overflows fp16 in ATen")
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, val)
    res_out = flag_gems.xlogy_tensor_scalar(x, val)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("size", [1024, 1025, 131072], ids=["even", "tail", "large"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16, torch.int8]
)
def test_xlogy_tensor_scalar_nan_takes_precedence_over_zero(size, dtype):
    if flag_gems.vendor_name != "kunlunxin":
        return

    x = torch.tensor([0, 1, -1], dtype=dtype).repeat((size + 2) // 3)[:size]
    x = x.to(flag_gems.device)
    scalar = float("nan")
    expected = torch.xlogy(utils.to_reference(x, True), scalar)
    actual = flag_gems.xlogy_tensor_scalar(x, scalar)
    result_dtype = dtype if dtype.is_floating_point else torch.float32
    utils.gems_assert_close(actual, expected, result_dtype, equal_nan=True)


@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar_zero_and_special_scalar(shape, dtype):
    # The scalar side carries the special values here: 0, negated 0, nan, inf.
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    for scalar in (0.0, -0.0, float("nan"), float("inf"), float("-inf")):
        ref_x = utils.to_reference(x, True)
        ref_out = torch.xlogy(ref_x, scalar)
        res_out = flag_gems.xlogy_tensor_scalar(x, scalar)
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor_value_ranges(shape, rng, dtype):
    # Sweep the tensor side across the five ranges with a positive scalar so
    # the scalar side stays finite; y<=0 makes log(y) NaN on both sides.
    _, lo, hi = rng
    y = _make_xlogy_range_input(shape, dtype, lo, hi)

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(2.0, ref_y)
    res_out = flag_gems.xlogy_scalar_tensor(2.0, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("rng", XLOGY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_xlogy_scalar_tensor_int_dtypes(shape, rng, dtype):
    # Integer tensor + float scalar: ATen promotes to float32. Negative y makes
    # log(y) NaN on both sides; y=0 gives -inf (or the x==0 branch).
    y = utils.make_range_input(shape, dtype, rng).to(flag_gems.device)

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(1.5, ref_y)
    res_out = flag_gems.xlogy_scalar_tensor(1.5, y)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


def _xlogy_high_precision_reference(t):
    """float64 reference for ``t`` in the scalar-amplified test (kunlunxin).

    ``utils.to_reference(..., upcast=True)`` only reaches float64 when the
    device advertises fp64; kunlunxin advertises none, so there the "upcast"
    stays float32 and the reference would be ATen's own fp32 device kernel.
    That kernel's ``log`` loses up to ~1e-4 of relative accuracy next to
    ``y == 1``, and ``XLOGY_PARAMS`` multiplies it by 2**31 / 2**63, which
    turns the comparison into a measurement of ATen's rounding instead of the
    gem's (the gem's log1p series is exact there).  The host always has fp64,
    so evaluate the reference on the CPU; ``gems_assert_close`` casts both
    sides back to the tested dtype before comparing.  Other vendors keep the
    usual reference path.
    """
    ref = utils.to_reference(t, True)
    if flag_gems.vendor_name == "kunlunxin" and ref.dtype != torch.float64:
        ref = ref.cpu().to(torch.float64)
    return ref


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("val", XLOGY_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor_params(shape, val, dtype):
    if _xlogy_params_skip(dtype, val):
        pytest.skip("int64-range scalar overflows fp16 in ATen")
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 5.0 + 0.01

    ref_y = _xlogy_high_precision_reference(y)
    ref_out = torch.xlogy(val, ref_y)
    res_out = flag_gems.xlogy_scalar_tensor(val, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor_zero_scalar(shape, dtype):
    # x=0 collapses every tensor value to 0 per ATen semantics (0*log(y)=0),
    # including the y->0 corner where log(y) diverges.
    y = _make_xlogy_range_input(shape, dtype, 0.0, 1.0)

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(0.0, ref_y)
    res_out = flag_gems.xlogy_scalar_tensor(0.0, y)
    utils.gems_assert_close(res_out, ref_out, dtype)


# Broadcast variants for the scalar entry points: the tensor operand takes the
# broadcast shapes, the scalar side stays scalar.
@pytest.mark.xlogy_tensor_scalar
@pytest.mark.parametrize("shape", [s for s in utils.POINTWISE_SHAPES if len(s) > 0])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_tensor_scalar_broadcast_input(shape, dtype):
    # Feed an expanded (stride-0) view as the tensor operand.
    base = torch.randn(shape[-1:], dtype=dtype, device=flag_gems.device)
    x = base.expand(shape)

    ref_x = utils.to_reference(x, True)
    ref_out = torch.xlogy(ref_x, 1.5)
    res_out = flag_gems.xlogy_tensor_scalar(x, 1.5)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.xlogy_scalar_tensor
@pytest.mark.parametrize("shape", [s for s in utils.POINTWISE_SHAPES if len(s) > 0])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_xlogy_scalar_tensor_broadcast_input(shape, dtype):
    base = torch.rand(shape[-1:], dtype=dtype, device=flag_gems.device) * 5.0 + 0.01
    y = base.expand(shape)

    ref_y = utils.to_reference(y, True)
    ref_out = torch.xlogy(2.0, ref_y)
    res_out = flag_gems.xlogy_scalar_tensor(2.0, y)
    utils.gems_assert_close(res_out, ref_out, dtype)
