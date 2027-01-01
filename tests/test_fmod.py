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
from .accuracy_utils import (
    BYTE_DTYPES,
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    SCALARS,
    gems_assert_close,
    gems_assert_equal,
    randint_in_range,
    ref_fmod,
    to_reference,
)

# Enable the out-of-place scalar suite on Ascend. Tensor kernels still
# fail to lower, and in-place cases have their own test_fmod_scalar_.py.
_SKIP_ASCEND_UNSUPPORTED_FMOD = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend tensor overload unavailable or covered in test_fmod_scalar_.py",
)


def _scalar_fmod_reference(inp, scalar, *, inplace=False):
    ref = to_reference(inp)
    if flag_gems.vendor_name == "ascend":
        # Ascend's scalar overload follows wrapped-number semantics. Make the
        # reference explicit so large-shape device paths cannot retain a wide
        # Python divisor while the candidate rounds it to storage dtype.
        return ref_fmod(ref, scalar, scalar_dtype=ref.dtype)
    if (
        flag_gems.vendor_name == "mthreads"
        and ref.device.type == "cpu"
        and ref.dtype in (torch.float16, torch.bfloat16)
    ):
        if utils._reference_fmod_scalar_dtype(ref, ref.dtype) == torch.float32:
            # The MUSA wide-scalar path keeps Python scalars in FP32. CPU half and bfloat16
            # fmod round the divisor first, so reproduce MUSA opmath on CPU
            # and independently check it against the native device operator.
            expected = ref_fmod(ref.float(), scalar).to(ref.dtype)
            native = inp.clone().fmod_(scalar) if inplace else torch.fmod(inp, scalar)
            native = to_reference(native)
            assert native.dtype == expected.dtype
            gems_assert_equal(native.view(torch.int16), expected.view(torch.int16))
            return expected
    return ref_fmod(ref, scalar)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    ref_inp1 = to_reference(inp1, True)
    ref_inp2 = to_reference(inp2, True)
    ref_out = ref_fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_tensor_byte(shape, dtype):
    # ATen fmod accepts integer dtypes; the result is the C-style truncated
    # remainder. Positive divisors keep CPU and CUDA references identical.
    inp1 = randint_in_range(shape, dtype, low=1, high=100).to(flag_gems.device)
    inp2 = randint_in_range(shape, dtype, low=1, high=7).to(flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)

    ref_out = torch.fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod
@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar if scalar != 0 else 1.0
    ref_out = _scalar_fmod_reference(inp1, inp2)
    res_out = flag_gems.fmod_scalar(inp1, inp2)
    atol = 1e-3 if abs(scalar) < 0.01 else 1e-4
    gems_assert_close(res_out, ref_out, dtype, atol=atol)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_tensor_inplace(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    ref_inp1 = to_reference(inp1.clone(), True)
    ref_inp2 = to_reference(inp2, True)
    ref_out = ref_fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor_(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_inplace(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar if scalar != 0 else 1.0
    ref_out = _scalar_fmod_reference(inp1.clone(), inp2, inplace=True)
    res_out = flag_gems.fmod_scalar_(inp1, inp2)
    atol = 1e-3 if abs(scalar) < 0.01 else 1e-4
    gems_assert_close(res_out, ref_out, dtype, atol=atol)


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_scalar_byte(shape, dtype):
    # fmod with an integral scalar keeps the input dtype.
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)

    ref_out = torch.fmod(ref_inp1, 3)
    res_out = flag_gems.fmod_scalar(inp1, 3)

    assert res_out.dtype == ref_out.dtype
    gems_assert_close(res_out, ref_out, dtype)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", BYTE_DTYPES)
def test_fmod_scalar_inplace_byte(shape, dtype):
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1.clone())

    if flag_gems.vendor_name == "kunlunxin":
        # KLX XDNN has no int8/uint8 fmod kernel, so the native in-place
        # reference is unavailable on device (XDNN_UNIMPLEMENTED). Compute the
        # same-interface reference on CPU; the candidate still runs on device
        # and every assertion below is unchanged.
        ref_inp1 = ref_inp1.cpu()
        torch.fmod(ref_inp1, 3, out=ref_inp1)
    else:
        torch.fmod(ref_inp1, 3, out=ref_inp1)
    res_out = flag_gems.fmod_scalar_(inp1, 3)

    assert res_out.dtype == ref_inp1.dtype
    gems_assert_close(res_out, ref_inp1, dtype)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
FMOD_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_fmod_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    return inp


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("rng", FMOD_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.float32, torch.bfloat16)
        and rng[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic and no exact "
            "large-magnitude fmod primitive: both the fp32 quotient and "
            "libdevice fmod are inexact for |x/y| >= 2**23, so the exact "
            "CPU FP64 reference over the full dtype range is unreachable"
        )
    inp1 = _make_fmod_input(shape, dtype, lo, hi)
    ref_inp1 = to_reference(inp1, True)

    ref_out = ref_fmod(ref_inp1, 3.0, scalar_dtype=dtype)
    res_out = flag_gems.fmod_scalar(inp1, 3.0)
    gems_assert_close(res_out, ref_out, dtype)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
FMOD_PARAMS = [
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


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("val", FMOD_PARAMS)
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_params(shape, val, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = val if val != 0 else 1.0
    ref_inp1 = to_reference(inp1, True)

    ref_out = ref_fmod(ref_inp1, inp2, scalar_dtype=dtype)
    res_out = flag_gems.fmod_scalar(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype, atol=1e-3, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the 4D base.
FMOD_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
]


@pytest.mark.fmod_scalar
@pytest.mark.parametrize("shapes", FMOD_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fmod_scalar_broadcast(shapes, dtype):
    # Unary w.r.t. the tensor (scalar divisor): broadcast means a stride-0
    # expanded view of the small tensor.
    shape, other_shape = shapes
    inp1 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = inp1.expand(shape)
    ref_inp1 = to_reference(expanded, True)

    ref_out = ref_fmod(ref_inp1, 3.0, scalar_dtype=dtype)
    res_out = flag_gems.fmod_scalar(expanded, 3.0)
    gems_assert_close(res_out, ref_out, dtype)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod
@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_fmod_preserves_wide_values(dtype):
    if dtype == torch.float64 and flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    ref = torch.tensor([16777217, -16777217, 2**40 + 1], dtype=dtype)
    rhs = torch.full_like(ref, 3)
    actual = flag_gems.fmod_tensor(ref.to(flag_gems.device), rhs.to(flag_gems.device))
    expected = torch.fmod(ref, rhs)
    if dtype == torch.int64:
        gems_assert_equal(actual, expected)
    else:
        gems_assert_close(actual, expected, expected.dtype)


@pytest.mark.fmod_scalar
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("divisor", [-0.999, 0.1])
@pytest.mark.parametrize("shape", [(), (1, 1), (2,), (64, 128), (128, 64)])
def test_mthreads_fmod_scalar_precision(dtype, divisor, shape):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("MUSA scalar precision contract")
    if len(shape) == 2 and max(shape) > 1:
        values = torch.arange(-4096, 4096, dtype=torch.float32).div_(257)
        values = values.to(device=flag_gems.device, dtype=dtype).reshape(64, 128)
        if shape == (128, 64):
            values = values.t()
    else:
        values = torch.full(shape, 4.99609375, device=flag_gems.device, dtype=dtype)

    expected = torch.fmod(values, divisor)
    actual = flag_gems.fmod_scalar(values, divisor)
    assert actual.device == expected.device
    # MUSA-specific exact scalar rounding, including the in-place variant.
    gems_assert_equal(actual, to_reference(expected))

    expected = values.clone()
    actual = values.clone()
    expected.fmod_(divisor)
    ret = flag_gems.fmod_scalar_(actual, divisor)
    assert ret is actual
    assert actual.device == expected.device
    # MUSA-specific exact scalar rounding, including the in-place variant.
    gems_assert_equal(actual, to_reference(expected))


# ---------------------------------------------------------------------------
# Spec grid: value-range coverage crossed with shapes and dtypes (tensor-tensor
# only — fmod_tensor takes two tensors), broadcast views, non-contiguous
# layouts, fp8 (fp32-upcast reference), and the bool rejection path.
# ---------------------------------------------------------------------------

FMOD_TENSOR_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

FMOD_TENSOR_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]

# Broadcast views: the divisor is an expanded (stride-0) view of a smaller
# tensor, against each of the spec shapes.
FMOD_TENSOR_BROADCAST_CASES = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (20, 1, 15)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (15,)),
    ((16, 128, 64, 60), (1, 128, 1, 60)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 7, 57, 32, 29), (1, 1, 57, 1, 29)),
    ((16, 7, 57, 32, 29), (32, 29)),
    ((16, 7, 57, 32, 29), (29,)),
]


def _make_fmod_tensor_input(dtype, shape, low, high):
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


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", FMOD_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_TENSOR_VALUE_RANGES)
def test_fmod_tensor_range(shape, dtype, value_range):
    # Tensor-tensor fmod over the five spec value ranges; the divisor is
    # clamped away from 0 so the C-UB contract is not exercised here.
    _, low, high = value_range
    if flag_gems.vendor_name == "enflame" and (
        value_range[0] in ("[0,max]", "[min,0]")
        or (
            not utils.TO_CPU
            and dtype in (torch.float32, torch.bfloat16)
            and value_range[0] in ("[-1,1]", "[-1,0]")
        )
    ):
        pytest.skip(
            "enflame GCU lacks native FP64 arithmetic and an exact "
            "large-magnitude fmod primitive (fp32 quotient rounding is "
            "inexact for |x/y| >= 2**23), and device-side ATen torch.fmod "
            "miscomputes the remainder when |y| >> |x| for fp32/bfloat16"
        )
    inp = _make_fmod_tensor_input(dtype, shape, low, high)
    # The divisor comes from a fixed positive range, independent of the
    # dividend range, so it never inverts and never hits 0.
    other = _make_fmod_tensor_input(dtype, shape, 0.25, None)
    other = torch.where(other == 0, torch.ones_like(other), other)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor(inp, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", FMOD_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_TENSOR_VALUE_RANGES)
def test_fmod_tensor_range_fp8(shape, dtype, value_range):
    # FP8 has no ATen fmod kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    _, low, high = value_range
    if (
        flag_gems.vendor_name == "enflame"
        and dtype == torch.float8_e5m2
        and value_range[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame GCU has no exact large-magnitude fmod primitive: fp32 "
            "quotient rounding is inexact for |x/y| >= 2**23, which the "
            "e5m2 full range reaches with its subnormal divisors"
        )
    inp = _make_fmod_tensor_input(dtype, shape, low, high)
    other = _make_fmod_tensor_input(dtype, shape, 0.5, 4.0)
    snapshot = inp.float().clone()
    other_f = other.float()

    res_out = flag_gems.fmod_tensor(inp, other)
    ref_out = utils.ref_fmod(snapshot, other_f).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", FMOD_TENSOR_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_TENSOR_VALUE_RANGES)
def test_fmod_tensor_int_range(shape, dtype, value_range):
    # Integer fmod is the C-style truncated remainder; the divisor stays
    # positive so the CPU and CUDA references agree.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    other = utils.randint_in_range(shape, dtype, low=1, high=7).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = torch.fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor(inp, other)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shapes", FMOD_TENSOR_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor_broadcast(shapes, dtype):
    # Broadcast: the divisor is an expanded (stride-0) view of a smaller
    # tensor. Numerical range [-1, 1].
    shape, other_shape = shapes
    inp1 = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-1.0, 1.0)
    inp2 = torch.empty(other_shape, dtype=dtype, device=flag_gems.device).uniform_(
        0.5, 1.0
    )
    ref_inp1 = to_reference(inp1, True)
    ref_inp2 = to_reference(inp2)

    ref_out = ref_fmod(ref_inp1, ref_inp2)
    res_out = flag_gems.fmod_tensor(inp1, inp2)
    gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor_noncontig(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.where(other == 0, torch.ones_like(other), other)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.clone(), True)
    ref_other = utils.to_reference(other, True)

    ref_out = ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor(noncontig, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
def test_fmod_tensor_int_broadcast(dtype):
    # Broadcast on the integer path: the divisor is an expanded view of a
    # smaller tensor.
    shape_a = (16, 128, 64, 60)
    inp = utils.randint_in_range(shape_a, dtype).to(flag_gems.device)
    other = utils.randint_in_range((60,), dtype, low=1, high=7).to(flag_gems.device)
    other = other.expand(shape_a)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = torch.fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor(inp, other)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
def test_fmod_tensor_int_zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
        res_out = flag_gems.fmod_tensor(inp, torch.ones_like(inp))
        assert res_out.numel() == 0


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor_special_values(dtype):
    # Special-value payload: nan stays nan, ±inf mod anything stays inf/nan,
    # signed zero maps to itself.
    values = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(
        [1.5, 1.5, 1.5, 1.5, 1.5], dtype=dtype, device=flag_gems.device
    )
    ref_values = utils.to_reference(values, True)
    ref_other = utils.to_reference(other, True)

    ref_out = ref_fmod(ref_values, ref_other)
    res_out = flag_gems.fmod_tensor(values, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@_SKIP_ASCEND_UNSUPPORTED_FMOD
@pytest.mark.fmod_tensor
@pytest.mark.parametrize("dtype", utils.BOOL_TYPES)
def test_fmod_tensor_bool_rejects(dtype):
    # ATen has no fmod kernel for bool tensors ("fmod_cuda" not implemented
    # for 'Bool'); FlagGems mirrors that instead of silently returning 0.
    inp = torch.tensor([True, False], device=flag_gems.device)
    other = torch.tensor([True, True], device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        flag_gems.fmod_tensor(inp, other)


@pytest.mark.fmod_scalar
@pytest.mark.fmod_scalar_
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("divisor", [-0.999, 0.1001])
def test_fmod_scalar_reference_rounding_before_widening(dtype, divisor):
    values = torch.tensor(
        [
            -3.0,
            -2.0,
            -1.0,
            -0.99609375,
            -0.0,
            0.0,
            0.99609375,
            1.0,
            1.4765625,
            2.0,
            2.34375,
            4.99609375,
        ],
        dtype=dtype,
    )
    rounded = torch.tensor(
        divisor, dtype=utils._reference_fmod_scalar_dtype(values, dtype)
    ).double()
    expected = torch.fmod(values.double(), rounded).to(dtype)
    gold = ref_fmod(values.double(), divisor, scalar_dtype=dtype).to(dtype)
    utils.gems_assert_equal(gold, expected)
    candidate = values.to(flag_gems.device)
    utils.gems_assert_equal(flag_gems.fmod_scalar(candidate, divisor), expected)
    if flag_gems.vendor_name != "ascend":
        assert flag_gems.fmod_scalar_(candidate, divisor) is candidate
        utils.gems_assert_equal(candidate, expected)


@pytest.mark.fmod_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dispatch")
@pytest.mark.parametrize(
    "dtype, divisor",
    [
        (torch.float32, -0.999),
        (torch.float32, 0.0),
        (torch.float64, 0.1),
        (torch.int32, -3),
        (torch.int16, 2.5),
        (torch.uint8, 3),
    ],
)
def test_ascend_fmod_scalar_view(dtype, divisor):
    assert flag_gems.fmod_scalar.__module__.endswith("_ascend.ops.fmod_scalar")
    values = torch.arange(514).reshape(2, 257).to(dtype)
    if dtype != torch.uint8:
        values[0].neg_()
    x = values.to(flag_gems.device)
    expected = torch.fmod(values.t(), divisor)
    result = flag_gems.fmod_scalar(x.t(), divisor)
    assert result.data_ptr() != x.data_ptr()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(x.cpu(), values)


@pytest.mark.fmod_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dispatch")
def test_ascend_fmod_scalar_special_values():
    values = torch.tensor(
        [-float("inf"), -4.0, -0.0, 0.0, 4.0, float("inf"), float("nan")]
    )
    x = values.to(flag_gems.device)
    for divisor in (2.0, -3.0, float("inf"), float("nan")):
        result = flag_gems.fmod_scalar(x, divisor).cpu()
        expected = torch.fmod(values, divisor)
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(result[zeros].signbit(), expected[zeros].signbit())

    empty = torch.empty((3, 0), device=flag_gems.device, dtype=torch.int32)
    assert flag_gems.fmod_scalar(empty, 0).shape == empty.shape
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        flag_gems.fmod_scalar(empty.new_ones(1), 0)


@pytest.mark.fmod_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend promotion")
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8, torch.bool])
def test_ascend_fmod_scalar_promoted_double(dtype):
    values = torch.tensor([2**30 + 1, -(2**30 + 1), 0, 255]).to(dtype)
    divisor = 3.0000000000001
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        expected = torch.fmod(values, divisor)
        actual = flag_gems.fmod_scalar(values.to(flag_gems.device), divisor)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.set_default_dtype(previous)
