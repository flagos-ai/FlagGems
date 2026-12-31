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

# The Ascend backend cannot lower the fmod kernels (MLIRCompilationError);
# tools/ascend-daily-op-blacklist.txt already excludes this file from daily
# runs, so apply the same exclusion on per-PR backend CI.
pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="fmod kernels fail to lower on Ascend (MLIRCompilationError)",
)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# fmod only supports float32 due to integer division semantics
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_fmod_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    ref_inp1 = utils.to_reference(inp.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.fmod_(ref_inp2)
    res_out = flag_gems.fmod_tensor_(inp, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, atol=2.0)
    utils.gems_assert_close(inp, ref_out, dtype, atol=2.0)

    for d in inp2.flatten()[:2]:
        ref_d = utils.to_reference(d, False)
        ref_inp1 = utils.to_reference(inp.clone(), False)
        ref_out = ref_inp1.fmod_(ref_d)
        res_out = flag_gems.fmod_tensor_(inp.clone(), d)
        utils.gems_assert_close(res_out, ref_out, dtype, atol=2.0)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fmod__byte(shape, dtype):
    # ATen fmod_ accepts integer dtypes; the result is the C-style truncated
    # remainder. Positive divisors keep CPU and CUDA references identical.
    inp = utils.randint_in_range(shape, dtype, low=1, high=100).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.fmod_(3)
    res_out = flag_gems.fmod_(inp, 3)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fmod__byte_tensor(shape, dtype):
    # Tensor divisor path on integer inputs.
    inp = utils.randint_in_range(shape, dtype, low=1, high=100).to(flag_gems.device)
    inp2 = utils.randint_in_range(shape, dtype, low=1, high=7).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp.fmod_(ref_inp2)
    res_out = flag_gems.fmod_tensor_(inp, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)


# ---------------------------------------------------------------------------
# Spec grid: value-range coverage crossed with shapes and dtypes (tensor-tensor
# and tensor-scalar entries), broadcast views, non-contiguous layouts, fp8
# (fp32-upcast reference), and the integer/bool error paths.
# ---------------------------------------------------------------------------

FMOD_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

FMOD_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]

# Type 5 params: bool, int (positive/negative/zero + boundary), float
# (positive/negative/0.0 + nan/inf boundaries).
FMOD_SCALAR_PARAMS = [
    ("bool_true", True),
    ("bool_false", False),
    ("int_pos", 3),
    ("int_neg", -3),
    ("int_zero", 0),
    ("int_boundary", 2**24 + 1),
    ("float_pos", 2.5),
    ("float_neg", -2.5),
    ("float_zero", 0.0),
    ("float_nan", float("nan")),
    ("float_inf", float("inf")),
    ("float_neg_inf", float("-inf")),
]

# Integer fmod by zero has no defined GPU result. Keep zero in the floating
# scalar cases, where NaN is the defined result.
FMOD_NONZERO_INT_SCALAR_PARAMS = [
    case for case in FMOD_SCALAR_PARAMS if isinstance(case[1], int) and case[1] != 0
]


def _make_fmod_input(dtype, shape, low, high):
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


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod__range_tt(shape, dtype, value_range):
    # Tensor-tensor in-place over the five spec value ranges; a zero divisor
    # would be UB in ATen, so the divisor is clamped away from 0.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and (
            (
                dtype in (torch.float32, torch.bfloat16)
                and value_range[0] in ("[-1,1]", "[-1,0]", "[0,max]", "[min,0]")
            )
            or (dtype == torch.float16 and value_range[0] in ("[0,max]", "[min,0]"))
        )
    ):
        pytest.skip(
            "enflame device-side ATen torch.fmod returns wrong remainders for "
            "large-magnitude quotients; the exact remainder matches --ref cpu"
        )
    _, low, high = value_range
    inp = _make_fmod_input(dtype, shape, low, high)
    # The divisor comes from a fixed positive range, independent of the
    # dividend range, so it never inverts and never hits 0.
    other = _make_fmod_input(dtype, shape, 0.25, None)
    other = torch.where(other == 0, torch.ones_like(other), other)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_(inp, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod__range_scalar(shape, dtype, value_range):
    # Tensor-scalar in-place: the divisor 2.5 stays away from 0 on every range.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype in (torch.float32, torch.bfloat16)
        and value_range[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame device-side ATen torch.fmod returns wrong remainders for "
            "large-magnitude quotients; the exact remainder matches --ref cpu"
        )
    _, low, high = value_range
    inp = _make_fmod_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = utils.ref_fmod(ref_inp, 2.5)
    res_out = flag_gems.fmod_(inp, 2.5)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod__range_fp8(shape, dtype, value_range):
    # FP8 has no ATen fmod kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype == torch.float8_e5m2
        and value_range[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame device-side ATen torch.fmod returns wrong remainders for "
            "the e5m2 full magnitude range; the fp32 reference matches --ref cpu"
        )
    _, low, high = value_range
    inp = _make_fmod_input(dtype, shape, low, high)
    other = _make_fmod_input(dtype, shape, 0.5, 4.0)
    snapshot = inp.float().clone()
    other_f = other.float()

    res_out = flag_gems.fmod_(inp, other)
    ref_out = utils.ref_fmod(snapshot, other_f).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("param", FMOD_SCALAR_PARAMS, ids=lambda p: p[0])
def test_fmod__scalar_params(shape, dtype, param):
    # Spec type 5 params: bool/int/float scalars against a float tensor.
    _, name = param
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = utils.ref_fmod(ref_inp, name)
    res_out = flag_gems.fmod_(inp, name)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod__int_range(shape, dtype, value_range):
    # Integer fmod is the C-style truncated remainder; the divisor stays
    # positive so the CPU and CUDA references agree.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.fmod_(7)
    res_out = flag_gems.fmod_(inp, 7)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("param", FMOD_NONZERO_INT_SCALAR_PARAMS, ids=lambda p: p[0])
def test_fmod__int_scalar_params(shape, dtype, param):
    # Integer tensors with the int/bool scalar params: the wrapped-number
    # rule maps an out-of-window scalar into the tensor's dtype.
    _, name = param
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.fmod_(name)
    res_out = flag_gems.fmod_(inp, name)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod__broadcast(shape, dtype):
    # The divisor is an expanded (stride-0) view of a smaller tensor.
    shape_a = shape if shape != () else ()
    if shape_a == ():
        inp = torch.randn((), dtype=dtype, device=flag_gems.device)
        other = torch.randn((), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
        other = torch.randn(shape_a[-1:], dtype=dtype, device=flag_gems.device)
    other = torch.where(other == 0, torch.ones_like(other), other).expand(shape_a)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_(inp, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod__noncontig(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.where(other == 0, torch.ones_like(other), other)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.clone(), True)
    ref_other = utils.to_reference(other, True)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_(noncontig, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(noncontig, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod__zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        res_out = flag_gems.fmod_(inp, 3)
        assert res_out.numel() == 0


@pytest.mark.fmod_
@pytest.mark.parametrize(
    "dtype", utils.BYTE_DTYPES + utils.INT_DTYPES + utils.BOOL_TYPES
)
def test_fmod__bool_rejects(dtype):
    # ATen has no fmod kernel for bool tensors ("fmod_cuda" not implemented
    # for 'Bool'); FlagGems mirrors that instead of silently returning 0.
    if dtype != torch.bool:
        pytest.skip("only the bool dtype exercises the rejection path")
    inp = torch.tensor([True, False], device=flag_gems.device)
    other = torch.tensor([True, True], device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        flag_gems.fmod_(inp, other)
    with pytest.raises(NotImplementedError):
        flag_gems.fmod_tensor_(inp, other)


# ---------------------------------------------------------------------------
# fmod_tensor_ (in-place tensor-tensor): spec-grid range coverage on the
# tensor-tensor path. fmod_ itself is covered above; fmod_tensor_ shares the
# fmod.py tensor-tensor kernel with fmod_tensor.
# ---------------------------------------------------------------------------


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod_tensor__range(shape, dtype, value_range):
    # Tensor-tensor in-place: both inputs are tensors; the divisor is clamped
    # away from 0 so the C-UB contract is not exercised here.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and (
            (
                dtype in (torch.float32, torch.bfloat16)
                and value_range[0] in ("[-1,1]", "[-1,0]", "[0,max]", "[min,0]")
            )
            or (dtype == torch.float16 and value_range[0] in ("[0,max]", "[min,0]"))
        )
    ):
        pytest.skip(
            "enflame device-side ATen torch.fmod returns wrong remainders for "
            "large-magnitude quotients; the exact remainder matches --ref cpu"
        )
    _, low, high = value_range
    inp = _make_fmod_input(dtype, shape, low, high)
    # The divisor comes from a fixed positive range, independent of the
    # dividend range, so it never inverts and never hits 0.
    other = _make_fmod_input(dtype, shape, 0.25, None)
    other = torch.where(other == 0, torch.ones_like(other), other)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor_(inp, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod_tensor__range_fp8(shape, dtype, value_range):
    # FP8 has no ATen fmod kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype == torch.float8_e5m2
        and value_range[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame device-side ATen torch.fmod returns wrong remainders for "
            "the e5m2 full magnitude range; the fp32 reference matches --ref cpu"
        )
    _, low, high = value_range
    inp = _make_fmod_input(dtype, shape, low, high)
    other = _make_fmod_input(dtype, shape, 0.5, 4.0)
    snapshot = inp.float().clone()
    other_f = other.float()

    res_out = flag_gems.fmod_tensor_(inp, other)
    ref_out = utils.ref_fmod(snapshot, other_f).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", FMOD_VALUE_RANGES)
def test_fmod_tensor__int_range(shape, dtype, value_range):
    # Integer tensor-tensor in-place: the C-style truncated remainder, with
    # the divisor clamped away from 0.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    other = utils.randint_in_range(shape, dtype, low=1, high=7).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = ref_inp.fmod_(ref_other)
    res_out = flag_gems.fmod_tensor_(inp, other)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor__noncontig(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.where(other == 0, torch.ones_like(other), other)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.clone(), True)
    ref_other = utils.to_reference(other, True)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor_(noncontig, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(noncontig, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("shape", FMOD_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor__broadcast(shape, dtype):
    # The divisor is an expanded (stride-0) view of a smaller tensor.
    if shape == ():
        inp = torch.randn((), dtype=dtype, device=flag_gems.device)
        other = torch.randn((), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        other = torch.randn(shape[-1:], dtype=dtype, device=flag_gems.device)
    other = torch.where(other == 0, torch.ones_like(other), other).expand(shape)
    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor_(inp, other)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.INT_DTYPES)
def test_fmod_tensor__int_zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
        res_out = flag_gems.fmod_tensor_(inp, torch.ones_like(inp))
        assert res_out.numel() == 0


@pytest.mark.fmod_tensor_
@pytest.mark.parametrize("dtype", utils.BOOL_TYPES)
def test_fmod_tensor__bool_rejects(dtype):
    # ATen has no fmod kernel for bool tensors ("fmod_cuda" not implemented
    # for 'Bool'); FlagGems mirrors that instead of silently returning 0.
    inp = torch.tensor([True, False], device=flag_gems.device)
    other = torch.tensor([True, True], device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        flag_gems.fmod_tensor_(inp, other)


@pytest.mark.fmod_
@pytest.mark.skipif(
    flag_gems.fmod_ is not flag_gems.ops.fmod_,
    reason="requires the generic fmod_ implementation",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod__cpu_0dim_tensor(dtype):
    inp = torch.tensor(
        [[-2.5, -0.75, 0.5], [1.25, 2.75, -3.5]],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(1.5, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_(inp, other)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod_tensor_
@pytest.mark.skipif(
    flag_gems.fmod_tensor_ is not flag_gems.ops.fmod_tensor_,
    reason="requires the generic fmod_tensor_ implementation",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fmod_tensor__cpu_0dim_tensor(dtype):
    inp = torch.tensor(
        [[-2.5, -0.75, 0.5], [1.25, 2.75, -3.5]],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(1.5, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_out = utils.ref_fmod(ref_inp, ref_other)
    res_out = flag_gems.fmod_tensor_(inp, other)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.fmod_
@pytest.mark.fmod_tensor_
@pytest.mark.skipif(
    flag_gems.fmod_ is not flag_gems.ops.fmod_
    or flag_gems.fmod_tensor_ is not flag_gems.ops.fmod_tensor_,
    reason="requires the generic fmod_ implementation",
)
def test_fmod_inplace_cpu_scalar_destination_stays_on_cpu():
    destination = torch.tensor(3.0)
    other = torch.ones((), device=flag_gems.device)
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.fmod_(destination, other)
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.fmod_tensor_(destination, other)
    utils.gems_assert_equal(destination, torch.tensor(3.0))
