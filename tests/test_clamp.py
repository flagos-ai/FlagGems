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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _reference_scalar_clamp(inp, mini, maxi):
    # PyTorch specifies that the value of ``max`` is used when ``min > max``.
    # CPU vectorized kernels (and MUSA eager) return the other bound for
    # inverted scalar bounds once the tensor is wide enough, so spell out the
    # documented result explicitly instead of relying on the reference kernel.
    if mini is not None and maxi is not None and mini > maxi:
        return torch.full_like(inp, maxi)
    return torch.clamp(inp, min=mini, max=maxi)


@pytest.mark.clamp
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", utils.SCALARS)
@pytest.mark.parametrize("mini", utils.SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clamp(shape, maxi, mini, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = utils.to_reference(inp)

    ref_out = _reference_scalar_clamp(ref_inp, mini, maxi)
    res_out = flag_gems.clamp(inp, mini=mini, maxi=maxi)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.clamp_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", utils.SCALARS)
@pytest.mark.parametrize("mini", utils.SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clamp_(shape, maxi, mini, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = utils.to_reference(inp.clone())

    ref_out = _reference_scalar_clamp(ref_inp, mini, maxi)
    res_out = flag_gems.clamp_(inp, mini=mini, maxi=maxi)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.clamp
@pytest.mark.clamp_
@pytest.mark.parametrize("shape", [(2, 19, 7), (256,), (1024, 1024)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_clamp_inverted_scalar_bounds(shape, dtype):
    """Inverted scalar bounds keep the documented ``max`` value (Issue #8583)."""
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    mini, maxi = 0.001, -0.999
    expected = torch.full_like(ref_inp, maxi)

    actual = flag_gems.clamp(inp, mini=mini, maxi=maxi)
    utils.gems_assert_equal(actual, expected)

    inp_copy = inp.clone()
    actual_inplace = flag_gems.clamp_(inp_copy, mini=mini, maxi=maxi)
    utils.gems_assert_equal(actual_inplace, expected)


def _reference_fp64_clamp_bounds(inp, lower, upper):
    # Match the ATen scalar path: numeric ties retain the earlier operand,
    # including its zero sign. Older CPU vector paths differ by architecture.
    if any(bound is not None and math.isnan(bound) for bound in (lower, upper)):
        return torch.full_like(inp, math.nan)

    def clamp(value):
        if lower is not None and value < lower:
            value = lower
        if upper is not None and value > upper:
            value = upper
        return value

    values = [clamp(value) for value in inp.reshape(-1).tolist()]
    return torch.tensor(values, dtype=inp.dtype).reshape(inp.shape)


@pytest.mark.clamp
@pytest.mark.clamp_min
@pytest.mark.clamp_max
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Tests the Ascend FP64 Scalar path"
)
@pytest.mark.parametrize(
    "lower,upper",
    [
        (None, -0.0),
        (0.0, None),
        (16777217, 16777219),
        (1.0, -1.0),
        (float("-inf"), float("inf")),
        (float("nan"), None),
        (None, float("nan")),
        (float("nan"), 1.0),
        (-1.0, float("nan")),
    ],
)
def test_ascend_fp64_scalar_clamp_and_grad(lower, upper):
    values = [
        float("-inf"),
        -1.0,
        -0.0,
        0.0,
        1.0,
        16777217.0,
        16777218.0,
        16777219.0,
        float("inf"),
        float("nan"),
        -1.0e-300,
        1.0e-300,
    ]
    base = torch.tensor(values, dtype=torch.float64).reshape(4, 3)
    inp = base.to(flag_gems.device).t().requires_grad_()
    ref_inp = base.t().requires_grad_()
    assert inp.stride() == ref_inp.stride()
    if lower is None:
        aten_ref = torch.clamp_max(ref_inp, upper)
        actual = flag_gems.clamp_max(inp, upper)
    elif upper is None:
        aten_ref = torch.clamp_min(ref_inp, lower)
        actual = flag_gems.clamp_min(inp, lower)
    else:
        aten_ref = torch.clamp(ref_inp, min=lower, max=upper)
        actual = flag_gems.clamp(inp, lower, upper)
    expected = _reference_fp64_clamp_bounds(ref_inp.detach(), lower, upper)
    utils.gems_assert_equal(actual, expected, equal_nan=True)
    finite_values = ~torch.isnan(expected)
    utils.gems_assert_equal(
        actual.cpu()[finite_values].view(torch.int64),
        expected[finite_values].view(torch.int64),
    )
    assert actual.shape == expected.shape
    assert actual.stride() == aten_ref.stride()

    grad = torch.arange(-6, 6, dtype=torch.float64).reshape(4, 3).t()
    (expected_grad,) = torch.autograd.grad(aten_ref, ref_inp, grad)
    (actual_grad,) = torch.autograd.grad(actual, inp, grad.to(inp.device))
    utils.gems_assert_equal(actual_grad, expected_grad)


@pytest.mark.clamp_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Tests the Ascend FP64 Scalar path"
)
@pytest.mark.parametrize("negative", [False, True])
def test_ascend_fp64_scalar_clamp_inplace_alias(negative):
    ref = torch.arange(-14, 14, dtype=torch.float64).reshape(4, 7)
    storage = ref.to(flag_gems.device)
    ref = ref.clone()
    tensor = storage[:, 1:6:2].t()
    ref_tensor = ref[:, 1:6:2].t()
    if negative:
        tensor = tensor._neg_view()
        ref_tensor = ref_tensor._neg_view()
    ref_tensor.copy_(_reference_fp64_clamp_bounds(ref_tensor, -0.0, 0.0))

    returned = flag_gems.clamp_(tensor, -0.0, 0.0)
    assert returned is tensor
    assert tensor.is_neg() == negative
    assert tensor.stride() == ref_tensor.stride()
    utils.gems_assert_equal(storage.cpu().view(torch.int64), ref.view(torch.int64))


@pytest.mark.clamp
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Tests the Ascend FP64 Scalar path"
)
@pytest.mark.parametrize("lower_is_nan", [False, True])
def test_ascend_fp64_clamp_lone_nan_bound(lower_is_nan):
    lower, upper = (float("nan"), None) if lower_is_nan else (None, float("nan"))
    src = torch.tensor([-0.0, 0.0, 1.0, float("inf")], dtype=torch.float64)
    inp = src.to(flag_gems.device).requires_grad_()
    ref = src.clone().requires_grad_()
    actual = flag_gems.clamp(inp, lower, upper)
    expected = torch.clamp(ref, min=lower, max=upper)
    # The one-bound ATen scalar comparison with NaN preserves the input.
    # Old CPU vector min/max can return NaN instead.
    utils.gems_assert_equal(actual.cpu().view(torch.int64), src.view(torch.int64))
    (actual_grad,) = torch.autograd.grad(actual, inp, torch.ones_like(inp))
    (expected_grad,) = torch.autograd.grad(expected, ref, torch.ones_like(ref))
    utils.gems_assert_equal(actual_grad, expected_grad)


@pytest.mark.clamp_tensor
@pytest.mark.clamp_tensor_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 Tensor bounds"
)
@pytest.mark.parametrize("which", ["lower", "upper", "both"])
@pytest.mark.parametrize("inplace", [False, True])
def test_ascend_fp64_tensor_clamp(which, inplace):
    source = (
        torch.tensor(
            [16777218.0, -0.0, -1.0, 1.0, -float("inf"), float("nan")],
            dtype=torch.float64,
        )
        .reshape(2, 3)
        .t()
    )
    lower = torch.tensor([16777217.0, -1.0], dtype=source.dtype)
    upper = torch.tensor([[16777219.0], [-0.0], [float("nan")]], dtype=source.dtype)
    if inplace:
        lower = lower.expand_as(source).clone()
        upper = upper.expand_as(source).clone()
    lo = lower if which != "upper" else None
    hi = upper if which != "lower" else None
    expected = torch.clamp(source, min=lo, max=hi)
    storage = source.neg().contiguous().to(flag_gems.device)
    inp = storage._neg_view()
    lo_dev = None if lo is None else lo.neg().to(flag_gems.device)._neg_view()
    hi_dev = None if hi is None else hi.to(flag_gems.device)
    if inplace:
        actual = flag_gems.clamp_tensor_(inp, mini=lo_dev, maxi=hi_dev)
        assert actual is inp and actual.is_neg()
        utils.gems_assert_equal(storage.cpu(), expected.neg(), equal_nan=True)
    else:
        actual = flag_gems.clamp_tensor(inp, mini=lo_dev, maxi=hi_dev)
        utils.gems_assert_equal(storage.cpu(), source.neg(), equal_nan=True)
    utils.gems_assert_equal(actual, expected, equal_nan=True)


@pytest.mark.clamp
@pytest.mark.clamp_min
@pytest.mark.clamp_max
@pytest.mark.clamp_tensor
@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_clamp_preserves_wide_values(dtype):
    if dtype == torch.float64 and flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if dtype == torch.float64 and flag_gems.vendor_name == "enflame":
        pytest.skip("enflame GCU replaces float64 storage with float32")
    ref = torch.tensor([16777217, 16777219], dtype=dtype)
    inp = ref.to(flag_gems.device)
    low, high = 0, 2**30
    failures = []
    for name, actual, expected in [
        ("clamp", flag_gems.clamp(inp, low, high), torch.clamp(ref, low, high)),
        ("clamp_min", flag_gems.clamp_min(inp, low), torch.clamp_min(ref, low)),
        ("clamp_max", flag_gems.clamp_max(inp, high), torch.clamp_max(ref, high)),
        (
            "clamp_tensor",
            flag_gems.clamp_tensor(
                inp,
                torch.tensor(low, device=inp.device, dtype=dtype),
                torch.tensor(high, device=inp.device, dtype=dtype),
            ),
            torch.clamp(ref, low, high),
        ),
    ]:
        try:
            if dtype == torch.int64:
                utils.gems_assert_equal(actual, expected)
            else:
                utils.gems_assert_close(actual, expected, dtype)
                # Default FP64 tolerance at this magnitude alone can miss
                # FP32 rounding of the original integer-valued inputs.
                utils.gems_assert_equal(
                    actual.cpu().round().to(torch.int64),
                    expected.round().to(torch.int64),
                )
        except AssertionError as exc:
            provider = getattr(flag_gems, name).__module__
            failures.append(
                f"flag_gems.{name} ({flag_gems.vendor_name}: {provider}): {exc}"
            )
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)


@pytest.mark.clamp_max
@pytest.mark.parametrize("value", [65505.0, 1e5, -1e5])
def test_clamp_scalar_checks_finite_overflow(value):
    ref = torch.tensor([65504.0], dtype=torch.float16)
    with pytest.raises(RuntimeError):
        torch.clamp_max(ref, value)
    with pytest.raises(RuntimeError):
        flag_gems.clamp_max(ref.to(flag_gems.device), value)


@pytest.mark.clamp_max_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend scalar clamp validation"
)
@pytest.mark.parametrize("size", [0, 1])
@pytest.mark.parametrize("value", [65505.0, 1e5, -1e5])
def test_ascend_clamp_max_inplace_checks_finite_overflow(size, value):
    ref = torch.full((size,), 65504.0, dtype=torch.float16)
    x = ref.to(flag_gems.device)
    with pytest.raises(RuntimeError):
        ref.clone().clamp_max_(value)
    with pytest.raises(RuntimeError, match="overflow"):
        flag_gems.clamp_max_(x, value)
    utils.gems_assert_equal(x.cpu(), ref)
