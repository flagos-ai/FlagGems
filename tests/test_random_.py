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

"""Accuracy tests for ``aten::random_`` and its ``from``/``to`` overloads.

``random_`` is a sampler, so there is no element-wise reference to compare
against. The tests instead pin down the two things a caller relies on:

* the *support*: every sample is an integer inside the exact interval ATen
  documents for that overload and dtype, including the mantissa-limited
  interval the floating-point overloads use and the rounding-adjusted
  endpoints of ``[from, to)``;
* the *distribution*: samples are uniform over that interval (mean, variance
  and complete coverage of a small interval), and the requests ATen rejects
  raise an error here too.

Where it is meaningful, the sampled moments are also compared against a native
run over the same interval.
"""

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Size used by the statistical tests. Large enough that the standard error of
# the mean stays well below the tolerances below, small enough to stay fast.
SAMPLE_SIZE = 1 << 20

# Discrete intervals whose exact mean/variance are known analytically.
STATISTICAL_INTERVALS = [(-5, 5), (0, 10), (0, 100), (-3, 7), (1, 21)]

# ``std::numeric_limits<T>::digits``: the no-argument float overload samples
# ``[0, 2**digits]`` so that every drawn value is exactly representable.
_DIGITS = {torch.float16: 11, torch.bfloat16: 8, torch.float32: 24, torch.float64: 53}


def _sample(size, dtype, low=None, high=None, bare=False):
    """Draw ``size`` samples through the FlagGems implementation, in place."""
    x = torch.empty(size, dtype=dtype, device=flag_gems.device)
    if bare:
        flag_gems.random_(x)
    elif low is None:
        flag_gems.random_to_(x, high)
    else:
        flag_gems.random_from_(x, low, high)
    return x


def _assert_integer_interval(x, low, high):
    """Every sample is an integer in ``[low, high)``."""
    values = utils.to_reference(x.detach(), upcast=True)
    assert torch.isfinite(values).all(), "random_ produced a non-finite sample"
    assert bool((values == values.floor()).all()), "samples are not integral"
    assert bool((values >= low).all()), f"sample below {low}"
    assert bool((values < high).all()), f"sample at or above {high}"


def _assert_uniform_moments(x, low, high, rtol=0.02):
    """Compare the sample mean/variance with the discrete-uniform ones."""
    values = utils.to_reference(x.detach(), upcast=True)
    expected_mean = (low + high - 1) / 2.0
    expected_var = ((high - low) ** 2 - 1) / 12.0
    count = values.numel()

    mean = values.mean().item()
    var = values.var(unbiased=False).item()
    mean_stderr = math.sqrt(expected_var / count) + 1e-12
    var_stderr = math.sqrt(2.0 / count) * expected_var + 1e-12

    assert abs(mean - expected_mean) < 6 * mean_stderr + rtol * abs(
        expected_mean
    ), f"mean {mean} differs from {expected_mean} for [{low}, {high})"
    assert (
        abs(var - expected_var) < 6 * var_stderr + rtol * expected_var
    ), f"variance {var} differs from {expected_var} for [{low}, {high})"


@pytest.mark.random_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_float_default_range(shape, dtype):
    """No arguments: floats sample ``[0, 2**mantissa]``, all exactly representable."""
    x = _sample(shape, dtype, bare=True)

    digits = _DIGITS[dtype]
    _assert_integer_interval(x, 0, 2**digits + 1)
    assert x.max().item() > 0, "the whole tensor was filled with zeros"


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_random_integer_default_range(dtype):
    """No arguments: integers sample ``[0, dtype_max]``."""
    x = _sample(1 << 18, dtype, bare=True)

    if dtype == torch.int64:
        # The dtype already bounds the upper end at 2**63 - 1.
        # Check the lower bound directly in int64 to keep all sample bits.
        assert bool((x >= 0).all())
        assert x.max().item() > 2**60
    else:
        _assert_integer_interval(x, 0, int(torch.iinfo(dtype).max) + 1)


@pytest.mark.random_
@utils._SKIP_FP64
def test_random_float64_default_range():
    """``float64`` samples ``[0, 2**53]`` exactly."""
    x = _sample(1 << 20, torch.float64, bare=True)

    _assert_integer_interval(x, 0, 2**53 + 1)


@pytest.mark.random_
def test_random_bool_default_range():
    """``bool`` without arguments is a fair coin."""
    x = _sample(1 << 18, torch.bool, bare=True)

    fraction = x.float().mean().item()
    assert abs(fraction - 0.5) < 0.01, f"bool mean {fraction} is not ~0.5"


@pytest.mark.random_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("low,high", STATISTICAL_INTERVALS)
def test_random_float_bounded(shape, dtype, low, high):
    """``[from, to)`` is honoured exactly for every float dtype."""
    x = _sample(shape, dtype, low, high)

    _assert_integer_interval(x, low, high)
    _assert_uniform_moments(x, low, high)


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
@pytest.mark.parametrize("low,high", [(-5, 5), (0, 10), (-3, 7)])
def test_random_integer_bounded(dtype, low, high):
    """``[from, to)`` is honoured exactly for integer dtypes."""
    x = _sample(1 << 18, dtype, low, high)

    _assert_uniform_moments(x, low, high)
    values = x.detach().to(torch.int64)
    assert bool((values >= low).all())
    assert bool((values < high).all())


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_float_to_only(dtype):
    """``random_(to)`` samples ``[0, to)``."""
    x = _sample(SAMPLE_SIZE, dtype, high=10)

    _assert_integer_interval(x, 0, 10)
    _assert_uniform_moments(x, 0, 10)


@pytest.mark.random_
def test_random_covers_every_value_of_small_interval():
    """A small interval must be covered completely, with no gaps or skew."""
    x = _sample(SAMPLE_SIZE, torch.int32, 0, 1000)

    counts = torch.bincount(x.to(torch.int64), minlength=1000)
    assert counts.numel() == 1000 and bool((counts > 0).all())

    expected = SAMPLE_SIZE / 1000
    chi2 = (((counts - expected) ** 2) / expected).sum().item()
    # 999 degrees of freedom: the 99.9% quantile is ~1130.
    assert chi2 < 1200, f"chi-square {chi2} rejects uniformity over [0, 1000)"


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_matches_reference_moments(dtype):
    """The sampled moments agree with a native run over the same interval."""
    low, high = -50, 50
    res = _sample(SAMPLE_SIZE, dtype, low, high)
    # The native Ascend float overload has different sampling semantics.
    ref_device = (
        "cpu"
        if utils.TO_CPU
        or flag_gems.vendor_name == "ascend"
        or flag_gems.vendor_name == "enflame"
        else res.device
    )
    ref = torch.empty_like(res, device=ref_device).random_(low, high)

    res_f = utils.to_reference(res.detach().to(ref.device), upcast=True)
    ref_f = utils.to_reference(ref, upcast=True)
    expected_var = ((high - low) ** 2 - 1) / 12.0
    mean_stderr = math.sqrt(2 * expected_var / SAMPLE_SIZE)

    assert abs(res_f.mean().item() - ref_f.mean().item()) < 8 * mean_stderr
    assert abs(res_f.var(unbiased=False).item() - ref_f.var(unbiased=False).item()) < (
        8 * math.sqrt(2.0 / SAMPLE_SIZE) * expected_var
    )


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_float_endpoints_are_rounded(dtype):
    """Float endpoints are pulled inside the interval they can represent.

    ATen moves ``to`` down to the nearest value the dtype represents exactly,
    so a sample never rounds up onto the exclusive upper bound.
    """
    if (
        flag_gems.vendor_name == "enflame"
        and dtype == torch.float32
        and not utils.TO_CPU
        and not utils.fp64_is_supported
    ):
        pytest.skip(
            "enflame has no fp64 so to_reference(upcast=True) stays float32 "
            "and cannot represent the 2**24 + 1 endpoint boundary; "
            "passes under --ref cpu"
        )
    digits = _DIGITS[dtype]
    high = 2**digits + 1
    x = _sample(1 << 16, dtype, 0, high)

    _assert_integer_interval(x, 0, high)
    assert x.max().item() < high


@pytest.mark.random_
def test_random_int32_full_int32_interval():
    """A 2**32-wide interval needs the 64-bit word and still covers it."""
    x = _sample(1 << 20, torch.int32, -(2**31), 2**31)

    values = x.detach().to(torch.int64)
    assert bool((values >= -(2**31)).all())
    assert bool((values < 2**31).all())
    # Both halves of the signed range are visited.
    assert bool((values < 0).any()) and bool((values >= 0).any())


@pytest.mark.random_
def test_random_int64_wide_interval():
    """Intervals wider than ``2**32`` stay uniform and in range."""
    x = _sample(1 << 20, torch.int64, 0, 2**40)

    values = utils.to_reference(x.detach())
    assert bool((values >= 0).all())
    assert bool((values < 2**40).all())
    # The mean of U[0, 2**40) is 2**39; allow a generous relative tolerance.
    assert (
        abs(utils.to_reference(values, upcast=True).mean().item() - 2**39)
        < 0.02 * 2**39
    )


@pytest.mark.random_
def test_random_int64_full_int64_interval():
    """The whole int64 interval draws unrestricted signed values."""
    x = _sample(1 << 20, torch.int64, -(2**63), 2**63)

    assert bool((x < 0).any()) and bool((x > 0).any())


@pytest.mark.random_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_rejects_inverted_interval(dtype):
    """``from >= to`` is rejected before anything is written."""
    x = torch.empty(8, dtype=dtype, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="less than 'to'"):
        flag_gems.random_from_(x, 5, 3)
    with pytest.raises(RuntimeError, match="less than 'to'"):
        flag_gems.random_to_(x, 0)


@pytest.mark.random_
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16, torch.bool])
def test_random_rejects_out_of_bounds_interval(dtype):
    """Endpoints outside the dtype's range are rejected like ATen does.

    ATen only bounds ``to - 1``, so ``to == dtype_max + 1`` is still legal; one
    step further is not.
    """
    x = torch.empty(8, dtype=dtype, device=flag_gems.device)
    high = 2 if dtype == torch.bool else int(torch.iinfo(dtype).max) + 1
    # ``[0, high)`` is the largest legal interval and is accepted.
    flag_gems.random_to_(x, high)
    # One step wider is rejected.
    with pytest.raises(RuntimeError, match="out of bounds"):
        flag_gems.random_to_(x, high + 1)
    with pytest.raises(RuntimeError, match="out of bounds"):
        flag_gems.random_from_(x, -(high + 1), 0)


@pytest.mark.random_
def test_random_empty_tensor_is_a_no_op():
    """An empty tensor is returned untouched."""
    x = torch.empty(0, device=flag_gems.device)
    out = flag_gems.random_(x)
    assert out is x and out.numel() == 0


@pytest.mark.random_
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_random_non_contiguous_tensor(dtype):
    """Non-contiguous tensors are filled through a staging buffer."""
    base = torch.empty((16, 33), dtype=dtype, device=flag_gems.device)
    view = base.t()
    assert not view.is_contiguous()

    flag_gems.random_from_(view, -10, 10)
    values = utils.to_reference(view.detach(), upcast=True)
    assert bool((values >= -10).all()) and bool((values < 10).all())


@pytest.mark.random_
@pytest.mark.parametrize("size", [1, 3, 7, 1023, 1025, 4097])
def test_random_tail_shapes(size):
    """Sizes that do not fill a whole program still respect the interval."""
    x = _sample(size, torch.int32, 5, 9)
    values = x.detach().to(torch.int64)
    assert values.numel() == size
    assert bool((values >= 5).all()) and bool((values < 9).all())


@pytest.mark.random_
def test_random_consecutive_calls_advance_generator():
    """Back-to-back draws must not replay each other's philox counters."""
    generator = torch.Generator(device=flag_gems.device).manual_seed(2026)
    first = torch.empty(1 << 17, dtype=torch.float32, device=flag_gems.device)
    second = torch.empty(1 << 17, dtype=torch.float32, device=flag_gems.device)

    flag_gems.random_(first, generator=generator)
    flag_gems.random_(second, generator=generator)

    assert not torch.equal(first, second)
    overlap = (first == second).float().mean().item()
    assert overlap < 0.01, f"{overlap:.2%} of the second draw repeats the first"


@pytest.mark.random_
def test_random_wide_interval_consecutive_calls_advance_generator():
    """The wide (two samples per counter) path must advance counters too."""
    generator = torch.Generator(device=flag_gems.device).manual_seed(7)
    draws = []
    for _ in range(3):
        x = torch.empty(1000, dtype=torch.int64, device=flag_gems.device)
        # 2**40 is past the 32-bit word threshold, so the 64-bit path is used.
        flag_gems.random_from_(x, 0, 2**40, generator=generator)
        draws.append(x)

    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            repeats = (draws[i] == draws[j]).sum().item()
            assert repeats == 0, "wide draws replay each other's counters"


@pytest.mark.random_
def test_random_uses_the_supplied_generator():
    """Two generators seeded alike produce the same stream."""

    def draw(seed):
        generator = torch.Generator(device=flag_gems.device).manual_seed(seed)
        x = torch.empty(1000, dtype=torch.float32, device=flag_gems.device)
        flag_gems.random_to_(x, 100, generator=generator)
        return x

    first, second = draw(11), draw(11)
    utils.gems_assert_equal(utils.to_reference(first), utils.to_reference(second))


# ---------------------------------------------------------------------------
# ATen overload variants. ``random_.from`` and ``random_.to`` dispatch through
# dedicated implementations, so each gets its own entry point as well.
# ---------------------------------------------------------------------------


@pytest.mark.random_from_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_from_(shape, dtype):
    """``aten::random_.from`` fills ``[from, to)`` in place."""
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    flag_gems.random_from_(x, 2, 12)

    _assert_integer_interval(x, 2, 12)
    _assert_uniform_moments(x, 2, 12)


@pytest.mark.random_from_
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
        torch.int32,
        torch.int64,
    ],
)
def test_random_from_without_to(dtype):
    """``aten::random_.from`` with ``to=None`` keeps the ``from`` lower bound."""
    x = torch.empty(1 << 18, dtype=dtype, device=flag_gems.device)
    flag_gems.random_from_(x, 4)

    values = utils.to_reference(x.detach(), upcast=True)
    assert bool((values >= 4).all())
    if dtype in _DIGITS:
        assert bool((values <= 2 ** _DIGITS[dtype]).all())
    else:
        assert bool((values <= float(torch.iinfo(dtype).max)).all())


@pytest.mark.random_to_
@pytest.mark.parametrize("shape", utils.DISTRIBUTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_random_to_(shape, dtype):
    """``aten::random_.to`` fills ``[0, to)`` in place."""
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    flag_gems.random_to_(x, 16)

    _assert_integer_interval(x, 0, 16)
    _assert_uniform_moments(x, 0, 16)


@pytest.mark.random_to_
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_random_to_integer(dtype):
    """``aten::random_.to`` honours its upper bound for integer dtypes."""
    x = torch.empty(1 << 18, dtype=dtype, device=flag_gems.device)
    flag_gems.random_to_(x, 24)

    values = x.detach().to(torch.int64)
    assert bool((values >= 0).all()) and bool((values < 24).all())
    _assert_uniform_moments(x, 0, 24)
