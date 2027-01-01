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

import numbers

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

from flag_gems.ops.arange import (  # isort: skip  # noqa: flag_gems_dispatch
    arange as generic_arange,
    arange_start as generic_arange_start,
)

if cfg.QUICK_MODE:
    ARANGE_ENDS = [100]
    ARANGE_DTYPES = [torch.float32]
else:
    ARANGE_ENDS = [10, 100, 1000, 5.0]
    ARANGE_DTYPES = [torch.float32, torch.float16, torch.int64]

# The rule the generic arange took when it was imported, which is the one of the installed torch.
NEW_RULE = generic_arange_start.__globals__["_INT64_FRACTIONAL_LENGTH_IN_DOUBLE"]


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
@pytest.mark.parametrize(
    "dtype", [None, torch.int32, torch.float32] + ([torch.int64] if NEW_RULE else [])
)
def test_arange_start_with_a_length_beyond_every_range(dtype):
    """The length of this range is infinite in double: ATen reports it as an overflow of the size."""
    with pytest.raises(RuntimeError, match="invalid size, possible overflow"):
        flag_gems.arange_start(-1e308, 1e308, 1.0, dtype=dtype, device=flag_gems.device)


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
def test_arange_subclass_of_int_is_an_integer_scalar():
    """ATen takes an instance of a subclass of int as an integer Scalar: for the dtype and for the
    exact length."""

    class Subclass(int):
        pass

    actual = flag_gems.arange_start(Subclass(3), Subclass(7), device=flag_gems.device)
    assert actual.dtype == torch.int64
    utils.gems_assert_equal(actual, torch.arange(3, 7))
    start, end, step = Subclass(2**53 + 1), Subclass(2**53 + 2), Subclass(1)
    actual = flag_gems.arange_start(
        start, end, step, dtype=torch.int64, device=flag_gems.device
    )
    utils.gems_assert_equal(
        actual, torch.arange(2**53 + 1, 2**53 + 2, 1, dtype=torch.int64)
    )


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
def test_arange_registered_integral_is_not_an_integer_scalar():
    """ATen takes an instance of int or of a NumPy integer as an integer Scalar. A class that only
    registers itself with numbers.Integral is not one."""

    class Registered:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    numbers.Integral.register(Registered)
    prepare = generic_arange_start.__globals__["_prepare_arange_args"]
    dtype = prepare(Registered(3), Registered(7), 1, None)[4]
    assert dtype == torch.get_default_dtype()


@pytest.mark.arange
@pytest.mark.parametrize("end", ARANGE_ENDS)
@pytest.mark.parametrize("dtype", ARANGE_DTYPES)
def test_arange(end, dtype):
    res_out = flag_gems.arange(end, dtype=dtype, device=flag_gems.device)
    ref_out = torch.arange(end, dtype=dtype, device="cpu")

    utils.gems_assert_equal(res_out.cpu(), ref_out)


@pytest.mark.arange
@pytest.mark.parametrize("args", [(3.0,), (0.0, 1.0, 0.5), (3.0, -1.0, -0.5)])
def test_arange_default_floating_dtype(args):
    expected = torch.arange(*args)
    result = (
        flag_gems.arange(*args, device=flag_gems.device)
        if len(args) == 1
        else flag_gems.arange_start(*args, device=flag_gems.device)
    )
    assert result.dtype == expected.dtype
    utils.gems_assert_equal(result, expected)


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="FP64 launch ABI on upstream NVIDIA Triton",
)
@pytest.mark.parametrize("use_default_dtype", [False, True])
def test_arange_fp64_scalar_bits(use_default_dtype):
    previous_dtype = torch.get_default_dtype()
    try:
        if use_default_dtype:
            torch.set_default_dtype(torch.float64)
        dtype = None if use_default_dtype else torch.float64
        start = 1.0 + 2.0**-40
        step = 2.0**-42
        end = start + 4 * step
        expected = torch.arange(start, end, step, dtype=dtype)
        result = flag_gems.arange_start(
            start, end, step, dtype=dtype, device=flag_gems.device
        )
        assert result.dtype == torch.float64
        utils.gems_assert_equal(result, expected)
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.arange
@pytest.mark.parametrize(
    "start,end,step,dtype",
    [
        (2**53 + 1, 2**53 + 2, 1, torch.float64),
        (2**53 + 1, 2**53 + 3, 1, torch.float64),
        (2**53 + 1, 2**53 + 2, 1, torch.int64),
        (0, 3, 0.5, torch.int32),
        (2**31 - 1, 2**31 + 3, 1, torch.float32),
        (2**31 - 1, 2**31 + 3, 1, torch.bfloat16),
    ],
)
def test_arange_scalar_conversion_and_length(start, end, step, dtype):
    if dtype == torch.float64 and flag_gems.vendor_name != "nvidia":
        pytest.skip("FP64 launch ABI is checked on the NVIDIA reference backend")
    expected = torch.arange(start, end, step, dtype=dtype)
    actual = flag_gems.arange_start(
        start, end, step, dtype=dtype, device=flag_gems.device
    )
    utils.gems_assert_equal(actual, expected)


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange is not generic_arange
    or flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
def test_arange_numpy_integer():
    """ATen takes a NumPy integer as an integer scalar: for the dtype and for the exact length."""
    utils.gems_assert_equal(flag_gems.arange(np.int64(3)), torch.arange(np.int64(3)))
    start, end = np.int64(2**53 + 1), np.int64(2**53 + 2)
    actual = flag_gems.arange_start(
        start, end, np.int64(1), dtype=torch.int64, device=flag_gems.device
    )
    utils.gems_assert_equal(
        actual, torch.arange(start, end, np.int64(1), dtype=torch.int64)
    )


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
@pytest.mark.parametrize("start,end,step", [(0.1, 5.9, 1.0), (-2.5, 2.5, 1.0)])
def test_arange_int64_with_fractional_bounds(start, end, step):
    # The length is the one torch.arange gives. It changed in torch 2.14: ATen
    # takes it from the fractional bounds there and cut them off to int64 before.
    expected = torch.arange(start, end, step, dtype=torch.int64)
    actual = flag_gems.arange_start(
        start, end, step, dtype=torch.int64, device=flag_gems.device
    )
    utils.gems_assert_equal(actual, expected)


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
def test_arange_int64_with_an_end_beyond_int64():
    """Before torch 2.14 the end is cut off to int64; since then it is not converted."""
    if NEW_RULE:
        expected = torch.arange(0.0, 1e19, 1e18, dtype=torch.int64)
        actual = flag_gems.arange_start(
            0.0, 1e19, 1e18, dtype=torch.int64, device=flag_gems.device
        )
        utils.gems_assert_equal(actual, expected)
    else:
        with pytest.raises(RuntimeError, match="cannot be converted to int64"):
            flag_gems.arange_start(
                0.0, 1e19, 1e18, dtype=torch.int64, device=flag_gems.device
            )


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
def test_arange_int64_with_a_step_cut_off_to_zero():
    """Since torch 2.14 a step that cuts off to zero gives its range a length."""
    if NEW_RULE:
        # torch.arange dies with SIGFPE for this range on the CPU of some versions,
        # so the values ATen forms, the start next to the cut-off step, are written
        # out.
        actual = flag_gems.arange_start(
            0, 3, 0.5, dtype=torch.int64, device=flag_gems.device
        )
        utils.gems_assert_equal(actual, torch.zeros(6, dtype=torch.int64))
    else:
        with pytest.raises(RuntimeError, match="step must be nonzero"):
            flag_gems.arange_start(
                0, 3, 0.5, dtype=torch.int64, device=flag_gems.device
            )


@pytest.mark.arange
def test_arange_int64_length_under_both_rules(monkeypatch):
    """The length of an int64 range with fractional bounds, as each torch takes it."""
    module = generic_arange_start.__globals__
    prepare = module["_prepare_arange_args"]

    def length(start, end, step):
        return prepare(start, end, step, torch.int64)[3]

    monkeypatch.setitem(module, "_INT64_FRACTIONAL_LENGTH_IN_DOUBLE", False)
    assert length(0.1, 5.9, 1.0) == 5
    assert length(-2.5, 2.5, 1.0) == 4
    with pytest.raises(RuntimeError, match="step must be nonzero"):
        length(0, 3, 0.5)
    with pytest.raises(RuntimeError, match="cannot be converted to int64"):
        length(0.0, 1e19, 1e18)
    monkeypatch.setitem(module, "_INT64_FRACTIONAL_LENGTH_IN_DOUBLE", True)
    assert length(0.1, 5.9, 1.0) == 6
    assert length(-2.5, 2.5, 1.0) == 5
    assert length(np.int64(2**53 + 1), np.int64(2**53 + 2), np.int64(1)) == 1
    assert length(0, 3, 0.5) == 6
    assert length(0.0, 1e19, 1e18) == 10


@pytest.mark.arange
@pytest.mark.skipif(
    flag_gems.arange_start is not generic_arange_start,
    reason="checks the generic arange",
)
@pytest.mark.parametrize(
    "version,length_in_double",
    [
        ("2.10.0+aarch64", False),
        ("2.13.0", False),
        ("2.13.0.dev20260620+cu130", False),
        ("2.13.1+cu130", False),
        ("2.14.0.dev20260710+cu130", False),
        ("2.14.0.dev20260711+cu130", True),
        ("2.14.0rc1+cu130", True),
        ("2.14.0+cu130", True),
        ("2.14.1", True),
        ("2.15.0.dev20260901+cu130", True),
        ("2.16.0+cu132", True),
    ],
)
def test_arange_int64_length_rule_of_a_version(version, length_in_double):
    """ATen takes the length in double from the nightlies of 2026-07-11 on and from the releases from
    2.14 on: a nightly of the 2.14 cycle from before the change does not have it."""
    rule = generic_arange_start.__globals__["_int64_length_in_double"]
    assert rule(version) is length_in_double
