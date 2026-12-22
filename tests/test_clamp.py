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


def _reference_scalar_clamp(inp, mini, maxi):
    # MUSA eager uses the lower bound for inverted scalar bounds. PyTorch
    # specifies the upper bound for the finite inputs in these tests.
    if flag_gems.vendor_name == "mthreads" and mini is not None and maxi is not None:
        if mini > maxi:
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
@pytest.mark.clamp_min
@pytest.mark.clamp_max
@pytest.mark.clamp_tensor
@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_clamp_preserves_wide_values(dtype):
    if dtype == torch.float64 and flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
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
            utils.gems_assert_close(actual, expected, dtype, rtol=0, atol=0)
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
