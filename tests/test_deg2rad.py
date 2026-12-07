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


@pytest.mark.deg2rad
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_deg2rad(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.deg2rad(ref_inp)
    res_out = flag_gems.deg2rad(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.deg2rad_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_deg2rad_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_inp.deg2rad_()
    flag_gems.deg2rad_(inp)

    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.deg2rad_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_deg2rad_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty_like(ref_inp)
    torch.deg2rad(ref_inp, out=ref_out)

    res_out = torch.empty_like(inp)
    flag_gems.deg2rad_out(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.deg2rad_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_deg2rad_out_byte(shape, dtype):
    # torch promotes integral deg2rad inputs to float32 before scaling.
    inp = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty(shape, dtype=torch.float32, device=ref_inp.device)
    torch.deg2rad(ref_inp, out=ref_out)

    res_out = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    flag_gems.deg2rad_out(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.deg2rad
@pytest.mark.parametrize("shape", [(), (2, 3)])
@pytest.mark.parametrize("variant", ["functional", "inplace", "out"])
def test_deg2rad_fp64_scale(shape, variant):
    x = torch.empty(shape, dtype=torch.float64).fill_(27.123456789)
    expected = torch.deg2rad(x)
    inp = x.to(flag_gems.device)
    if variant == "inplace":
        actual = flag_gems.deg2rad_(inp)
    elif variant == "out":
        actual = flag_gems.deg2rad_out(inp, torch.empty_like(inp))
    else:
        actual = flag_gems.deg2rad(inp)
    utils.gems_assert_close(actual, expected, torch.float64, atol=1e-12)
    # Enforce the tighter FP64 scale-precision contract.
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=1e-12)
