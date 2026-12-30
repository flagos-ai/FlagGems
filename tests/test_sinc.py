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
from ._op_spec_utils import (
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_float_input,
    spec_int_input,
)

# sinc promotes integral inputs to float in ATen, so 1-byte ints are accepted.


@pytest.mark.sinc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_sinc(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(-50, 50, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinc(ref_inp)
    res_out = flag_gems.sinc(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.sinc_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sinc_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sinc_()
    res_out = flag_gems.sinc_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps
# plus special values (spec types 1-2). sinc promotes integer inputs to
# float32; fp8 keeps its own dtype (probe-verified against an fp32-upcast
# reference). sinc(0) = 1 is pinned via the generator's zero slot.
# ---------------------------------------------------------------------------

SINC_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SINC_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]


@pytest.mark.sinc
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinc_spec_float(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high, pin_zero=True)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinc(ref_inp)
    res_out = flag_gems.sinc(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinc
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinc_spec_int_promote(shape, dtype, value_range):
    # Integer inputs promote to float32 exactly as ATen does.
    if flag_gems.vendor_name == "enflame" and dtype == torch.int64 and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten torch.sinc lacks an int64 kernel "
            "(TOPSATEN_STATUS_NOT_SUPPORT); the FlagGems kernel matches CPU ATen"
        )
    _, low, high = value_range
    inp = spec_int_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinc(ref_inp)
    res_out = flag_gems.sinc(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.sinc
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinc_spec_fp8(shape, dtype, value_range):
    # fp8 keeps its own dtype through the kernel; ATen has no fp8 sinc
    # kernel, so the reference is the fp32 upcast compared at fp8 resolution.
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high, pin_zero=True)
    ref_inp = utils.to_reference(inp)
    res_out = flag_gems.sinc(inp)
    ref_out = torch.sinc(ref_inp.float()).to(dtype)

    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
    )


@pytest.mark.sinc_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinc__spec(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high, pin_zero=True)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sinc_()
    res_out = flag_gems.sinc_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp, ref_inp, dtype, equal_nan=True)


@pytest.mark.sinc
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("zero", [0.0, -0.0, 1e-8, -1e-8, 0.5]),
        ("nan", [float("nan"), 1.0, -1.0, 0.25]),
        ("inf", [float("inf"), float("-inf"), 0.0, 2.0]),
    ],
)
@pytest.mark.parametrize("dtype", SINC_FLOAT_DTYPES)
def test_sinc_special_values(dtype, scenario, payload):
    # sinc(0) = 1 (pinned by the payload), nan propagates, sinc(±inf) = 0.
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinc(ref_inp)
    res_out = flag_gems.sinc(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinc
@pytest.mark.parametrize("scalar", [0.0, 1.0, -1.0, 0.5, -2.0])
@pytest.mark.parametrize("dtype", SINC_FLOAT_DTYPES)
def test_sinc_scalar_params(dtype, scalar):
    # Fixed scalar-valued 0-dim inputs probing the sign/zero behavior that
    # random sampling rarely lands on (sinc is even, sinc(0) = 1).
    inp = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinc(ref_inp)
    res_out = flag_gems.sinc(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinc_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinc__spec_fp8(shape, dtype, value_range):
    # In-place fp8 sweep with a pre-mutation snapshot reference (sinc_ mutates
    # the input, so the reference must come from a copy taken before the call).
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high, pin_zero=True)
    snapshot = inp.float().clone()
    res_out = flag_gems.sinc_(inp)
    ref_out = torch.sinc(snapshot).to(dtype)

    torch.testing.assert_close(
        res_out.float(),
        ref_out.float(),
        rtol=torch.finfo(dtype).eps,
        atol=1e-4,
        equal_nan=True,
    )
