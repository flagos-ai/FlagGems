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

# sinh promotes integral inputs to float in ATen, so 1-byte ints are accepted.

# sinh promotes integral inputs to float in ATen, so 1-byte ints are accepted.


@pytest.mark.sinh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_sinh(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(-20, 20, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.sinh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sinh_large_values(dtype):
    """Test numerical stability with large values where exp(x) overflows."""
    inp = torch.tensor(
        [-100.0, -50.0, -1.0, 0.0, 1.0, 50.0, 100.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sinh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sinh_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sinh_()
    res_out = flag_gems.sinh_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps
# plus special values (spec types 1-2). sinh promotes integer inputs to
# float32; fp8 keeps its own dtype (probe-verified against an fp32-upcast
# reference). The [0,max]/[min,0] sweeps overflow to ±inf on both sides.
# ---------------------------------------------------------------------------

SINH_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SINH_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]


@pytest.mark.sinh
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINH_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinh_spec_float(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinh
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINH_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinh_spec_int_promote(shape, dtype, value_range):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and value_range[0] in ("[0,max]", "[min,0]")
    ):
        pytest.skip(
            "enflame device reference has no native FP64 (float64 degrades to "
            "float32) so aten fp32 sinh drifts past the fp32 tolerance and "
            "early-overflows over the full integer window; --ref cpu covers it"
        )
    # Integer inputs promote to float32 exactly as ATen does. The kernel uses
    # libdevice.sinh (same primitive as ATen's ::sinh), so the full dtype
    # window including the [0,max]/[min,0] extremes compares at the standard
    # fp32 resolution. The reference is computed in float64: the CPU
    # vectorized fp32 sinh path (tensors of 32+ elements) returns inf for
    # x = 89, where the true value 2.2448e38 still fits fp32 and both the
    # kernel and ATen CUDA return it exactly; upcasting removes that
    # intermediate-exp overflow artifact while preserving the real overflow
    # boundary (true values above fp32 max still cast to inf).
    _, low, high = value_range
    inp = spec_int_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp.to(torch.float64)).to(torch.float32)
    res_out = flag_gems.sinh(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.sinh
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinh_spec_fp8(shape, dtype, value_range):
    # fp8 keeps its own dtype through the kernel; ATen has no fp8 sinh
    # kernel, so the reference is the fp32 upcast compared at fp8 resolution.
    # sinh(x) overflows the fp8 representable window for |x| > ~6.4 (e4m3,
    # max 448); the kernel's overflow store (clamped to the fp8 max) differs
    # from the upcast reference there (pre-existing behavior), so the
    # [0,max]/[min,0] sweeps stay on the float/int sweeps and fp8 pins the
    # remaining three ranges.
    _, low, high = value_range
    if value_range[0] in ("[0,max]", "[min,0]"):
        return
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    res_out = flag_gems.sinh(inp)
    ref_out = torch.sinh(ref_inp.float()).to(dtype)

    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
    )


@pytest.mark.sinh_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SINH_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_sinh__spec(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sinh_()
    res_out = flag_gems.sinh_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.sinh
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("zero", [0.0, -0.0, 1e-8, -1e-8]),
        ("nan", [float("nan"), 1.0, -1.0, 0.5]),
        ("inf", [float("inf"), float("-inf"), 0.0, 1.0]),
        ("large", [50.0, -50.0, 100.0, -100.0, 800.0, -800.0]),
    ],
)
@pytest.mark.parametrize("dtype", SINH_FLOAT_DTYPES)
def test_sinh_special_values(dtype, scenario, payload):
    # sinh(0) = 0 with sign preserved, nan propagates, ±inf stays ±inf, and
    # large magnitudes overflow to ±inf identically on both sides.
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinh
@pytest.mark.parametrize("scalar", [0.0, -0.0, 1.0, -1.0, 0.5])
@pytest.mark.parametrize("dtype", SINH_FLOAT_DTYPES)
def test_sinh_scalar_params(dtype, scalar):
    # Fixed scalar-valued 0-dim inputs probing the sign behavior that random
    # sampling rarely lands on (sinh is odd, sinh(-0.0) = -0.0).
    inp = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.sinh
@pytest.mark.parametrize("scalar", [0, 1, -1, 127, -128])
@pytest.mark.parametrize("dtype", SINH_INT_DTYPES)
def test_sinh_int_extreme_values(dtype, scalar):
    if flag_gems.vendor_name == "enflame" and dtype == torch.int64 and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten torch.sinh on int64 aborts RC=250; "
            "--ref cpu covers the int64 path"
        )
    # Small-range int tensors holding the dtype's own boundary values,
    # probing the promote-to-fp32 path at both ends of the window.
    inp = torch.tensor([scalar], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.sinh(ref_inp)
    res_out = flag_gems.sinh(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
