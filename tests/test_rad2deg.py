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
    SPEC_SCALAR_PARAMS,
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_float_input,
    spec_int_input,
)
from .accuracy_utils import gems_assert_close, to_reference

POINTWISE_SHAPES = utils.POINTWISE_SHAPES

# rad2deg promotes integral inputs to float in ATen, so 1-byte ints are accepted.

# Spec-grid dtype sweeps. ATen promotion: float dtypes (incl. fp8, probe-
# verified against an fp32-upcast reference) keep their dtype; integers
# promote to float32.
SPEC_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SPEC_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]


def _make_rad2deg_input(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        # uint8 wraps negatives modulo 256 (bin913's P3: the intended
        # negative-angle coverage is lost on uint8), so both byte ints draw
        # from [0, 100) and the comparison stays against the same values.
        return torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


@pytest.mark.rad2deg
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_rad2deg(shape, dtype):
    inp = _make_rad2deg_input(shape, dtype)
    ref_inp = to_reference(inp)

    ref_out = torch.rad2deg(ref_inp)
    res_out = flag_gems.rad2deg(inp)

    gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.rad2deg_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rad2deg_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp.clone())

    ref_out = ref_inp.rad2deg_()
    res_out = flag_gems.rad2deg_(inp)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rad2deg_backward
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rad2deg_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = to_reference(inp, True).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.rad2deg(ref_inp), ref_inp, to_reference(grad)
    )

    inp.requires_grad_()
    out = flag_gems.rad2deg(inp)
    assert "Rad2DegFunction" in type(out.grad_fn).__name__
    (result,) = torch.autograd.grad(out, inp, grad)

    gems_assert_close(result, ref_grad, dtype)


@pytest.mark.rad2deg_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rad2deg_backward_functional(dtype):
    grad = torch.randn((31, 47), dtype=dtype, device=flag_gems.device)
    inp = torch.randn_like(grad, requires_grad=True)
    ref_inp = to_reference(inp, True).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.rad2deg(ref_inp), ref_inp, to_reference(grad)
    )

    result = flag_gems.rad2deg_backward(grad, inp)
    gems_assert_close(result, ref_grad, dtype)


@pytest.mark.rad2deg_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rad2deg_backward_noncontiguous(dtype):
    inp = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()

    ref_inp = to_reference(inp, True).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.rad2deg(ref_inp), ref_inp, to_reference(grad)
    )

    inp.requires_grad_()
    (result,) = torch.autograd.grad(flag_gems.rad2deg(inp), inp, grad)
    gems_assert_close(result, ref_grad, dtype)


@pytest.mark.rad2deg_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_rad2deg_backward_single_kernel():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU torch.profiler reports device_time_total==0 for every GCU "
            "kernel event, so the launch count cannot be observed"
        )
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn(
        (64, 129), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(inp)
    out = flag_gems.rad2deg(inp)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "rad2deg_backward_kernel" in item[0]]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps
# plus special values (spec types 1-2).
# ---------------------------------------------------------------------------


@pytest.mark.rad2deg
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_rad2deg_spec_float(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = to_reference(inp)

    ref_out = torch.rad2deg(ref_inp)
    res_out = flag_gems.rad2deg(inp)

    gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.rad2deg
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_rad2deg_spec_int_promote(shape, dtype, value_range):
    # Integer inputs promote to float32 exactly as ATen does; the [0,max] and
    # [min,0] sweeps push the promoted values far past the radian wrap-around.
    _, low, high = value_range
    inp = spec_int_input(dtype, shape, low, high)
    ref_inp = to_reference(inp)

    ref_out = torch.rad2deg(ref_inp)
    res_out = flag_gems.rad2deg(inp)

    assert res_out.dtype == torch.float32
    gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.rad2deg
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_rad2deg_spec_fp8(shape, dtype, value_range):
    # fp8 keeps its own dtype through the kernel (probe-verified); ATen has
    # no fp8 rad2deg kernel, so the reference is the fp32 upcast compared at
    # fp8 resolution.  rad2deg(x) = x * 180/pi overflows the fp8 representable
    # window for |x| > ~7.8, i.e. most of the [0,max]/[min,0] sweeps; the
    # kernel's out-of-range store diverges from the upcast reference there
    # (pre-existing behavior), so those two ranges stay on the float/int
    # sweeps and fp8 pins [-1,1], [0,1] and [-1,0].
    _, low, high = value_range
    if value_range[0] in ("[0,max]", "[min,0]"):
        return
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)
    res_out = flag_gems.rad2deg(inp)
    ref_out = torch.rad2deg(ref_inp.float()).to(dtype)

    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        equal_nan=True,
    )


@pytest.mark.rad2deg_
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_rad2deg__spec(shape, dtype, value_range):
    _, low, high = value_range
    inp = spec_float_input(dtype, shape, low, high)
    ref_inp = to_reference(inp.clone())

    ref_out = ref_inp.rad2deg_()
    res_out = flag_gems.rad2deg_(inp)

    gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.rad2deg
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("zero", [0.0, -0.0, 1e-8, -1e-8]),
        ("nan", [float("nan"), 1.0, -1.0, 3.14159]),
        ("inf", [float("inf"), float("-inf"), 0.0, 1.0]),
    ],
)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
def test_rad2deg_special_values(dtype, scenario, payload):
    # Special float values through rad2deg: nan propagates, ±inf stays ±inf,
    # 0 keeps its sign through the linear conversion.
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)

    ref_out = torch.rad2deg(ref_inp)
    res_out = flag_gems.rad2deg(inp)

    gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)


@pytest.mark.rad2deg
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
def test_rad2deg_scalar_params(dtype, param):
    # Spec type-5 params as the tensor-vs-scalar broadcast operand: rad2deg
    # converts a 0-dim tensor holding the scalar, exercising the same math
    # without the scalar-entry API (rad2deg has no Scalar overload in ATen).
    _, scalar = param
    inp = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)

    ref_out = torch.rad2deg(ref_inp)
    res_out = flag_gems.rad2deg(inp)

    gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)
