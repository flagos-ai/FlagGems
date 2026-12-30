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

from . import base, consts

_IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _ref_float_power_out_of_place(*args, out=None):
    # Kunlunxin (XPU) hard-maps float64 -> float32, so the native aten
    # float_power.*_out baseline rejects the float64 out buffer ("requires
    # Double"). Use the out-of-place float_power as the torch reference for
    # this backend (numerically identical); the `out` kwarg is accepted and
    # ignored. Other backends keep the stock native *_out baseline untouched.
    return torch.float_power(*args)


class FloatPowerBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(4,), (1024,), (65536,), (512, 512), (2048, 2048)]


def _tensor_tensor_cases(shape, dtype):
    yield base.BenchmarkCasePlan(shape={"base": shape, "exponent": shape})


def _tensor_tensor_inputs(plan, dtype, device):
    base_tensor = torch.rand(plan.shape["base"], dtype=dtype, device=device).add_(0.25)
    exponent = (
        torch.rand(plan.shape["exponent"], dtype=dtype, device=device).mul_(4).sub_(2)
    )
    return base_tensor, exponent


def _tensor_scalar_cases(shape, dtype):
    yield base.BenchmarkCasePlan(shape={"base": shape}, params={"exponent": 1.234})


def _tensor_scalar_inputs(plan, dtype, device):
    tensor = torch.rand(plan.shape["base"], dtype=dtype, device=device).add_(0.25)
    return tensor, plan.params["exponent"]


def _scalar_tensor_cases(shape, dtype):
    yield base.BenchmarkCasePlan(
        shape={"exponent": shape},
        params={"base": 2.0},
    )


def _scalar_tensor_inputs(plan, dtype, device):
    exponent = (
        torch.rand(plan.shape["exponent"], dtype=dtype, device=device).mul_(4).sub_(2)
    )
    return plan.params["base"], exponent


def _tensor_tensor_out_input(shape, dtype, device):
    base_tensor = torch.rand(shape, dtype=dtype, device=device).add_(0.25)
    exponent = torch.rand(shape, dtype=dtype, device=device).mul_(4).sub_(2)
    out = torch.empty(shape, dtype=torch.float64, device=device)
    yield base_tensor, exponent, {"out": out}


def _tensor_scalar_out_input(shape, dtype, device):
    base_tensor = torch.rand(shape, dtype=dtype, device=device).add_(0.25)
    out = torch.empty(shape, dtype=torch.float64, device=device)
    yield base_tensor, 1.234, {"out": out}


def _scalar_tensor_out_input(shape, dtype, device):
    exponent = torch.rand(shape, dtype=dtype, device=device).mul_(4).sub_(2)
    out = torch.empty(shape, dtype=torch.float64, device=device)
    yield 2.0, exponent, {"out": out}


def _run_benchmark(op_name, input_fn, torch_op, gems_op=None):
    bench = FloatPowerBenchmark(
        input_fn=input_fn,
        op_name=op_name,
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor
def test_float_power_tensor_tensor():
    FloatPowerBenchmark(
        op_name="float_power_tensor_tensor",
        torch_op=torch.ops.aten.float_power.Tensor_Tensor,
        dtypes=consts.FLOAT_DTYPES,
        case_fn=_tensor_tensor_cases,
        build_inputs_fn=_tensor_tensor_inputs,
    ).run()


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar
def test_float_power_tensor_scalar():
    FloatPowerBenchmark(
        op_name="float_power_tensor_scalar",
        torch_op=torch.ops.aten.float_power.Tensor_Scalar,
        dtypes=consts.FLOAT_DTYPES,
        case_fn=_tensor_scalar_cases,
        build_inputs_fn=_tensor_scalar_inputs,
    ).run()


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor
def test_float_power_scalar_tensor():
    FloatPowerBenchmark(
        op_name="float_power_scalar_tensor",
        torch_op=torch.ops.aten.float_power.Scalar,
        dtypes=consts.FLOAT_DTYPES,
        case_fn=_scalar_tensor_cases,
        build_inputs_fn=_scalar_tensor_inputs,
    ).run()


@pytest.mark.float_power
@pytest.mark.float_power_tensor_tensor_out
def test_float_power_tensor_tensor_out():
    _run_benchmark(
        "float_power_tensor_tensor_out",
        _tensor_tensor_out_input,
        (
            _ref_float_power_out_of_place
            if _IS_KUNLUNXIN
            else torch.ops.aten.float_power.Tensor_Tensor_out
        ),
        gems_op=flag_gems.float_power_tensor_tensor_out if _IS_KUNLUNXIN else None,
    )


@pytest.mark.float_power
@pytest.mark.float_power_tensor_scalar_out
def test_float_power_tensor_scalar_out():
    _run_benchmark(
        "float_power_tensor_scalar_out",
        _tensor_scalar_out_input,
        (
            _ref_float_power_out_of_place
            if _IS_KUNLUNXIN
            else torch.ops.aten.float_power.Tensor_Scalar_out
        ),
        gems_op=flag_gems.float_power_tensor_scalar_out if _IS_KUNLUNXIN else None,
    )


@pytest.mark.float_power
@pytest.mark.float_power_scalar_tensor_out
def test_float_power_scalar_tensor_out():
    _run_benchmark(
        "float_power_scalar_tensor_out",
        _scalar_tensor_out_input,
        (
            _ref_float_power_out_of_place
            if _IS_KUNLUNXIN
            else torch.ops.aten.float_power.Scalar_out
        ),
        gems_op=flag_gems.float_power_scalar_tensor_out if _IS_KUNLUNXIN else None,
    )
