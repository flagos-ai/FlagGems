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

from . import base, consts, utils


def log_softmax_input_fn(shape, dtype, device):
    # torch._log_softmax takes (self, dim, half_to_float) positionally, so the
    # reduction dim and the half_to_float flag have to be supplied here rather
    # than relying on the generic unary input function.
    inp = utils.generate_tensor_input(shape, dtype, device)
    dim = 1 if len(shape) > 1 else 0
    yield inp, dim, False


def log_softmax_out_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    out = torch.empty_like(inp)
    if len(shape) > 1:
        yield inp, 1, False, {"out": out}
    else:
        yield inp, 0, False, {"out": out}


@pytest.mark.log_softmax
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_log_softmax():
    bench = base.GenericBenchmark2DOnly(
        op_name="log_softmax",
        input_fn=log_softmax_input_fn,
        torch_op=torch._log_softmax,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.log_softmax_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_log_softmax_out():
    bench = base.GenericBenchmarkExcluse1D(
        op_name="log_softmax_out",
        input_fn=log_softmax_out_input_fn,
        torch_op=torch._log_softmax,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.log_softmax_backward_data
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_log_softmax_backward_data():
    def log_softmax_backward_data_input_fn(shape, dtype, device):
        inp = torch.randn(shape, dtype=dtype, device=device)
        output = torch._log_softmax(inp, dim=-1, half_to_float=False)
        grad_output = torch.randn_like(output)
        yield grad_output, output, -1, dtype

    bench = base.GenericBenchmark2DOnly(
        op_name="log_softmax_backward_data",
        input_fn=log_softmax_backward_data_input_fn,
        torch_op=torch._log_softmax_backward_data,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def log_softmax_backward_data_out_input_fn(shape, dtype, device):
    inp = torch.randn(shape, dtype=dtype, device=device)
    log_sm = torch._log_softmax(inp, dim=-1, half_to_float=False)
    grad_output = torch.randn_like(log_sm)
    out = torch.empty_like(grad_output)
    yield grad_output, log_sm, -1, dtype, {"out": out}


def _backward_out_case_fn(shape, dtype):
    yield base.BenchmarkCasePlan(
        shape={"grad_output": list(shape), "output": list(shape), "out": list(shape)},
        params={"dim": -1},
        builder_args=(shape,),
    )


def _backward_out_build_inputs(plan, dtype, device):
    return next(
        log_softmax_backward_data_out_input_fn(plan.builder_args[0], dtype, device)
    )


@pytest.mark.log_softmax_backward_data_out
@pytest.mark.log_softmax_backward_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_log_softmax_backward_data_out():
    bench = base.GenericBenchmark2DOnly(
        op_name=(
            "log_softmax_backward_data_out"
            if flag_gems.vendor_name == "enflame"
            else "log_softmax_backward_out"
        ),
        case_fn=_backward_out_case_fn,
        build_inputs_fn=_backward_out_build_inputs,
        torch_op=torch._log_softmax_backward_data,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


if flag_gems.vendor_name == "enflame":
    # run_tests.py selects by op-id marker and keys results by op_name.
    test_log_softmax_backward_data_out.pytestmark.insert(
        0, pytest.mark.log_softmax_backward_data_out.mark
    )


@pytest.mark.log_softmax_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_log_softmax_backward():
    # ``aten::_log_softmax_backward_data`` is an independent ATen op, so this
    # times the backward op directly on both sides -- the convention the other
    # independent-backward benchmarks use (e.g. masked_softmax_backward).  The
    # saved forward output is built once per case by the input function, so the
    # forward is outside the timed region.
    def log_softmax_backward_input_fn(shape, dtype, device):
        inp = utils.generate_tensor_input(shape, dtype, device)
        output = torch._log_softmax(inp, dim=-1, half_to_float=False)
        grad_output = torch.randn_like(output)
        yield grad_output, output, -1, dtype

    bench = base.GenericBenchmark2DOnly(
        op_name="log_softmax_backward_data",
        input_fn=log_softmax_backward_input_fn,
        torch_op=torch._log_softmax_backward_data,
        dtypes=consts.FLOAT_DTYPES,
        gems_op=flag_gems.log_softmax_backward,
    )
    bench.run()
