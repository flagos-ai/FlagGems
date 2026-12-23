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


@pytest.mark.sub
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_sub():
    bench = base.BinaryPointwiseBenchmark(
        op_name="sub",
        torch_op=torch.sub,
        dtypes=consts.FLOAT_DTYPES + consts.COMPLEX_DTYPES,
    )
    bench.run()


# TODO(Qiming): Check why we don't have complex type here
@pytest.mark.sub_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_sub_inplace():
    bench = base.BinaryPointwiseBenchmark(
        op_name="sub_",
        torch_op=lambda a, b: a.sub_(b),
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()


@pytest.mark.sub_backward
def test_sub_backward():
    bench = base.BinaryPointwiseBenchmark(
        op_name="sub_backward",
        torch_op=torch.sub,
        gems_op=flag_gems.sub,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()


class SubComplexBackwardBenchmark(base.BinaryPointwiseBenchmark):
    def unpack_to_args_kwargs(self, input_tuple):
        args, kwargs = super().unpack_to_args_kwargs(input_tuple)
        # The base class only enables gradients on floating-point tensors.
        for arg in args:
            arg.requires_grad_(True)
        return args, kwargs


@pytest.mark.sub_backward
@pytest.mark.skipif(
    flag_gems.vendor_name in {"ascend", "tsingmicro"},
    reason="Complex32 is not supported on Ascend and TX81",
)
def test_sub_backward_complex():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame native aten complex sub backward aborts the process; "
            "device baseline cannot be timed"
        )
    bench = SubComplexBackwardBenchmark(
        op_name="sub_backward",
        torch_op=torch.sub,
        gems_op=flag_gems.sub,
        dtypes=consts.COMPLEX_DTYPES,
        is_backward=True,
    )
    bench.run()


@pytest.mark.sub_backward
@pytest.mark.parametrize(
    "scalar_first", [False, True], ids=["tensor_scalar", "scalar_tensor"]
)
def test_sub_backward_scalar(scalar_first):
    # ScalarBinaryPointwiseBenchmark supplies the same scalar/tensor workload
    # to both implementations. The framework sets requires_grad on the tensor
    # and passes the differentiable inputs as grad_to_none in graph benchmarks.
    def torch_op(a, b):
        return (
            torch.sub(a, b, alpha=0.5) if scalar_first else torch.sub(b, a, alpha=0.5)
        )

    def gems_op(a, b):
        return (
            flag_gems.sub(a, b, alpha=0.5)
            if scalar_first
            else flag_gems.sub(b, a, alpha=0.5)
        )

    bench = base.ScalarBinaryPointwiseBenchmark(
        op_name="sub_backward",
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
