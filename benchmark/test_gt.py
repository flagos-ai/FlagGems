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


def _scalar_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    yield inp, 0.5


@pytest.mark.gt
def test_gt():
    bench = base.BinaryPointwiseBenchmark(
        op_name="gt",
        torch_op=torch.gt,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.gt_scalar
def test_gt_scalar():
    bench = base.GenericBenchmark(
        input_fn=_scalar_input_fn,
        op_name="gt_scalar",
        torch_op=torch.gt,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.gt_backward_
@pytest.mark.parametrize("overload", ["gt_.Tensor", "gt_.Scalar"])
def test_gt_backward_(overload):
    def cases(shape, dtype):
        yield base.BenchmarkCasePlan(
            shape={"input": list(shape)}, params={"overload": overload}
        )

    def inputs(plan, dtype, device):
        shape = tuple(plan.shape["input"])
        x = utils.generate_tensor_input(shape, dtype, device)
        if overload == "gt_.Tensor":
            return x, utils.generate_tensor_input(shape, dtype, device)
        return x, 0.5

    # Use a fresh, non-leaf receiver for each forward graph. The benchmark
    # framework times autograd.grad on that graph with the original inputs.
    gt_inplace = (
        flag_gems.gt_tensor_ if overload == "gt_.Tensor" else flag_gems.gt_scalar_
    )
    bench = base.GenericBenchmark(
        op_name="gt_backward_",
        case_fn=cases,
        build_inputs_fn=inputs,
        torch_op=lambda x, other: x.clone().gt_(other),
        gems_op=lambda x, other: gt_inplace(x.clone(), other),
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.aggregate_results_by_dtype = True
    bench.run()
