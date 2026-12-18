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
from .cases import BenchmarkCasePlan


def _case_fn(shape, dtype):
    if len(shape) > 1:
        params = {"shifts": (1, 2), "dims": (0, 1)}
    else:
        params = {"shifts": 1, "dims": 0}
    yield BenchmarkCasePlan(
        shape={"input": shape}, params=params, builder_args=(shape,)
    )


def _build_inputs(plan, dtype, device):
    (shape,) = plan.builder_args
    return utils.generate_tensor_input(shape, dtype, device), plan.params


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="aten and cpu dosenot support",
)
@pytest.mark.roll
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_roll():
    bench = base.GenericBenchmark(
        op_name="roll",
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        torch_op=torch.roll,
        dtypes=consts.FLOAT_DTYPES + consts.INT_DTYPES,
    )
    bench.run()


@pytest.mark.roll_backward
def test_roll_backward():
    bench = base.GenericBenchmark(
        op_name="roll_backward",
        case_fn=_case_fn,
        build_inputs_fn=_build_inputs,
        torch_op=torch.roll,
        gems_op=flag_gems.roll,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
