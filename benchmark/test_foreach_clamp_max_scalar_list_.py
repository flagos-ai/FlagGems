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

from . import base, consts
from .test_foreach_ops import ForeachOpsBenchmark


class MixedClampMaxBenchmark(ForeachOpsBenchmark):
    """Exercise mixed tensor sizes and bounds alongside the uniform foreach suite."""

    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            shapes = (shape, (shape[0],), (shape[0] + 1, 3))
            yield self._case_from_plan(
                dtype,
                ordinal,
                base.BenchmarkCasePlan(
                    shape={"inputs": shapes}, builder_args=(shapes,)
                ),
            )

    def build_inputs(self, case):
        shapes = case.builder_args[0].builder_args[0]
        tensors = [
            torch.randn(shape, device=self.device, dtype=case.dtype) for shape in shapes
        ]
        return tensors, [0.5, -0.25, 0.75]

    def get_input_iter(self, dtype):
        for case in self.get_case_iter(dtype):
            yield self.build_inputs(case)


@pytest.mark.foreach_clamp_max_scalar_list_
def test_foreach_clamp_max_scalar_list_mixed():
    bench = MixedClampMaxBenchmark(
        op_name="foreach_clamp_max_scalar_list_",
        torch_op=torch.ops.aten._foreach_clamp_max_.ScalarList,
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()
