# Copyright 2026, The FlagOS Contributors.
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

"""Exercise the private ATen singular-values-only contract separately."""

import pytest
import torch

from . import base
from .test_linalg_svd import LinalgSvdBenchmark


class LinalgSvdValuesOnlyBenchmark(LinalgSvdBenchmark):
    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            plan = base.BenchmarkCasePlan(
                shape={"A": shape},
                params={"full_matrices": False, "compute_uv": False},
                builder_args=(shape,),
            )
            yield self._case_from_plan(dtype, ordinal, plan)


@pytest.mark.underscore_linalg_svd
def test__linalg_svd_values_only():
    bench = LinalgSvdValuesOnlyBenchmark(
        op_name="_linalg_svd",
        torch_op=torch.ops.aten._linalg_svd.default,
        dtypes=[torch.float32],
    )
    bench.run()
