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

from typing import Generator

import pytest
import torch

from . import base, consts


class AdaptiveMaxPool2dBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        # Common CNN feature-map shapes paired with representative output sizes.
        self.shapes = [
            (4, 3, 32, 32, 7, 7),
            (8, 64, 56, 56, 7, 7),
            (4, 128, 112, 112, 14, 14),
        ]
        self.shape_desc = "N, C, H, W, OUT_H, OUT_W"

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, (n, c, h, w, out_h, out_w) in enumerate(self.shapes):
            plan = consts.BenchmarkCasePlan(
                shape={"input": (n, c, h, w)},
                params={"output_size": (out_h, out_w), "layout": "contiguous"},
            )
            yield self._case_from_plan(dtype, ordinal, plan)

    def build_inputs(self, case: consts.BenchmarkCaseSpec):
        inp = torch.randn(case.shape["input"], dtype=case.dtype, device=self.device)
        return inp, case.params["output_size"]


@pytest.mark.adaptive_max_pool2d
def test_adaptive_max_pool2d():
    bench = AdaptiveMaxPool2dBenchmark(
        op_name="adaptive_max_pool2d",
        torch_op=torch.ops.aten.adaptive_max_pool2d,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
