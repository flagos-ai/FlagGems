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

from . import base, consts, utils


class SlicedSignOutBenchmark(base.UnaryPointwiseOutBenchmark):
    """Supplement the dense sign.out suite with preallocated sliced views."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(47, 113, 3, 5), (257, 509, 2, 2), (2048, 1024, 2, 2)]

    def get_case_iter(self, dtype):
        for ordinal, (rows, cols, src_step, dst_step) in enumerate(self.shapes):
            shape = (rows, cols)
            yield self._case_from_plan(
                dtype,
                ordinal,
                consts.BenchmarkCasePlan(
                    shape={"input": shape, "out": shape},
                    params={"input_step": src_step, "out_step": dst_step},
                    builder_args=(rows, cols, src_step, dst_step),
                ),
            )

    def build_inputs(self, case):
        rows, cols, src_step, dst_step = case.builder_args[0].builder_args
        inp = utils.generate_tensor_input(
            (rows, cols * src_step), case.dtype, self.device
        )
        out = torch.empty((rows, cols * dst_step), dtype=case.dtype, device=self.device)
        return inp[:, ::src_step], {"out": out[:, 1::dst_step]}

    def get_input_iter(self, cur_dtype):
        for case in self.get_case_iter(cur_dtype):
            yield self.build_inputs(case)


@pytest.mark.sign_out
def test_sign_out_sliced():
    bench = SlicedSignOutBenchmark(
        op_name="sign_out_sliced",
        torch_op=torch.sign,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
