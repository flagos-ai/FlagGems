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

import math

import pytest
import torch

import flag_gems

from . import base, consts


class VectorNormBackwardBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        # Preserve the generated benchmark's core shapes and framework cap.
        self.shapes = [
            shape
            for shape in consts.DEFAULT_SHAPES
            if self.MAX_BACKWARD_ELEMENTS is None
            or math.prod(shape) <= self.MAX_BACKWARD_ELEMENTS
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield (torch.randn(shape, dtype=dtype, device=self.device),)


@pytest.mark.linalg_vector_norm_backward
def test_linalg_vector_norm_backward():
    # `linalg_vector_norm` has no dedicated ATen backward: the autograd path
    # lives in `flag_gems.vector_norm`, so the benchmark times the backward of
    # that forward wrapper via ``is_backward=True``.
    bench = VectorNormBackwardBenchmark(
        op_name="linalg_vector_norm_backward",
        torch_op=torch.linalg.vector_norm,
        gems_op=flag_gems.linalg_vector_norm,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
