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

import pytest
import torch

from flag_gems import _linalg_slogdet

from . import base

# The operator id is ``_linalg_slogdet``; a pytest marker cannot start with an
# underscore, and the stripped name ``linalg_slogdet`` is already taken by the
# distinct public operator, so the convention (mirrors op_marker() in
# tools/run_tests.py and check_operator_markers.py) is the ``underscore_``
# prefix: ``underscore_linalg_slogdet``. That name is a valid attribute, so no
# MarkGenerator patching is needed.

# Use linalg-specific square-matrix shapes: one batched small case covers
# the (*, n, n) interface, and 4x4 through 32x32 covers the small/medium
# matrices targeted by this single-program LU implementation.
SLOGDET_SHAPES = [
    (2, 3, 3),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
]


class SlogdetBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = SLOGDET_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            A = torch.randn(shape, dtype=cur_dtype, device=self.device)
            yield (A,)


@pytest.mark.underscore_linalg_slogdet
def test__linalg_slogdet():
    bench = SlogdetBenchmark(
        op_name="_linalg_slogdet",
        torch_op=torch.ops.aten._linalg_slogdet,
        # _linalg_slogdet generated kernel only supports float32 on CUDA.
        dtypes=[torch.float32],
    )
    bench.set_gems(_linalg_slogdet)
    bench.run()
