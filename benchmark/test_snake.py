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

from . import base


def _reference(x, alpha):
    a = alpha[None, :, None]
    return x + (a + 1e-9).reciprocal() * torch.sin(x * a).square()


class SnakeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, channels, samples"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 64, 35521), (1, 128, 11840), (1, 256, 2368), (2, 64, 513)]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            x = torch.randn(shape, dtype=dtype, device=self.device)
            alpha = torch.rand(shape[1], dtype=torch.float32, device=self.device) + 0.25
            yield x, alpha


@pytest.mark.snake
def test_snake():
    SnakeBenchmark(
        op_name="snake",
        torch_op=_reference,
        gems_op=flag_gems.snake,
        dtypes=[torch.float16],
    ).run()
