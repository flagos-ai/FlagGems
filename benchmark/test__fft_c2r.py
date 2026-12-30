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


class FftC2RBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (16, 64),
            (64, 128),
            (64, 256),
            (128, 256),
        ]

    def set_more_shapes(self):
        return []


def _input_fn(shape, dtype, device):
    x = torch.randn(shape, dtype=dtype, device=device)
    z = torch.ops.aten._fft_r2c(x, [x.ndim - 1], 0, True)
    yield z, [z.ndim - 1], 2, shape[-1]


@pytest.mark.fft_c2r
def test__fft_c2r():
    bench = FftC2RBenchmark(
        input_fn=_input_fn,
        op_name="_fft_c2r",
        torch_op=torch.ops.aten._fft_c2r,
        gems_op=flag_gems._fft_c2r,
        dtypes=[torch.float32],
    )
    bench.run()
