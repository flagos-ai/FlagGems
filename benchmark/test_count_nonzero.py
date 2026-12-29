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

import random

import pytest
import torch

import flag_gems

from . import base, consts


class AscendCountNonzeroBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(64, 1024), (64, 2048), (512, 4096), (512, 8192)]


@pytest.mark.count_nonzero
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend" or "910B2" not in torch.npu.get_device_name(),
    reason="Ascend 910B2 count_nonzero last-dimension reduction",
)
def test_ascend_count_nonzero_rows():
    def inputs(shape, dtype, device):
        yield torch.randint(0, 2, shape, dtype=dtype, device=device), -1

    AscendCountNonzeroBenchmark(
        op_name="count_nonzero",
        input_fn=inputs,
        torch_op=torch.count_nonzero,
        gems_op=flag_gems.count_nonzero,
        dtypes=[torch.int32, torch.float32],
    ).run()


@pytest.mark.count_nonzero
def test_count_nonzero():
    def count_nonzero_input_fn(shape, dtype, device):
        inp = torch.randn(shape, dtype=dtype, device=device)
        dim = random.choice([None, 0, 1])

        yield inp, dim

    bench = base.GenericBenchmark2DOnly(
        input_fn=count_nonzero_input_fn,
        op_name="count_nonzero",
        torch_op=torch.count_nonzero,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
