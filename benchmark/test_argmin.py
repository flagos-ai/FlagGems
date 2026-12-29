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

from . import base, consts


@pytest.mark.argmin
def test_argmin():
    bench = base.UnaryReductionBenchmark(
        op_name="argmin", torch_op=torch.argmin, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


class MetaxArgminBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 128000), (8, 128001), (16, 131072), (32, 262144)]


@pytest.mark.argmin
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 argmin last-dimension reduction",
)
def test_metax_argmin_rows():
    def inputs(shape, dtype, device):
        yield torch.randn(shape, dtype=dtype, device=device), -1

    MetaxArgminBenchmark(
        op_name="argmin",
        input_fn=inputs,
        torch_op=torch.argmin,
        gems_op=flag_gems.argmin,
        dtypes=[torch.float32, torch.float16, torch.bfloat16],
    ).run()
