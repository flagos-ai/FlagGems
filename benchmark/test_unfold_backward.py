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


class MetaXOverlapAddBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, width, expanded"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (1, n, expanded) for n in (91468, 390736) for expanded in (False, True)
        ]

    def get_input_iter(self, dtype):
        for batch, width, expanded in self.shapes:
            frames = (width - 16) // 4 + 1
            grad = torch.randn(
                batch, 1 if expanded else frames, 16, device=self.device, dtype=dtype
            )
            yield grad.expand(batch, frames, 16), [batch, width], 1, 16, 4

    def record_shapes(self, grad, sizes, dim, size, step):
        return *sizes, grad.stride(1) == 0


@pytest.mark.unfold_backward
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX strided windows")
def test_metax_overlap_add():
    MetaXOverlapAddBenchmark(
        op_name="unfold_backward",
        torch_op=torch.ops.aten.unfold_backward.default,
        gems_op=flag_gems.unfold_backward,
        dtypes=[torch.float32],
    ).run()
