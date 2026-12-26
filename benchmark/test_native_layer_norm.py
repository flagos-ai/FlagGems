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


class MetaXNativeLayerNormBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            x = torch.randn(shape, dtype=dtype, device=self.device)
            norm = shape[-1:]
            weight = torch.randn(norm, dtype=dtype, device=self.device)
            bias = torch.randn_like(weight)
            yield x, norm, weight, bias, 1e-5


@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX dispatch")
@pytest.mark.native_layer_norm
def test_metax_native_layer_norm():
    bench = MetaXNativeLayerNormBenchmark(
        op_name="native_layer_norm",
        torch_op=torch.ops.aten.native_layer_norm.default,
        dtypes=[torch.float16],
    )
    bench.set_gems(flag_gems.native_layer_norm)
    bench.run()
