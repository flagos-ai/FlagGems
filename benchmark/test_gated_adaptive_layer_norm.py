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


def _reference(x, update, gate, shift, scale):
    residual = x + update * gate[:, None]
    norm = torch.nn.functional.layer_norm(residual.float(), (x.shape[-1],), eps=1e-6)
    return residual, norm * (1 + scale[:, None]) + shift[:, None]


class GatedAdaptiveLayerNormBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, tokens, width"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(2, 17, 1024), (2, 614, 1024), (2, 1110, 1024), (4, 129, 768)]

    def get_input_iter(self, dtype):
        for b, t, d in self.shapes:
            x = torch.randn(b, t, d, device=self.device, dtype=dtype)
            update = torch.randn_like(x)
            packed = torch.randn(b, 6 * d, device=self.device, dtype=dtype)
            gate, shift, scale = packed.chunk(6, dim=-1)[2:5]
            yield x, update, gate, shift, scale


@pytest.mark.gated_adaptive_layer_norm
def test_gated_adaptive_layer_norm():
    GatedAdaptiveLayerNormBenchmark(
        op_name="gated_adaptive_layer_norm",
        torch_op=_reference,
        gems_op=flag_gems.gated_adaptive_layer_norm,
        dtypes=[torch.float16],
    ).run()
