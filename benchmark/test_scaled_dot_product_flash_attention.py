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

from .base import GenericBenchmark


class FusedValueBenchmark(GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        # B, H, S, D
        self.shapes = [(1, 25, 1025, 128), (2, 8, 512, 128), (1, 16, 2048, 64)]


@pytest.mark.scaled_dot_product_flash_attention
@pytest.mark.parametrize("causal", [False, True])
def test_scaled_dot_product_flash_attention_fused_v(causal):
    def inputs(shape, dtype, device):
        batch, heads, seq, dim = shape
        q, k = (
            torch.randn(batch, seq, heads, dim, device=device, dtype=dtype).transpose(
                1, 2
            )
            for _ in range(2)
        )
        projection = torch.randn(batch, seq, 3, heads, dim, device=device, dtype=dtype)
        v = projection[:, :, 2].transpose(1, 2)
        yield q, k, v, 0.0, causal, False

    bench = FusedValueBenchmark(
        op_name="scaled_dot_product_flash_attention",
        input_fn=inputs,
        torch_op=torch.ops.aten._scaled_dot_product_flash_attention.default,
        gems_op=flag_gems._scaled_dot_product_flash_attention,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
