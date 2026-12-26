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


def _reference(q, k, phases):
    def rotate(x):
        d = phases.size(-1)
        prefix = x[..., :d].float()
        pairs = torch.stack((-prefix[..., 1::2], prefix[..., ::2]), dim=-1).flatten(-2)
        rotated = prefix * phases.cos() + pairs * phases.sin()
        return torch.cat((rotated.half(), x[..., d:]), dim=-1)

    return rotate(q), rotate(k)


class PartialRotaryQKBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "batch, tokens, width, rotary"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (2, 1, 1024, 64),
            (2, 386, 1024, 64),
            (2, 614, 1024, 64),
            (1, 1110, 1024, 64),
        ]

    def get_input_iter(self, dtype):
        for b, t, d, r in self.shapes:
            q, k, _ = torch.randn(b, t, d * 3, device=self.device, dtype=dtype).chunk(
                3, -1
            )
            phases = torch.randn(1, t, r, device=self.device, dtype=torch.float32)
            yield q, k, phases


@pytest.mark.partial_rotary_qk
def test_partial_rotary_qk():
    PartialRotaryQKBenchmark(
        op_name="partial_rotary_qk",
        torch_op=_reference,
        gems_op=flag_gems.partial_rotary_qk,
        dtypes=[torch.float16],
    ).run()
