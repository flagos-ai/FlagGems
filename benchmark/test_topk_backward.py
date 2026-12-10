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


def _topk_backward_input_fn(shape, cur_dtype, device):
    k = 5 if shape[-1] > 5 else shape[-1]
    x = torch.randn(shape, device=device, dtype=cur_dtype)
    _, indices = torch.topk(x, k, dim=-1)
    grad = torch.randn_like(_)
    yield grad, indices, list(shape), -1


@pytest.mark.topk_backward
def test_topk_backward():
    bench = base.GenericBenchmark(
        op_name="topk_backward",
        input_fn=_topk_backward_input_fn,
        torch_op=None,
        dtypes=consts.FLOAT_DTYPES,
        gems_op=flag_gems.topk_backward,
    )
    bench.run()
