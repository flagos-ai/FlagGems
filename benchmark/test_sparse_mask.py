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


def sparse_mask_input_fn(shape, dtype, device):
    # dense and mask must share the same shape; use a square shape.
    n = shape[0] if len(shape) >= 1 else 4
    dense = torch.randn((n, n), dtype=dtype, device=device)
    mask = torch.eye(n, dtype=dtype, device=device).to_sparse()
    yield dense, mask


@pytest.mark.sparse_mask
def test_sparse_mask():
    bench = base.GenericBenchmark(
        input_fn=sparse_mask_input_fn,
        op_name="sparse_mask",
        torch_op=lambda dense, mask: torch.ops.aten.sparse_mask(dense, mask).to_dense(),
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward():
    def torch_op(dense, mask):
        return torch.ops.aten.sparse_mask(dense, mask).to_dense()

    def gems_op(dense, mask):
        return flag_gems.sparse_mask(dense, mask).to_dense()

    bench = base.GenericBenchmark(
        input_fn=sparse_mask_input_fn,
        op_name="sparse_mask_backward",
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
