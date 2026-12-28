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


def compressed_input_fn(shape, dtype, device):
    n = shape[0]
    crow = torch.tensor([0, n], dtype=torch.int64, device=device)
    col = torch.arange(n, dtype=torch.int64, device=device)
    values = torch.randn(n, dtype=dtype, device=device)
    yield crow, col, values


@pytest.mark.sparse_compressed_tensor
def test_sparse_compressed_tensor():
    def torch_op(ci, pi, v):
        return torch.sparse_compressed_tensor(
            ci, pi, v, (len(ci) - 1, len(pi)), layout=torch.sparse_csr
        )

    def gems_op(ci, pi, v):
        return flag_gems.sparse_compressed_tensor(
            ci, pi, v, (len(ci) - 1, len(pi)), layout=torch.sparse_csr
        )

    bench = base.GenericBenchmark(
        input_fn=compressed_input_fn,
        op_name="sparse_compressed_tensor",
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.sparse_compressed_tensor_backward
def test_sparse_compressed_tensor_backward():
    def torch_op(ci, pi, v):
        out = torch.sparse_compressed_tensor(
            ci, pi, v, (len(ci) - 1, len(pi)), layout=torch.sparse_csr
        )
        return out.to_dense()

    def gems_op(ci, pi, v):
        out = flag_gems.sparse_compressed_tensor(
            ci, pi, v, (len(ci) - 1, len(pi)), layout=torch.sparse_csr
        )
        return out.to_dense()

    bench = base.GenericBenchmark(
        input_fn=compressed_input_fn,
        op_name="sparse_compressed_tensor_backward",
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
