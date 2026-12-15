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


class SparseToDenseBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(256, 256), (1024, 1024)]
        self.shape_desc = "rows, columns"

    def get_input_iter(self, cur_dtype):
        generator = torch.Generator().manual_seed(0)
        for rows, columns in self.shapes:
            nnz = rows * columns // 100
            flat = (
                torch.randperm(rows * columns, generator=generator)[:nnz].sort().values
            )
            indices = torch.stack((flat // columns, flat % columns))
            values = torch.randn(nnz, generator=generator).to(cur_dtype)
            for coalesced in (True, False):
                if coalesced:
                    coords, payload = indices, values
                else:
                    # Exercise accumulation as well as the unique-index store path.
                    coords = torch.cat((indices, indices[:, : nnz // 2]), dim=1)
                    payload = torch.cat((values, values[: nnz // 2]))
                yield (
                    torch.sparse_coo_tensor(
                        coords.to(self.device),
                        payload.to(self.device),
                        (rows, columns),
                        is_coalesced=coalesced,
                    ),
                )


@pytest.mark.sparse_to_dense
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon" or not hasattr(torch, "flagos"),
    reason="requires Hygon FlagOS",
)
def test_sparse_to_dense():
    SparseToDenseBenchmark(
        op_name="sparse_to_dense",
        torch_op=torch.Tensor.to_dense,
        gems_op=flag_gems.sparse_to_dense,
        dtypes=[torch.float32],
    ).run()
