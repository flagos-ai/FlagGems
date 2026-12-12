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

# Source shapes chosen to cover small, mid, and large compressed grids; each is
# a 2-D compressed sparse column (CSC) matrix.
SPARSE_CSC_TENSOR_SHAPES = [
    (256, 256),
    (512, 128),
    (1024, 1024),
]


def _make_csc(shape, dtype, device, density=0.3):
    """Build a compressed sparse column tensor on the target device."""
    x = torch.randn(shape, dtype=dtype, device=device)
    mask = torch.rand(shape, device=device) < density
    return (x * mask).to_sparse(layout=torch.sparse_csc)


class SparseCscTensorBenchmark(base.Benchmark):
    # The timed operation constructs a CSC container from caller-owned buffers
    # with an explicit size. Both the native baseline and the Gems candidate are
    # pure host-side metadata paths that keep the buffers by reference and launch
    # no device kernel. The operator's only device kernel (size inference when
    # ``size`` is omitted) is exercised by tests/test_sparse_csc_tensor.py, not by
    # this explicit-size benchmark, so there is nothing for --kernel-check to
    # profile here.
    kernel_check_exempt = True

    def set_shapes(self, shape_file_path=None):
        self.shapes = SPARSE_CSC_TENSOR_SHAPES
        self.shape_desc = "M, N (CSC)"

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            sp = _make_csc(shape, cur_dtype, self.device)
            yield (
                sp.ccol_indices(),
                sp.row_indices(),
                sp.values(),
                shape,
                {"dtype": cur_dtype},
            )


@pytest.mark.sparse_csc_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason=(
        "torch aten not support due to: enflame backend has no SparseCSR "
        "kernel for aten::_sparse_csc_tensor_unsafe, so the torch baseline "
        "cannot be timed"
    ),
)
def test_sparse_csc_tensor():
    bench = SparseCscTensorBenchmark(
        op_name="sparse_csc_tensor",
        torch_op=torch.sparse_csc_tensor,
        gems_op=flag_gems.sparse_csc_tensor,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
