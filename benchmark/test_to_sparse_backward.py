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


class ToSparseBackwardBenchmark(base.Benchmark):
    # There is no public aten::to_sparse_backward schema; compare the
    # materialization through PyTorch autograd instead of registering a
    # nonexistent dispatcher key.
    kernel_check_exempt = True
    cpu_only_baseline = True

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1024,), (256, 256), (32, 64, 128)]

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            input = torch.randn(shape, dtype=cur_dtype, device=self.device)
            grad = torch.randn(shape, dtype=cur_dtype, device=self.device)
            yield grad, input


def _autograd_backward(grad, input):
    input = input.detach().requires_grad_(True)
    sparse = input.to_sparse()
    (grad_input,) = torch.autograd.grad(sparse, input, grad.to_sparse())
    return grad_input


@pytest.mark.to_sparse_backward
def test_to_sparse_backward():
    bench = ToSparseBackwardBenchmark(
        op_name="to_sparse_backward",
        torch_op=_autograd_backward,
        gems_op=flag_gems.to_sparse_backward,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
