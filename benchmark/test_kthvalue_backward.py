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


def _kthvalue_backward_input_fn(shape, dtype, device):
    x = torch.randn(shape, device=device, dtype=dtype)
    k = 2 if shape[-1] > 2 else shape[-1]
    if flag_gems.vendor_name == "enflame":
        # device aten torch.kthvalue emits corrupted int64 indices on GCU
        values, indices = torch.kthvalue(x.cpu(), k, dim=-1)
        values = values.to(device)
        indices = indices.to(device)
    else:
        values, indices = torch.kthvalue(x, k, dim=-1)
    grad = torch.randn_like(values)
    yield grad, indices, list(shape), -1, False


def _torch_kthvalue_backward(grad, indices, input_size, dim, keepdim):
    if not keepdim:
        grad = grad.unsqueeze(dim)
        indices = indices.unsqueeze(dim)
    return grad.new_zeros(input_size).scatter_(dim, indices, grad)


class KthvalueBackwardBenchmark(base.GenericBenchmarkExcluse1D):
    def set_shapes(self, shape_file_path=None):
        # 2D shapes for kthvalue along last dimension, exercising different
        # dim sizes and batch sizes (mirrors benchmark/test_kthvalue.py).
        self.shapes = [
            (1024, 256),
            (4096, 64),
            (16384, 128),
            (512, 512),
            (2048, 512),
        ]


@pytest.mark.kthvalue_backward
def test_kthvalue_backward():
    bench = KthvalueBackwardBenchmark(
        op_name="kthvalue_backward",
        torch_op=_torch_kthvalue_backward,
        baseline_note="PyTorch zero initialization and scatter using saved indices",
        # Benchmark uses float32 only because topk gemm kernel operates in
        # float32; the kthvalue op auto-converts non-fp32 inputs internally.
        dtypes=[torch.float32],
        input_fn=_kthvalue_backward_input_fn,
        gems_op=flag_gems.kthvalue_backward,
    )
    bench.run()
