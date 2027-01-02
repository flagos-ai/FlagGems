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

from . import base, consts

# Shapes for prelu_kernel_backward benchmark
PRELU_KERNEL_BACKWARD_SHAPES = [
    (16, 128, 64, 1280),  # Large 4D shape
    (1024, 1024),  # 2D
    (16, 7, 57, 32, 29),  # 5D
]


def case_fn(shape, dtype):
    yield base.BenchmarkCasePlan(shape={"input": list(shape)}, builder_args=(shape,))


def build_inputs_fn(plan, dtype, device):
    (shape,) = plan.builder_args
    grad_output = torch.randn(shape, dtype=dtype, device=device)
    x = torch.randn(shape, dtype=dtype, device=device)
    weight = torch.tensor([0.25], dtype=dtype, device=device)
    return grad_output, x, weight


class PReluKernelBackwardBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = PRELU_KERNEL_BACKWARD_SHAPES


@pytest.mark.prelu_kernel_backward
def test_prelu_kernel_backward():
    bench = PReluKernelBackwardBenchmark(
        case_fn=case_fn,
        build_inputs_fn=build_inputs_fn,
        op_name="prelu_kernel_backward",
        torch_op=torch.ops.aten._prelu_kernel_backward,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
