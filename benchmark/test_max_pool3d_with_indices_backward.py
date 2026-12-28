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

from . import base, consts, utils
from .cases import BenchmarkCasePlan

SHAPES_5D = (
    (4, 3, 16, 56, 56),  # Input video frame
    (8, 64, 8, 28, 28),  # Early 3D-ResNet layer
    (16, 128, 4, 14, 14),  # Mid 3D-ResNet layer
    (32, 256, 2, 7, 7),  # Late 3D-ResNet layer
)


def max_pool3d_backward_cases(shape, dtype):
    yield BenchmarkCasePlan(
        shape={"input": shape},
        params=dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
    )
    if (
        base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE
        and min(shape[-3:]) > 5
    ):
        yield BenchmarkCasePlan(
            shape={"input": shape},
            params=dict(
                kernel_size=(2, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
                dilation=1,
                ceil_mode=False,
            ),
        )


def max_pool3d_backward_inputs(plan, dtype, device):
    inp = utils.generate_tensor_input(plan.shape["input"], dtype, device)
    params = plan.params
    output, indices = torch.nn.functional.max_pool3d(inp, return_indices=True, **params)
    return (
        torch.randn_like(output),
        inp,
        params["kernel_size"],
        params["stride"],
        params["padding"],
        params["dilation"],
        params["ceil_mode"],
        indices,
    )


class MaxPool3dBackwardBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES_5D


@pytest.mark.max_pool3d_with_indices_backward
def test_max_pool3d_with_indices_backward():
    bench = MaxPool3dBackwardBenchmark(
        case_fn=max_pool3d_backward_cases,
        build_inputs_fn=max_pool3d_backward_inputs,
        op_name="max_pool3d_with_indices_backward",
        torch_op=torch.ops.aten.max_pool3d_with_indices_backward,
        gems_op=flag_gems.max_pool3d_with_indices_backward,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
