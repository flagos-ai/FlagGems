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

from flag_gems.ops.avg_pool3d import pool3d_output_size

from . import base, consts, utils
from .test_avg_pool3d_perf import AVG_POOL3D_SHAPES, avg_pool3d_params


class AvgPool3dBackwardBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = AVG_POOL3D_SHAPES


def avg_pool3d_backward_case_fn(shape, dtype):
    for params in avg_pool3d_params(shape):
        grad_shape = (
            *shape[:2],
            *(
                pool3d_output_size(
                    size,
                    params["kernel_size"],
                    params["stride"],
                    params["padding"],
                    1,
                    params["ceil_mode"],
                )
                for size in shape[2:]
            ),
        )
        yield base.BenchmarkCasePlan(
            shape={"input": shape, "grad_output": grad_shape}, params=params
        )


def build_avg_pool3d_backward_inputs(plan, dtype, device):
    inp = utils.generate_tensor_input(plan.shape["input"], dtype, device)
    grad = utils.generate_tensor_input(plan.shape["grad_output"], dtype, device)
    return (
        grad,
        inp,
        {
            **plan.params,
            "kernel_size": (plan.params["kernel_size"],) * 3,
            "stride": (plan.params["stride"],) * 3,
            "padding": (plan.params["padding"],) * 3,
        },
    )


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for aten::avg_pool3d_backward; its CPU fallback "
        "cannot serve the benchmark, so there is no native baseline"
    ),
)
@pytest.mark.avg_pool3d_backward
def test_perf_avg_pool3d_backward():
    bench = AvgPool3dBackwardBenchmark(
        case_fn=avg_pool3d_backward_case_fn,
        build_inputs_fn=build_avg_pool3d_backward_inputs,
        op_name="avg_pool3d_backward",
        torch_op=torch.ops.aten.avg_pool3d_backward.default,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
