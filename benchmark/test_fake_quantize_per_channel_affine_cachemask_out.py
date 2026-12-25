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

from itertools import product

import pytest
import torch

import flag_gems

from . import base, consts
from .test_fake_quantize_per_channel_affine_cachemask import (
    BenchmarkFakeQuantizePerChannelAffineCachemask,
)


class BenchmarkFakeQuantizePerChannelAffineCachemaskOut(
    BenchmarkFakeQuantizePerChannelAffineCachemask
):
    # torch_npu dispatches this ATen overload through the CPU fallback.
    cpu_only_baseline = flag_gems.vendor_name == "ascend"

    def get_input_iter(self, dtype):
        for case in self.get_case_iter(dtype):
            yield self.build_inputs(case)

    def get_case_iter(self, dtype):
        for ordinal, (shape, axis) in enumerate(
            product(self.shapes, self.axis_configs)
        ):
            plan = base.BenchmarkCasePlan(
                shape=shape,
                params={"axis": axis, "quant_min": 0, "quant_max": 255},
                builder_args=(shape, axis),
            )
            yield self._case_from_plan(dtype, ordinal, plan)

    def build_inputs(self, case):
        (plan,) = case.builder_args
        shape, axis = plan.builder_args
        args = self._build_inputs(case.dtype, shape, axis)
        input = args[0]
        return *args, {
            "out0": torch.empty_like(input),
            "out1": torch.empty_like(input, dtype=torch.bool),
        }


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
def test_fake_quantize_per_channel_affine_cachemask_out():
    bench = BenchmarkFakeQuantizePerChannelAffineCachemaskOut(
        op_name="fake_quantize_per_channel_affine_cachemask_out",
        torch_op=torch.ops.aten.fake_quantize_per_channel_affine_cachemask.out,
        gems_op=flag_gems.fake_quantize_per_channel_affine_cachemask_out,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
