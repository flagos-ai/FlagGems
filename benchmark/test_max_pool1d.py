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

from typing import Generator

import pytest
import torch

import flag_gems

from . import base, consts, utils


class MaxPool1dBenchmark(base.GenericBenchmark):
    def get_input_iter(self, dtype) -> Generator:
        shapes_3d = [
            (4, 3, 224),
            (16, 64, 128),
            (32, 128, 64),
            (64, 256, 32),
            (128, 512, 16),
        ]
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            shapes_3d.extend(
                [
                    (32, 64, 137),
                    (64, 256, 1024),
                    (16, 64, 8192),
                ]
            )

        for shape in shapes_3d:
            yield from self.input_fn(shape, dtype, self.device)


def max_pool1d_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)

    # Common case
    yield inp, {
        "kernel_size": [3],
        "stride": [2],
        "padding": [1],
        "dilation": [1],
        "ceil_mode": False,
    }

    if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
        # With dilation (Ascend native aclnnMaxPool only supports dilation=1)
        if flag_gems.vendor_name != "ascend":
            yield inp, {
                "kernel_size": [3],
                "stride": [2],
                "padding": [1],
                "dilation": [2],
                "ceil_mode": False,
            }

        # With ceil_mode
        yield inp, {
            "kernel_size": [3],
            "stride": [2],
            "padding": [1],
            "dilation": [1],
            "ceil_mode": True,
        }

        # Additional real-world 1D pooling kernel/stride patterns
        if shape[-1] >= 32 and shape[-1] <= 1024 and shape[-1] % 4 == 0:
            yield inp, {
                "kernel_size": [2],
                "stride": [2],
                "padding": [0],
                "dilation": [1],
                "ceil_mode": False,
            }
            yield inp, {
                "kernel_size": [5],
                "stride": [2],
                "padding": [2],
                "dilation": [1],
                "ceil_mode": False,
            }
            yield inp, {
                "kernel_size": [4],
                "stride": [4],
                "padding": [0],
                "dilation": [1],
                "ceil_mode": False,
            }
            yield inp, {
                "kernel_size": [3],
                "stride": [1],
                "padding": [1],
                "dilation": [1],
                "ceil_mode": False,
            }


@pytest.mark.max_pool1d
def test_max_pool1d():
    bench = MaxPool1dBenchmark(
        input_fn=max_pool1d_input_fn,
        op_name="max_pool1d",
        torch_op=torch.ops.aten.max_pool1d,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
