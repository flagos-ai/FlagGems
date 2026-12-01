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

import json
import os
from importlib import import_module
from statistics import median

import pytest
import torch

import flag_gems

from . import base
from .test_conv2d import _input_fn

pytestmark = [
    pytest.mark.conv2d,
    pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend only"),
    pytest.mark.skipif(
        not os.environ.get("FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR"),
        reason="Build and enable the Ascend Conv2D kernels for this benchmark",
    ),
]

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class AscendConv2DBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        implementation = import_module(flag_gems.conv2d.__module__)
        self.shapes = list(implementation._WORKLOADS)


def test_conv2d_ascend_eager():
    bench = AscendConv2DBenchmark(
        op_name="conv2d",
        torch_op=torch.nn.functional.conv2d,
        input_fn=_input_fn,
        dtypes=list(_DTYPES),
    )
    bench.set_gems(flag_gems.conv2d)
    bench.run()


@pytest.mark.parametrize("case", (0, 3), ids=("core1", "core4"))
@pytest.mark.parametrize("dtype", _DTYPES[:2])
def test_conv2d_ascend_graph(case, dtype):
    implementation = import_module(flag_gems.conv2d.__module__)
    (kwargs,) = next(
        _input_fn(implementation._WORKLOADS[case], dtype, flag_gems.device)
    )
    x, w = kwargs["input"], kwargs["weight"]
    plan = implementation._prepare_conv2d(**kwargs)
    assert plan is not None
    npu = implementation.torch_device_fn
    stream = npu.Stream(device=x.device)
    npu.synchronize()
    with npu.stream(stream):
        plan(x, w)
    npu.synchronize()

    graph = npu.NPUGraph()
    with npu.graph(graph, stream=stream):
        plan(x, w)
    with npu.stream(stream):
        for _ in range(10):
            graph.replay()
        samples = []
        for _ in range(5):
            start = npu.Event(enable_timing=True)
            end = npu.Event(enable_timing=True)
            start.record(stream)
            for _ in range(30):
                graph.replay()
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 30)

    print(
        json.dumps(
            {
                "op": "conv2d",
                "case": f"core{case + 1}",
                "dtype": str(dtype).removeprefix("torch."),
                "mode": "npu_graph_fixed_addresses",
                "latency_us": median(samples),
                "samples_us": samples,
            }
        )
    )
