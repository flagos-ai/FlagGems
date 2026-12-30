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

import math

import pytest
import torch

import flag_gems
from flag_gems.utils import shape_utils

from . import base, consts, utils


class TensorSelectBenchmark(base.GenericBenchmark2DOnly):
    def set_more_metrics(self):
        return ["gbps"]

    def set_more_shapes(self):
        # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        if flag_gems.vendor_name == "kunlunxin":
            return []

        shapes = super().set_more_shapes()
        shapes = [
            # this filter is for scatter
            shape
            for shape in shapes
            if len(shape) == 2 and shape[0] > 16 and shape[1] > 16
        ]
        return shapes


def _input_fn(shape, cur_dtype, device):
    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    threshold = 0.1
    dim = 0
    index_size = inp.size(dim)

    index = torch.randint(
        0, index_size, [math.floor(index_size * threshold)], device=device
    )
    yield inp, dim, index


def _get_gbps(bench_fn_args, latency):
    inp = bench_fn_args[0]
    dim = bench_fn_args[1]
    io_amount = shape_utils.size_in_bytes(inp) * 2 // inp.size(dim)
    return io_amount * 1e-9 / (latency * 1e-3)


@pytest.mark.index_select
def test_index_select():
    bench = TensorSelectBenchmark(
        op_name="index_select",
        input_fn=_input_fn,
        torch_op=torch.index_select,
        dtypes=consts.FLOAT_DTYPES,
        get_gbps=_get_gbps,
    )
    bench.run()


class IndexSelectHostBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(64, 8), (2048, 8), (8192, 8)]

    def get_input_iter(self, dtype):
        for n, width in self.shapes:
            x = torch.arange(n * width, device=self.device).reshape(n, width).to(dtype)
            index = torch.arange(n, device=self.device, dtype=torch.int64)
            yield x, 0, index


@pytest.mark.index_select
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX metadata shapes")
def test_metax_index_select_native_benchmark():
    bench = IndexSelectHostBenchmark(
        op_name="index_select", torch_op=torch.index_select, dtypes=[torch.float32]
    )
    bench.set_gems(flag_gems.index_select)
    bench.run()


class AscendIndexSelectBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        x = torch.randn((1048576, 64), dtype=dtype, device=self.device)
        ids = torch.randint(0, x.size(0), (32768,), device=self.device)
        yield x, 0, ids


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend index_select workload"
)
def test_index_select_ascend_tiles():
    bench = AscendIndexSelectBenchmark(
        op_name="index_select", torch_op=torch.index_select, dtypes=[torch.bfloat16]
    )
    bench.set_gems(flag_gems.index_select)
    bench.run()
