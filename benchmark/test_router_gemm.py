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

from . import base, consts
from .gemm_shapes import CORE_SHAPES, gemm_layouts

ROUTER_GEMM_SHAPES = [
    (1, 8, 4096),
    (16, 8, 4096),
    (64, 8, 4096),
    (256, 8, 4096),
    (1024, 8, 4096),
    (4096, 8, 4096),
    (64, 64, 7168),
    (256, 64, 7168),
    (1024, 128, 7168),
    (4096, 128, 7168),
]


def torch_router_gemm(x, weight):
    return torch.mm(x, weight.t()).to(torch.float32)


class RouterGemmBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]
    DEFAULT_SHAPES = ROUTER_GEMM_SHAPES
    DEFAULT_SHAPE_FILES = CORE_SHAPES

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shape_desc = "M, N, K"

    def set_shapes(self, shape_file_path=None):
        if flag_gems.vendor_name == "mthreads":
            super().set_shapes(shape_file_path or CORE_SHAPES)
            shapes = []
            for shape in self.shapes:
                if len(shape) == 4 and shape[0] == 1:
                    shape = shape[1:]
                if len(shape) != 3:
                    raise ValueError(
                        "router_gemm requires (M, N, K) or (1, M, N, K) shapes"
                    )
                shapes.append(shape)
            self.shapes = shapes
        else:
            self.shapes = ROUTER_GEMM_SHAPES[:]
        self.shape_desc = "M, N, K"

    def get_input_iter(self, dtype) -> Generator:
        for m, n, k in self.shapes:
            layouts = (
                gemm_layouts(self.op_name, (m, n, k))
                if flag_gems.vendor_name == "mthreads"
                else (True,)
            )
            for column_major in layouts:
                x = torch.randn((m, k), dtype=dtype, device=self.device)
                weight = (
                    torch.randn((n, k), dtype=dtype, device=self.device)
                    if column_major
                    else torch.randn((k, n), dtype=dtype, device=self.device).t()
                )
                yield x, weight

    def get_tflops(self, op, *args, **kwargs):
        x, weight = args[0], args[1]
        m, k = x.shape
        n = weight.shape[0]
        return 2 * m * n * k


@pytest.mark.router_gemm
@pytest.mark.op_timeout(3600)
def test_perf_router_gemm():
    bench = RouterGemmBenchmark(
        op_name="router_gemm",
        torch_op=torch_router_gemm,
        gems_op=flag_gems.router_gemm,
        dtypes=consts.FP16_BF16_DTYPES,
    )
    bench.run()
