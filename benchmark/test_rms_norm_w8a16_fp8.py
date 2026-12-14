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
import yaml

import flag_gems
from flag_gems.ops.rms_norm_w8a16_fp8 import rms_norm_w8a16_fp8
from flag_gems.runtime import torch_device_fn

from . import base
from .test_blas_perf_parallel import ParallelBenchmarkMixin

GROUP_SIZE = 128


def _fp8_available():
    if not hasattr(torch, "float8_e4m3fn") or not torch_device_fn.is_available():
        return False
    if flag_gems.vendor_name == "mthreads":
        return torch_device_fn.get_device_capability()[0] >= 3
    if flag_gems.vendor_name in ("thead", "metax", "hygon", "enflame"):
        return True
    return (
        flag_gems.vendor_name == "nvidia" and torch.cuda.get_device_capability()[0] >= 9
    )


def _torch_rms_norm(x, shape, weight_fp8, weight_scale, weight_ref):
    return torch.nn.functional.rms_norm(x, shape, weight_ref, eps=1e-5)


def _gems_rms_norm_w8a16_fp8(x, shape, weight_fp8, weight_scale, weight_ref):
    return rms_norm_w8a16_fp8(
        x, shape, weight_fp8, weight_scale, eps=1e-5, group_size=GROUP_SIZE
    )


class RmsNormW8A16FP8Benchmark(ParallelBenchmarkMixin, base.Benchmark):
    DEFAULT_SHAPE_DESC = "M, N"
    RECORD_PARALLEL_RESULTS = True
    DEFAULT_SHAPES = [
        (1, 4096),
        (16, 4096),
        (64, 4096),
        (256, 4096),
        (1024, 4096),
        (1, 8192),
        (64, 8192),
        (256, 8192),
        (1, 16384),
        (64, 16384),
        (1, 32768),
        (64, 32768),
        (4096, 4096),
        (16, 33024),
    ]

    def set_shapes(self, shape_file_path=None):
        self.shapes = self.DEFAULT_SHAPES[:]
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        if shape_file_path is None:
            return
        with open(shape_file_path) as shape_file:
            config = yaml.safe_load(shape_file)
        for key in (self.op_name, type(self).__name__):
            if key in config:
                self.shapes = [
                    tuple(shape)
                    for shape in config[key].get("shapes", self.DEFAULT_SHAPES)
                ]
                self.shape_desc = config[key].get("shape_desc", self.DEFAULT_SHAPE_DESC)
                return

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            _, n = shape
            x = torch.randn(shape, dtype=dtype, device=self.device)
            weight = torch.randn(n, dtype=dtype, device=self.device)
            grouped = weight.float().reshape(-1, GROUP_SIZE)
            scales = (grouped.abs().amax(-1) / 448.0).clamp(min=1e-8).to(dtype)
            weight_fp8 = (
                (grouped / scales.float()[:, None])
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
                .reshape(n)
            )
            # The Torch BF16 baseline uses the same effective quantized weight.
            # Quantization and reference dequantization are outside timing.
            weight_ref = (
                (weight_fp8.float().reshape(-1, GROUP_SIZE) * scales.float()[:, None])
                .reshape(n)
                .to(dtype)
            )
            yield x, (n,), weight_fp8, scales, weight_ref


@pytest.mark.rms_norm_w8a16
@pytest.mark.skipif(not _fp8_available(), reason="Requires FP8 E4M3FN support")
def test_rms_norm_w8a16_fp8():
    print("Baseline: Torch BF16 (torch.nn.functional.rms_norm)")
    bench = RmsNormW8A16FP8Benchmark(
        op_name="rms_norm_w8a16",
        torch_op=_torch_rms_norm,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_rms_norm_w8a16_fp8)
    bench.run()
