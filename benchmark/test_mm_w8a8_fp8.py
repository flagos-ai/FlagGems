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

import os

import pytest
import torch
import yaml

import flag_gems

from . import consts
from .mm_w8a8_fp8_utils import (
    prepare_cuda_scaled_mm_inputs,
    record_cuda_scaled_mm_geometry,
)
from .test_blas_perf_parallel import ParallelBlasBenchmark

_MM_W8A8_FP8_OUT_CACHE = {}
_MM_W8A8_FP8_OUT_CACHE_MAX_ENTRIES = 8


def _mm_w8a8_fp8_out_cached(a, b, scale_a, scale_b):
    out_dtype = torch.bfloat16
    device_index = a.device.index if a.device.index is not None else -1
    key = (device_index, a.shape[0], b.shape[1], out_dtype)
    out = _MM_W8A8_FP8_OUT_CACHE.get(key)
    if out is None or out.device != a.device:
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=out_dtype)
        _MM_W8A8_FP8_OUT_CACHE[key] = out
        while len(_MM_W8A8_FP8_OUT_CACHE) > _MM_W8A8_FP8_OUT_CACHE_MAX_ENTRIES:
            _MM_W8A8_FP8_OUT_CACHE.pop(next(iter(_MM_W8A8_FP8_OUT_CACHE)))
    else:
        _MM_W8A8_FP8_OUT_CACHE.pop(key)
        _MM_W8A8_FP8_OUT_CACHE[key] = out
    return flag_gems.mm_w8a8_fp8_out(a, b, scale_a, scale_b, out=out)


def mm_w8a8_fp8_input_fn(b, m, n, k, cur_dtype, device, b_column_major):
    a = torch.randn([m, k], dtype=torch.float32, device=device)
    if b_column_major:
        weight = torch.randn([n, k], dtype=torch.float32, device=device).t()
    else:
        weight = torch.randn([k, n], dtype=torch.float32, device=device)
    if flag_gems.vendor_name == "hygon":
        # Match the installed Hygon deepgemm.fp8_gemm dense contract.
        fp8_max = torch.finfo(cur_dtype).max
        scale_a = a.abs().amax(dim=1).clamp_min(1e-12) / fp8_max
        scale_b = weight.abs().amax(dim=0).clamp_min(1e-12) / fp8_max
        yield (a / scale_a[:, None]).to(cur_dtype), (weight / scale_b[None, :]).to(
            cur_dtype
        ), scale_a, scale_b
        return
    # Quantization and scale preparation stay outside the timed calls.
    scale_a = torch.full(
        (1,),
        0.5,
        dtype=torch.float32,
        device=device,
    )
    scale_b = torch.full(
        (1,),
        1.5,
        dtype=torch.float32,
        device=device,
    )
    yield a.to(cur_dtype), weight.to(cur_dtype), scale_a, scale_b


class MmW8A8Fp8Benchmark(ParallelBlasBenchmark):
    RECORD_PARALLEL_RESULTS = True
    SHAPE_CONFIG_KEYS = ("mm",)
    SHAPE_COST_OP_NAME = "mm"

    def get_parallel_metric_group_size(self, shape):
        return 1

    def get_latency(self, op, *args, **kwargs):
        if flag_gems.vendor_name == "nvidia" and op is self.torch_op:
            args = prepare_cuda_scaled_mm_inputs(*args)
        return super().get_latency(op, *args, **kwargs)

    def _measure_input(self, input, case_id=None, dtype=None):
        metric = super()._measure_input(input, case_id, dtype)
        if flag_gems.vendor_name == "nvidia":
            record_cuda_scaled_mm_geometry(metric, input)
        return metric

    def get_input_iter(self, dtype):
        # Keep row-major A and column-major B for both benchmark paths.
        for b, m, n, k in self.shapes:
            yield from self.input_fn(b, m, n, k, dtype, self.device, True)

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        if not shape_file_path or not os.path.isfile(shape_file_path):
            return
        with open(shape_file_path, "r", encoding="utf-8") as shape_file:
            yaml_config = yaml.safe_load(shape_file) or {}
        if "mm" not in yaml_config:
            return
        self.shapes = [
            tuple(shape)
            for shape in yaml_config["mm"].get("shapes", self.DEFAULT_SHAPES)
        ]
        self.shape_desc = yaml_config["mm"].get("shape_desc", self.shape_desc)

    def get_tflops(self, op, *args, **kwargs):
        return args[0].shape[0] * args[0].shape[1] * args[1].shape[1] * 2


@pytest.mark.mm_w8a8
def test_mm_w8a8_fp8(monkeypatch):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame backend: benchmark/consts.get_fp8_dtype() returns None when "
            "flag_gems.device != 'cuda', so the shared harness feeds non-FP8 "
            "tensors to both the FP8-only mm_w8a8_fp8 kernel and the native "
            "torch._scaled_mm baseline"
        )
    if not {"mm_w8a8_fp8", "mm_w8a8_fp8_out"} <= vars(flag_gems).keys():
        pytest.skip("mm_w8a8_fp8 benchmark requires a supported FP8 backend")

    # Scope expanded tuning to this benchmark; preserve explicit user settings.
    if "USE_FLAGTUNE" not in os.environ:
        if flag_gems.vendor_name == "mthreads":
            # Parallel workers import the package again. Avoid enabling unrelated
            # operators through their inherited environment during that import.
            flag_gems.flagtune(include=["mm_w8a8_fp8"])
        elif flag_gems.vendor_name == "nvidia":
            monkeypatch.setenv("USE_FLAGTUNE", "1")

    vendor_outputs = {}

    def torch_fp8_mm(a, b, scale_a, scale_b):
        if flag_gems.vendor_name == "hygon":
            import deepgemm

            key = (a.device, a.shape[0], b.shape[1])
            if key not in vendor_outputs:
                vendor_outputs[key] = torch.empty(
                    (a.shape[0], b.shape[1]), device=a.device, dtype=torch.bfloat16
                )
            out = vendor_outputs[key]
            deepgemm.fp8_gemm((a, scale_a), (b.T, scale_b), out)
            return out
        return torch._scaled_mm(
            a,
            b,
            scale_a,
            scale_b,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )

    bench = MmW8A8Fp8Benchmark(
        input_fn=mm_w8a8_fp8_input_fn,
        op_name="mm_w8a8",
        torch_op=torch_fp8_mm,
        dtypes=(
            [torch.float8_e4m3fn]
            if flag_gems.vendor_name == "mthreads"
            else consts.FP8_DTYPES
        ),
    )
    bench.set_gems(_mm_w8a8_fp8_out_cached)
    bench.run()
