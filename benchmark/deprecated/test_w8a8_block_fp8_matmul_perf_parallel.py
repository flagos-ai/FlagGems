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
from typing import Generator

import pytest
import torch
import yaml

import flag_gems

from .. import consts
from ..base import Benchmark
from ..conftest import Config
from ..consts import DEFAULT_METRICS, BenchLevel, BenchmarkMetrics
from ..test_blas_perf_parallel import (
    PARALLEL_WORKER_ENV,
    BlasBenchmark,
    ParallelBenchmarkMixin,
)

try:
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        w8a8_triton_block_scaled_mm as vllm_w8a8_triton_block_scaled_mm,
    )

    VLLM_W8A8_BLOCK_FP8_AVAILABLE = True
except Exception:
    vllm_w8a8_triton_block_scaled_mm = None
    VLLM_W8A8_BLOCK_FP8_AVAILABLE = False


try:
    from vllm.utils.deep_gemm import (
        fp8_gemm_nt,
        is_deep_gemm_supported,
        transform_sf_into_required_layout,
    )

    DEEPGEMM_AVAILABLE = is_deep_gemm_supported()
except Exception:
    fp8_gemm_nt = None
    transform_sf_into_required_layout = None
    DEEPGEMM_AVAILABLE = False


DEEPGEMM_N_MULTIPLE = 64
DEEPGEMM_K_MULTIPLE = 128


W8A8_BLOCK_FP8_MNK_SHAPES = [
    (64, 128, 128),
    (128, 256, 512),
    (1, 4096, 7168),
    (16, 4096, 7168),
    (64, 4096, 7168),
    (83, 7748, 3884),
    (84, 7168, 3884),
]
W8A8_BLOCK_FP8_BLOCK_SIZE = [128, 128]


def rand_fp8_tensor(shape, device, dtype):
    finfo = torch.finfo(dtype)
    return (
        torch.randn(shape, device=device, dtype=torch.float32)
        .clamp(min=finfo.min, max=finfo.max)
        .to(dtype)
    )


class W8A8BlockFP8MatmulBenchmark(Benchmark):
    """
    Benchmark for w8a8_block_fp8_matmul.
    """

    DEFAULT_METRICS = DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, *args, block_size=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_size = (
            W8A8_BLOCK_FP8_BLOCK_SIZE[:] if block_size is None else list(block_size)
        )
        self.shape_desc = "M, N, K"

    def set_shapes(self, shape_file_path=None):
        self.shapes = W8A8_BLOCK_FP8_MNK_SHAPES[:]
        self.shape_desc = "M, N, K"

    def get_input_iter(self, cur_dtype) -> Generator:
        block_n, block_k = self.block_size
        for m, n, k in self.shapes:
            num_k_groups = (k + block_k - 1) // block_k
            num_n_groups = (n + block_n - 1) // block_n

            A = rand_fp8_tensor((m, k), self.device, cur_dtype).contiguous()
            B = rand_fp8_tensor((n, k), self.device, cur_dtype).contiguous()
            As = (
                0.01
                * torch.rand((m, num_k_groups), dtype=torch.float32, device=self.device)
                + 0.005
            ).contiguous()
            Bs = (
                0.01
                * torch.rand(
                    (num_n_groups, num_k_groups),
                    dtype=torch.float32,
                    device=self.device,
                )
                + 0.005
            ).contiguous()

            yield A, B, As, Bs, self.block_size[:], torch.float16

    def get_tflops(self, op, *args, **kwargs):
        A, B = args[0], args[1]
        m, k = A.shape
        n = B.shape[0]
        return 2 * m * n * k


class ParallelW8A8BlockFP8MatmulBenchmark(
    ParallelBenchmarkMixin, W8A8BlockFP8MatmulBenchmark
):
    SHAPE_CONFIG_KEYS = ("w8a8_block_fp8_matmul", "BlasBenchmark")

    def set_more_shapes(self):
        if os.environ.get(PARALLEL_WORKER_ENV):
            return []
        return BlasBenchmark.set_more_shapes(self)

    def should_forward_parallel_dtype(self, dtype_name):
        if Config.user_desired_dtypes is None and dtype_name.startswith("fp8"):
            return False
        return True

    def set_shapes(self, shape_file_path=None):
        if not os.path.isfile(shape_file_path):
            raise FileNotFoundError(f"Shape file '{shape_file_path}' does not exist.")

        with open(shape_file_path, "r") as shape_file:
            yaml_config = yaml.safe_load(shape_file) or {}

        for shape_key in self._get_shape_config_keys():
            if shape_key in yaml_config:
                self.shapes = yaml_config[shape_key].get(
                    "shapes", Benchmark.DEFAULT_SHAPES
                )
                break
        else:
            self.shapes = Benchmark.DEFAULT_SHAPES

        self.shapes = [tuple(shape) for shape in self.shapes]
        if (
            Config.bench_level == BenchLevel.COMPREHENSIVE
            and not Config.query
            and not os.environ.get(PARALLEL_WORKER_ENV)
        ):
            additional_shapes = self.set_more_shapes()
            if additional_shapes:
                self.shapes = list(dict.fromkeys(self.shapes + additional_shapes))

        normalized_shapes = []
        for shape in self.shapes:
            if len(shape) == 4:
                _, m, n, k = shape
                normalized_shapes.append((m, n, k))
            elif len(shape) == 3:
                normalized_shapes.append(shape)
            else:
                raise ValueError(
                    "w8a8_block_fp8_matmul benchmark expects shapes in (M, N, K) "
                    "or (B, M, N, K) format."
                )

        self.shapes = normalized_shapes
        self.shape_desc = "M, N, K"


def _deepgemm_block_scaled_mm(A, B, As_dg, Bs_dg, output):
    fp8_gemm_nt((A, As_dg), (B, Bs_dg), output)
    return output


class ParallelW8A8BlockFP8DeepGemmBenchmark(ParallelW8A8BlockFP8MatmulBenchmark):
    def __init__(self, *args, output_dtype=torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        self.output_dtype = output_dtype

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        self.shapes = [
            (m, n, k)
            for m, n, k in self.shapes
            if n % DEEPGEMM_N_MULTIPLE == 0 and k % DEEPGEMM_K_MULTIPLE == 0
        ]

    def get_input_iter(self, cur_dtype):
        block_n, block_k = self.block_size
        recipe = (1, 128, 128)

        for m, n, k in self.shapes:
            num_k_groups = (k + block_k - 1) // block_k
            num_n_groups = (n + block_n - 1) // block_n

            A = rand_fp8_tensor((m, k), self.device, cur_dtype).contiguous()
            B = rand_fp8_tensor((n, k), self.device, cur_dtype).contiguous()
            As = (
                0.01
                * torch.rand((m, num_k_groups), dtype=torch.float32, device=self.device)
                + 0.005
            ).contiguous()
            Bs = (
                0.01
                * torch.rand(
                    (num_n_groups, num_k_groups),
                    dtype=torch.float32,
                    device=self.device,
                )
                + 0.005
            ).contiguous()

            As_dg = transform_sf_into_required_layout(
                sf=As.unsqueeze(0),
                mn=m,
                k=k,
                recipe=recipe,
                num_groups=1,
                is_sfa=True,
            ).squeeze(0)
            Bs_dg = transform_sf_into_required_layout(
                sf=Bs.unsqueeze(0),
                mn=n,
                k=k,
                recipe=recipe,
                num_groups=1,
                is_sfa=False,
            ).squeeze(0)
            output = torch.empty((m, n), dtype=self.output_dtype, device=self.device)

            yield (
                A,
                B,
                As_dg,
                Bs_dg,
                output,
            ), (
                A,
                B,
                As,
                Bs,
                self.block_size[:],
                self.output_dtype,
            )

    def _baseline_input(self, input_item):
        dg_input, _ = input_item
        return dg_input

    def _build_metric_from_input(self, input_item):
        dg_input, gems_input = input_item
        metric = BenchmarkMetrics()

        dg_args, dg_kwargs = self.unpack_to_args_kwargs(dg_input)
        gems_args, gems_kwargs = self.unpack_to_args_kwargs(gems_input)
        metric.shape_detail = self.record_shapes(*gems_args, **gems_kwargs)

        if "latency_base" in self.to_bench_metrics:
            metric.latency_base = self.get_latency(self.torch_op, *dg_args, **dg_kwargs)
        if "latency" in self.to_bench_metrics:
            metric.latency = self.get_latency(self.gems_op, *gems_args, **gems_kwargs)
        if "speedup" in self.to_bench_metrics:
            metric.speedup = metric.latency_base / metric.latency
        if "tflops" in self.to_bench_metrics:
            metric.tflops = (
                self.get_tflops(self.torch_op, *dg_args, **dg_kwargs)
                / metric.latency
                / 1e12
                * 1e3
            )
        return metric

    def get_tflops(self, op, *args, **kwargs):
        A, B = args[0], args[1]
        m, k = A.shape
        n = B.shape[0]
        return 2 * m * n * k


@pytest.mark.w8a8_block_fp8_matmul
def test_perf_w8a8_block_fp8_matmul():
    if not VLLM_W8A8_BLOCK_FP8_AVAILABLE:
        pytest.skip("w8a8_block_fp8_matmul benchmark requires vLLM baseline operator")
    if len(consts.FP8_DTYPES) == 0:
        pytest.skip(
            "w8a8_block_fp8_matmul benchmark requires CUDA device with FP8 support"
        )

    bench = ParallelW8A8BlockFP8MatmulBenchmark(
        op_name="w8a8_block_fp8_matmul",
        torch_op=vllm_w8a8_triton_block_scaled_mm,
        dtypes=consts.FP8_DTYPES,
    )
    bench.set_gems(flag_gems.w8a8_block_fp8_matmul)
    bench.run()


@pytest.mark.w8a8_block_fp8_matmul_deepgemm
def test_perf_w8a8_block_fp8_matmul_deepgemm():
    if not DEEPGEMM_AVAILABLE:
        pytest.skip("DeepGEMM is not available on this platform")
    if len(consts.FP8_DTYPES) == 0:
        pytest.skip(
            "w8a8_block_fp8_matmul benchmark requires CUDA device with FP8 support"
        )

    bench = ParallelW8A8BlockFP8DeepGemmBenchmark(
        op_name="w8a8_block_fp8_matmul_deepgemm",
        torch_op=_deepgemm_block_scaled_mm,
        dtypes=consts.FP8_DTYPES,
        output_dtype=torch.bfloat16,
    )
    bench.set_gems(flag_gems.w8a8_block_fp8_matmul)
    bench.run()
