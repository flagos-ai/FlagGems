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

from pathlib import Path

import pytest
import torch

import flag_gems
from flag_gems import bmm_w8a8_fp8
from flag_gems.ops.bmm import bmm_out as triton_bmm_out

from . import base, consts
from .test_blas_perf_parallel import ParallelBenchmarkMixin


def _input_fn(b, m, n, k, dtype, device, b_column_major):
    inp1 = torch.randn([b, m, k], dtype=dtype, device=device)
    if b_column_major:
        inp2 = torch.randn([b, n, k], dtype=dtype, device=device)
        yield inp1, inp2.transpose(1, 2)
    else:
        inp2 = torch.randn([b, k, n], dtype=dtype, device=device)
        yield inp1, inp2


@pytest.mark.bmm
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_bmm(monkeypatch):
    bench = base.BlasBenchmark(
        op_name="bmm",
        input_fn=_input_fn,
        torch_op=torch.bmm,
        dtypes=consts.FP16_BF16_DTYPES,
    )

    bench.run()


def _input_fn_out(b, m, n, k, dtype, device, b_column_major):
    inp1 = torch.randn([b, m, k], dtype=dtype, device=device)
    if b_column_major:
        inp2 = torch.randn([b, n, k], dtype=dtype, device=device)
        inp2 = inp2.transpose(1, 2)
    else:
        inp2 = torch.randn([b, k, n], dtype=dtype, device=device)
    out = torch.empty([b, m, n], dtype=dtype, device=device)
    yield inp1, inp2, {"out": out}


@pytest.mark.bmm_out
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_bmm_out(monkeypatch):
    bench = base.BlasBenchmark(
        op_name="bmm_out",
        input_fn=_input_fn_out,
        torch_op=torch.bmm,
        dtypes=consts.FP16_BF16_DTYPES,
    )

    bench.run()


FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)


def _is_fp8e4nv_supported():
    if FP8_DTYPE is None:
        return False
    if flag_gems.vendor_name == "enflame":
        # GCU has no CUDA capability query; probe whether the backend can
        # allocate an fp8e4nv tensor instead.
        try:
            torch.zeros(1, dtype=FP8_DTYPE, device=flag_gems.device)
        except Exception:
            return False
        return True
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major + minor / 10 >= 8.9


def _quantize_a_fp8_per_mk_block(A, block_m=128, block_k=128):
    fp8_info = torch.finfo(FP8_DTYPE)
    batch, M, K = A.shape
    num_m_blocks = (M + block_m - 1) // block_m
    num_k_blocks = (K + block_k - 1) // block_k
    padded_m = num_m_blocks * block_m
    padded_k = num_k_blocks * block_k
    A_for_scale = A
    if padded_m != M:
        A_for_scale = torch.cat(
            [
                A_for_scale,
                torch.zeros((batch, padded_m - M, K), dtype=A.dtype, device=A.device),
            ],
            dim=1,
        )
    if padded_k != K:
        A_for_scale = torch.cat(
            [
                A_for_scale,
                torch.zeros(
                    (batch, padded_m, padded_k - K),
                    dtype=A.dtype,
                    device=A.device,
                ),
            ],
            dim=2,
        )
    A_blocked = A_for_scale.reshape(
        batch, num_m_blocks, block_m, num_k_blocks, block_k
    ).float()
    scale = (A_blocked.abs().amax(dim=(2, 4)) / fp8_info.max).clamp(min=1e-8)
    A_fp8 = (
        (A_blocked / scale[:, :, None, :, None])
        .clamp(fp8_info.min, fp8_info.max)
        .to(FP8_DTYPE)
    )
    A_fp8 = A_fp8.reshape(batch, padded_m, padded_k)[:, :M, :K].contiguous()
    return A_fp8, scale.float().contiguous()


def _quantize_b_fp8_per_nk_block(B, block_n=128, block_k=128):
    fp8_info = torch.finfo(FP8_DTYPE)
    batch, K, N = B.shape
    num_k_blocks = (K + block_k - 1) // block_k
    num_n_blocks = (N + block_n - 1) // block_n
    padded_k = num_k_blocks * block_k
    padded_n = num_n_blocks * block_n
    B_for_scale = B
    if padded_k != K:
        B_for_scale = torch.cat(
            [
                B_for_scale,
                torch.zeros((batch, padded_k - K, N), dtype=B.dtype, device=B.device),
            ],
            dim=1,
        )
    if padded_n != N:
        B_for_scale = torch.cat(
            [
                B_for_scale,
                torch.zeros(
                    (batch, padded_k, padded_n - N),
                    dtype=B.dtype,
                    device=B.device,
                ),
            ],
            dim=2,
        )
    B_blocked = B_for_scale.reshape(
        batch, num_k_blocks, block_k, num_n_blocks, block_n
    ).float()
    scale = (B_blocked.abs().amax(dim=(2, 4)) / fp8_info.max).clamp(min=1e-8)
    B_fp8 = (
        (B_blocked / scale[:, :, None, :, None])
        .clamp(fp8_info.min, fp8_info.max)
        .to(FP8_DTYPE)
    )
    B_fp8 = B_fp8.reshape(batch, padded_k, padded_n)[:, :K, :N].contiguous()
    return B_fp8, scale.float().contiguous()


def _triton_bmm_bf16_block_scale_baseline(
    A, B, A_fp8, B_fp8, A_scale, B_scale, out, block_m, block_n, block_k
):
    return triton_bmm_out(A, B, out)


def _gems_bmm_w8a8_fp8(
    A, B, A_fp8, B_fp8, A_scale, B_scale, out, block_m, block_n, block_k
):
    return bmm_w8a8_fp8(
        A_fp8,
        B_fp8,
        A_scale,
        B_scale,
        block_size=(block_m, block_n, block_k),
        out=out,
    )


class BmmW8A8Fp8Benchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "B, M, N, K"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (2, 16, 32, 64),
            (4, 64, 64, 128),
            (2, 128, 128, 256),
            (4, 256, 256, 512),
            (8, 512, 512, 1024),
            (8, 1024, 1024, 2048),
            (8, 2048, 2048, 4096),
            (4, 4096, 4096, 16384),
            (8, 4096, 4096, 16384),
        ]

    def get_input_iter(self, dtype):
        for batch, m, n, k in self.shapes:
            A = torch.randn((batch, m, k), device=self.device, dtype=dtype)
            B = torch.randn((batch, k, n), device=self.device, dtype=dtype)
            A_fp8, A_scale = _quantize_a_fp8_per_mk_block(A)
            B_fp8, B_scale = _quantize_b_fp8_per_nk_block(B)
            out = torch.empty((batch, m, n), device=self.device, dtype=dtype)
            yield A, B, A_fp8, B_fp8, A_scale, B_scale, out, 128, 128, 128


def is_hopper_channel_fp8_bmm() -> bool:
    return (
        flag_gems.vendor_name == "nvidia"
        and flag_gems.bmm_w8a8_fp8.__module__.endswith("hopper.ops.bmm_w8a8_fp8")
    )


def native_channel_fp8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
) -> torch.Tensor:
    parts = [
        torch._scaled_mm(
            activation[idx],
            weight[idx],
            row_scale[idx],
            col_scale[idx],
            out_dtype=torch.bfloat16,
        )
        for idx in range(activation.shape[0])
    ]
    return parts[0].unsqueeze(0) if len(parts) == 1 else torch.stack(parts)


def gems_channel_fp8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
) -> torch.Tensor:
    return flag_gems.bmm_w8a8_fp8(
        activation, weight, row_scale, col_scale, block_size=(1, 1, activation.shape[2])
    )


class ChannelFp8BmmBenchmark(ParallelBenchmarkMixin, base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))
    DEFAULT_SHAPE_DESC = "B, M, N, K"
    RECORD_PARALLEL_RESULTS = True
    SHAPE_COST_OP_NAME = "bmm"

    def should_forward_parallel_dtype(self, dtype_name):
        # Workers use FP8 directly, which is outside the shared CLI dtype choices.
        return False

    def get_input_iter(self, dtype):
        for batch, rows, cols, reduction in self.shapes:
            activation = torch.randn(batch, rows, reduction, device=self.device).to(
                dtype
            )
            weight = (
                torch.randn(batch, cols, reduction, device=self.device)
                .to(dtype)
                .transpose(1, 2)
            )
            row_scale = torch.rand(batch, rows, 1, device=self.device)
            col_scale = torch.rand(batch, 1, cols, device=self.device)
            yield activation, weight, row_scale, col_scale


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    not _is_fp8e4nv_supported(),
    reason="FP8 BMM W8A8 requires CUDA fp8e4nv support",
)
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "the generic Triton bf16 bmm baseline cannot run under the GCU "
        "auto-adjust-block-size autotuner path; time the fp8 kernel only"
    ),
)
def test_bmm_w8a8_fp8_vs_triton_bf16():
    # Keep a single benchmark entry per marker so non-Hopper skips cannot overwrite results.
    if is_hopper_channel_fp8_bmm():
        bench = ChannelFp8BmmBenchmark(
            op_name="bmm_w8a8_fp8",
            torch_op=native_channel_fp8_bmm,
            dtypes=[torch.float8_e4m3fn],
        )
        bench.set_gems(gems_channel_fp8_bmm)
    else:
        bench = BmmW8A8Fp8Benchmark(
            op_name="bmm_w8a8_fp8",
            torch_op=_triton_bmm_bf16_block_scale_baseline,
            dtypes=[torch.bfloat16],
        )
        bench.set_gems(_gems_bmm_w8a8_fp8)
    bench.run()
