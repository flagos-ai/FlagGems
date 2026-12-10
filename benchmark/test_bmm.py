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
import sys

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
def test_bmm():
    bench = base.BlasBenchmark(
        op_name="bmm",
        hygon_native_cache_flush=True,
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
    if bmm_w8a8_fp8.__module__.endswith("_mthreads.ops.bmm_w8a8_fp8"):
        return True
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
    if flag_gems.device != "cuda" or not torch.cuda.is_available():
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


def native_channel_fp8_bmm(
    A, B, A_fp8, B_fp8, A_scale, B_scale, out, block_m, block_n, block_k
):
    outputs = [
        torch._scaled_mm(
            A_fp8[index],
            B_fp8[index],
            scale_a=A_scale[index],
            scale_b=B_scale[index],
            out_dtype=out.dtype,
        )
        for index in range(A_fp8.shape[0])
    ]
    return outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)


def make_vendor_bmm_baseline():
    # Initialization must precede FlagGems registration. Do not silently change
    # the dispatch table after candidate import or fall back to a different op.
    runtime = sys.modules.get("flaggems_mthreads_fp8_acceptance")
    if runtime is None:
        raise RuntimeError(
            "Use tools/mthreads_fp8_entry.py to initialize vLLM-MUSA before pytest"
        )
    vendor_apply = runtime.vendor_apply
    torch = runtime.torch

    def vendor_channel_fp8_bmm(
        A, B, A_fp8, B_fp8, A_scale, B_scale, out, block_m, block_n, block_k
    ):
        outputs = [
            vendor_apply(
                None,
                A=A_fp8[index],
                B=B_fp8[index],
                As=A_scale[index],
                Bs=B_scale[index].t(),
                out_dtype=out.dtype,
                bias=None,
                output_shape=list(out.shape[1:]),
            )
            for index in range(A_fp8.shape[0])
        ]
        return outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)

    return (
        vendor_channel_fp8_bmm,
        vendor_apply.__module__ + "." + vendor_apply.__qualname__,
    )


class BmmW8A8Fp8Benchmark(ParallelBenchmarkMixin, base.Benchmark):
    RECORD_PARALLEL_RESULTS = True
    SHAPE_COST_OP_NAME = "bmm"
    DEFAULT_SHAPE_DESC = "B, M, N, K"
    DEFAULT_SHAPES = [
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

    def _build_metric_from_input(self, input_item):
        metric = super()._build_metric_from_input(input_item)
        a, b, sa, sb, out = input_item[2:7]
        metadata = {
            "shape": {
                "B": a.shape[0],
                "M": a.shape[1],
                "N": b.shape[2],
                "K": a.shape[2],
            },
            "quantized_inputs": [
                {
                    "shape": list(t.shape),
                    "stride": list(t.stride()),
                    "dtype": str(t.dtype),
                }
                for t in (a, b, sa, sb)
            ],
            "output_dtype": str(out.dtype),
            "baseline": getattr(self, "baseline_name", "native"),
        }
        metric.case_metadata = {**(metric.case_metadata or {}), **metadata}
        return metric

    def get_input_iter(self, dtype):
        channel_wise = bmm_w8a8_fp8.__module__.endswith("_mthreads.ops.bmm_w8a8_fp8")
        for batch, m, n, k in self.shapes:
            A = torch.randn((batch, m, k), device=self.device, dtype=dtype)
            B = torch.randn((batch, k, n), device=self.device, dtype=dtype)
            bm, bn, bk = (1, 1, k) if channel_wise else (128, 128, 128)
            A_fp8, A_scale = _quantize_a_fp8_per_mk_block(A, bm, bk)
            B_fp8, B_scale = _quantize_b_fp8_per_nk_block(B, bn, bk)
            if channel_wise:
                B_fp8 = B_fp8.transpose(1, 2).contiguous().transpose(1, 2)
            out = torch.empty((batch, m, n), device=self.device, dtype=dtype)
            yield A, B, A_fp8, B_fp8, A_scale, B_scale, out, bm, bn, bk


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    not _is_fp8e4nv_supported(),
    reason="FP8 BMM W8A8 block-scale requires CUDA fp8e4nv support",
)
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "the generic Triton bf16 bmm baseline cannot run under the GCU "
        "auto-adjust-block-size autotuner path; time the fp8 kernel only"
    ),
)
def test_bmm_w8a8_fp8():
    native_op = (
        native_channel_fp8_bmm
        if bmm_w8a8_fp8.__module__.endswith("_mthreads.ops.bmm_w8a8_fp8")
        else _triton_bmm_bf16_block_scale_baseline
    )
    baseline_name = getattr(native_op, "__name__", str(native_op))
    requested_baseline = os.environ.get("FLAGGEMS_BMM_FP8_BASELINE", "native")
    if requested_baseline == "vllm_musa":
        if not bmm_w8a8_fp8.__module__.endswith("_mthreads.ops.bmm_w8a8_fp8"):
            raise RuntimeError(
                "The vLLM-MUSA FP8 baseline requires the MThreads implementation"
            )

        native_op, baseline_name = make_vendor_bmm_baseline()
    elif requested_baseline != "native":
        raise ValueError(f"Unknown FP8 BMM baseline: {requested_baseline}")
    bench = BmmW8A8Fp8Benchmark(
        op_name="bmm_w8a8_fp8",
        torch_op=native_op,
        dtypes=[torch.bfloat16],
    )
    bench.baseline_name = baseline_name
    bench.set_gems(_gems_bmm_w8a8_fp8)
    bench.run()
