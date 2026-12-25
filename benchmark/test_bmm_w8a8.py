# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import gc
import importlib.util
import json
import os
import statistics
import threading
from pathlib import Path

import pytest
import torch

import flag_gems

from . import base
from .test_blas_perf_parallel import ParallelBenchmarkMixin


def make_channel_int8_bmm_inputs(
    shape: tuple[int, int, int, int], device: str, dtype: torch.dtype = torch.int8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, rows, columns, reduction = shape
    torch.manual_seed(0)
    if dtype.is_floating_point:
        activation = torch.randn((batch, rows, reduction), device=device).to(dtype)
        weight = (
            torch.randn((batch, columns, reduction), device=device)
            .to(dtype)
            .transpose(1, 2)
        )
        return (
            activation,
            weight,
            torch.rand((batch, rows), device=device),
            torch.rand((batch, columns), device=device),
        )
    activation = torch.randint(
        -128, 128, (batch, rows, reduction), device=device, dtype=dtype
    )
    weight = torch.randint(
        -128, 128, (batch, columns, reduction), device=device, dtype=dtype
    ).transpose(1, 2)
    activation_scale = torch.rand((batch, rows), device=device) / 127
    weight_scale = torch.rand((batch, columns), device=device) / 127
    return activation, weight, activation_scale, weight_scale


def bf16_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> torch.Tensor:
    return torch.bmm(baseline_activation, baseline_weight)


def native_int8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> list[torch.Tensor]:
    import torch_npu

    return [
        torch_npu.npu_quant_matmul(
            activation[index],
            weight[index],
            weight_scale[index],
            pertoken_scale=activation_scale[index],
            output_dtype=torch.bfloat16,
        )
        for index in range(activation.shape[0])
    ]


def channel_int8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> torch.Tensor:
    return flag_gems.bmm_w8a8(activation, weight, activation_scale, weight_scale)


def uses_channel_fp8_bmm() -> bool:
    if "bmm_w8a8" not in vars(flag_gems):
        return False
    module = flag_gems.bmm_w8a8.__module__
    if flag_gems.vendor_name == "mthreads":
        return module.endswith("_mthreads.ops.bmm_w8a8")
    return flag_gems.vendor_name == "nvidia" and module.endswith("hopper.ops.bmm_w8a8")


def uses_hygon_native_int8() -> bool:
    return (
        flag_gems.vendor_name == "hygon"
        and importlib.util.find_spec("lightop") is not None
    )


def native_hygon_int8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> torch.Tensor:
    import lightop

    batch, rows = activation.shape[:2]
    sa3 = activation_scale.unsqueeze(-1)
    sb3 = weight_scale.unsqueeze(-1)
    if rows > 16:
        ok, first = lightop.gemmopt.gemm_w8a8_smooth(
            activation[0], weight[0], sa3[0], sb3[0], None, torch.bfloat16
        )
        if ok:
            if batch == 1:
                return first.unsqueeze(0)
            parts = [first]
            all_ok = True
            for index in range(1, batch):
                part_ok, part = lightop.gemmopt.gemm_w8a8_smooth(
                    activation[index],
                    weight[index],
                    sa3[index],
                    sb3[index],
                    None,
                    torch.bfloat16,
                )
                if not part_ok:
                    all_ok = False
                    break
                parts.append(part)
            if all_ok:
                return torch.stack(parts)
    return lightop.gemmopt.fused_bmm(
        activation,
        weight.transpose(1, 2),
        sa3,
        sb3,
        dtype=torch.bfloat16,
        transpose_bm=True,
        transpose_bm_in=True,
    )


class _MetaxNativeState(threading.local):
    def __init__(self):
        self.operators = {}


_metax_native_state = _MetaxNativeState()


def uses_metax_native_int8() -> bool:
    return (
        flag_gems.vendor_name == "metax"
        and importlib.util.find_spec("mctlassEx") is not None
    )


def _get_metax_scaled_gemm():
    device = torch.cuda.current_device()
    if device not in _metax_native_state.operators:
        from mctlassEx import ScaledGEMM

        _metax_native_state.operators[device] = ScaledGEMM()
    return _metax_native_state.operators[device]


def native_metax_int8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> torch.Tensor:
    batch, rows, reduction = activation.shape
    columns = weight.shape[2]
    out = torch.empty(
        (batch, rows, columns), device=activation.device, dtype=torch.bfloat16
    )
    operator = _get_metax_scaled_gemm()
    operator(
        [rows, columns, reduction],
        activation,
        weight,
        out,
        activation_scale.view(batch, rows, 1),
        weight_scale.view(batch, 1, columns),
        None,
    )
    return out


def native_fp8_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    baseline_activation: torch.Tensor,
    baseline_weight: torch.Tensor,
) -> torch.Tensor:
    # Clone unaligned scale slices when B > 1 and M % 4 != 0 for cuBLASLt 16B alignment.
    clone_scales = activation.shape[0] > 1 and activation.shape[1] % 4 != 0
    parts = [
        torch._scaled_mm(
            activation[idx],
            weight[idx],
            (activation_scale[idx].clone() if clone_scales else activation_scale[idx])[
                :, None
            ],
            (weight_scale[idx].clone() if clone_scales else weight_scale[idx])[None, :],
            out_dtype=torch.bfloat16,
        )
        for idx in range(activation.shape[0])
    ]
    return parts[0].unsqueeze(0) if len(parts) == 1 else torch.stack(parts)


class ChannelInt8BmmBenchmark(ParallelBenchmarkMixin, base.Benchmark):
    """Time BMM on prepared INT8/FP8 and BF16 inputs with the shared timer."""

    RECORD_PARALLEL_RESULTS = True
    DEFAULT_SHAPE_DESC = "B, M, N, K"
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def get_input_iter(self, dtype):
        is_vendor_native_int8 = self.torch_op in (
            native_hygon_int8_bmm,
            native_metax_int8_bmm,
        )
        for shape in self.shapes:
            # cuBLASLt torch._scaled_mm requires N and K to be multiples of 16.
            if dtype.is_floating_point and (shape[2] % 16 != 0 or shape[3] % 16 != 0):
                continue
            # Hygon lightop and MetaX mctlassEx.ScaledGEMM require N % 16 == 0 and K % 32 == 0.
            if is_vendor_native_int8 and (shape[2] % 16 != 0 or shape[3] % 32 != 0):
                continue
            activation, weight, activation_scale, weight_scale = (
                make_channel_int8_bmm_inputs(shape, self.device, dtype)
            )
            if dtype.is_floating_point or is_vendor_native_int8:
                yield activation, weight, activation_scale, weight_scale, None, None
                continue
            # Both timed APIs receive prepared inputs; conversion stays outside timing.
            baseline_activation = (
                activation.float() * activation_scale[:, :, None]
            ).to(torch.bfloat16)
            baseline_weight = (
                weight.transpose(1, 2).float() * weight_scale[:, :, None]
            ).to(torch.bfloat16)
            yield (
                activation,
                weight,
                activation_scale,
                weight_scale,
                baseline_activation,
                baseline_weight.transpose(1, 2),
            )

    def should_forward_parallel_dtype(self, dtype_name):
        # Workers select their backend default without extending shared CLI choices.
        return False


def select_bmm_w8a8_baselines() -> list[str]:
    if uses_channel_fp8_bmm():
        return ["native_fp8"]
    if uses_hygon_native_int8():
        return ["native_hygon_int8"]
    if uses_metax_native_int8():
        return ["native_metax_int8"]
    if "bmm_w8a8_int8" in vars(flag_gems):
        return ["bf16", "native_int8"]
    return ["bf16"]


@pytest.mark.bmm_w8a8
@pytest.mark.parametrize("baseline", select_bmm_w8a8_baselines())
@pytest.mark.skipif(
    "bmm_w8a8" not in vars(flag_gems),
    reason="backend does not export channel-wise W8A8 BMM",
)
def test_perf_bmm_w8a8(baseline):
    is_fp8 = baseline == "native_fp8"
    if is_fp8:
        torch_op = native_fp8_bmm
    elif baseline == "native_hygon_int8":
        torch_op = native_hygon_int8_bmm
    elif baseline == "native_metax_int8":
        torch_op = native_metax_int8_bmm
    elif baseline == "native_int8":
        torch_op = native_int8_bmm
    else:
        torch_op = bf16_bmm
    bench = ChannelInt8BmmBenchmark(
        op_name="bmm_w8a8",
        torch_op=torch_op,
        dtypes=[torch.float8_e4m3fn if is_fp8 else torch.int8],
    )
    bench.set_gems(channel_int8_bmm)
    bench.run()


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        o = fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    return g, o


def measure(gs):
    values = [[] for g in gs]
    for i in range(31):
        for j in (range(len(gs)) if i % 2 else reversed(range(len(gs)))):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            a.record()
            for _ in range(5):
                gs[j].replay()
            b.record()
            b.synchronize()
            values[j].append(a.elapsed_time(b) * 200)
    return values


def main():
    if flag_gems.vendor_name == "metax" and not flag_gems.bmm_w8a8.__module__.endswith(
        "_metax.ops.bmm_w8a8"
    ):
        raise RuntimeError(
            "MetaX bmm_w8a8 was not registered; refusing to benchmark the generic fallback"
        )
    print(f"Implementation: {flag_gems.bmm_w8a8.__module__}", flush=True)
    torch.manual_seed(20261019)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    dtypes = (torch.int8,)
    if os.environ.get("BMM_EINSUM_SHAPES") == "1":
        # FlagOSTune f4f65a7d779a0df3b017e9a80b75a7b9d651c639, DeepSeek-V4-Flash.
        # Preserve source order and invocation counts; batch=1, N=1024, K=4096.
        m_counts = [
            (16384, 4310),
            (496, 1376),
            (512, 1376),
            (1, 688),
            (104, 688),
            (112, 688),
            (120, 688),
            (128, 688),
            (136, 688),
            (144, 688),
            (152, 688),
            (16, 688),
            (160, 688),
            (168, 688),
            (176, 688),
            (184, 688),
            (192, 688),
            (2, 688),
            (200, 688),
            (208, 688),
            (216, 688),
            (224, 688),
            (232, 688),
            (24, 688),
            (240, 688),
            (248, 688),
            (256, 688),
            (272, 688),
            (288, 688),
            (304, 688),
            (32, 688),
            (320, 688),
            (336, 688),
            (352, 688),
            (368, 688),
            (384, 688),
            (4, 688),
            (40, 688),
            (400, 688),
            (416, 688),
            (432, 688),
            (448, 688),
            (464, 688),
            (48, 688),
            (480, 688),
            (56, 688),
            (64, 688),
            (72, 688),
            (8, 688),
            (80, 688),
            (88, 688),
            (96, 688),
            (2048, 172),
            (4100, 172),
            (13021, 129),
            (1028, 43),
            (3805, 43),
            (3076, 43),
            (12991, 43),
            (13005, 43),
        ]
        shapes = [(1, m, 1024, 4096, count) for m, count in m_counts]
        shape_source = "fp8_einsum__int8_einsum"
    else:
        shapes = [
            (1, 16384, 7168, 1024, 12),
            (1, 16384, 2112, 7168, 5),
            (1, 448, 7168, 256, 4),
            (1, 14429, 7168, 1024, 4),
            (1, 14429, 2112, 7168, 1),
        ]
        shape_source = "bmm_w8a8_fp8__int8"
    for dt in dtypes:
        for bs, m, n, k, count in shapes:
            raw_a = torch.randn(bs, m, k, device="cuda", dtype=torch.bfloat16)
            raw_b = torch.randn(
                bs, n, k, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2)
            limit = 127
            sa = raw_a.float().abs().amax(2) / limit
            sb = raw_b.float().abs().amax(1) / limit
            aq = raw_a.float() / sa[:, :, None]
            bq = raw_b.float() / sb[:, None, :]
            aq = aq.round()
            bq = bq.round()
            a = aq.to(dt)
            b = bq.transpose(1, 2).contiguous().to(dt).transpose(1, 2)
            ref = (
                torch.bmm(a.float(), b.float()) * sa[:, :, None] * sb[:, None, :]
            ).bfloat16()
            f = lambda a=a, b=b, sa=sa, sb=sb: flag_gems.bmm_w8a8(a, b, sa, sb)
            base = lambda a=a, b=b, sa=sa, sb=sb: (
                torch.bmm(a.float(), b.float()) * sa[:, :, None] * sb[:, None, :]
            ).bfloat16()
            # Raw BF16 BMM is a separate lower-work baseline, not numerically equivalent.
            ab = raw_a
            bb = raw_b
            raw = lambda ab=ab, bb=bb: torch.bmm(ab, bb)
            out = f()
            torch.testing.assert_close(out, ref, atol=0.002, rtol=0.01)
            gs = []
            outs = []
            for fn in (f, base, raw):
                g, o = capture(fn)
                gs.append(g)
                outs.append(o)
            samples = measure(gs)
            us = [statistics.median(x) for x in samples]
            rows.append(
                dict(
                    dtype=str(dt),
                    implementation=flag_gems.bmm_w8a8.__module__,
                    shape=[bs, m, n, k],
                    batch_assumed=shape_source == "bmm_w8a8_fp8__int8",
                    shape_source=shape_source,
                    count=count,
                    candidate_us=us[0],
                    torch_channel_us=us[1],
                    raw_bf16_us=us[2],
                    speedup=us[1] / us[0],
                    raw_speedup=us[2] / us[0],
                    samples=samples,
                    correct=True,
                )
            )
            json.dump(
                rows, open(os.environ.get("BMM_RESULT", "results.json"), "w"), indent=2
            )
            print(
                rows[-1]["dtype"],
                [bs, m, n, k],
                us,
                "speedup",
                us[1] / us[0],
                "raw",
                us[2] / us[0],
                flush=True,
            )
            del gs, outs, g, o, out, ref, a, b, ab, bb, raw_a, raw_b, aq, bq
            gc.collect()
            torch.cuda.empty_cache()
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
