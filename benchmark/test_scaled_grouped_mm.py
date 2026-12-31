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

import flag_gems

from . import base, consts

_PROBE_NATIVE = {"ascend", "hygon", "iluvatar", "metax", "thead"}
_NATIVE_UNSUPPORTED = {
    "tsingmicro": "current TXDA native grouped MM falls back to unsupported CPU",
    "sunrise": "current CI reports native torch._scaled_grouped_mm unavailable",
    "enflame": "current CI reports native torch._scaled_grouped_mm unavailable",
}


class ScaledGroupedMMBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self):
        super().__init__(
            "scaled_grouped_mm",
            getattr(torch, "_scaled_grouped_mm", None),
            dtypes=[torch.float8_e4m3fn],
        )
        self.set_gems(flag_gems.scaled_grouped_mm)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (4, 64, 128, 128),
            (8, 128, 256, 256),
            (16, 256, 512, 512),
        ]
        if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
            self.shapes = list(dict.fromkeys(self.shapes + self.set_more_shapes()))
        self.shape_desc = "groups, M_per_group, N, K"

    def set_more_shapes(self):
        return [
            (16, 512, 1024, 1024),
            (32, 256, 2048, 1024),
        ]

    def get_input_iter(self, dtype):
        for groups, m_per_group, N, K in self.shapes:
            sizes = torch.arange(
                m_per_group,
                m_per_group + groups,
                dtype=torch.int32,
                device="cpu",
            )
            offs = torch.cumsum(sizes, dim=0).to(torch.int32)
            M = int(offs[-1].item())

            mat_a = torch.randn((M, K), dtype=torch.float32, device="cpu")
            mat_b = torch.randn((groups, N, K), dtype=torch.float32, device="cpu")
            mat_a = (mat_a * 0.25).to(dtype).to(flag_gems.device)
            mat_b = (mat_b * 0.25).to(dtype).to(flag_gems.device).transpose(-1, -2)
            out_dtype = torch.bfloat16

            scale_a = torch.linspace(0.75, 1.25, M, device="cpu").to(flag_gems.device)
            scale_b = (
                torch.linspace(1.25, 0.75, groups * N, device="cpu")
                .to(flag_gems.device)
                .reshape(groups, N)
            )
            yield mat_a, mat_b, scale_a, scale_b, {
                "offs": offs.to(flag_gems.device),
                "bias": None,
                "out_dtype": out_dtype,
                "use_fast_accum": False,
            }

    def _native_reason(self, inputs):
        if self.torch_op is None:
            return "torch._scaled_grouped_mm is unavailable"

        a, b, scale_a, scale_b, kwargs = inputs
        try:
            result = self.torch_op(a, b, scale_a, scale_b, **kwargs)
        except (RuntimeError, ValueError) as exc:
            message = str(exc).split("\n", 1)[0]
            if not (
                message == "grouped mm is not supported on your system"
                or (
                    flag_gems.vendor_name == "ascend"
                    and message
                    == "This interface is supported only on the Ascend950 platform and after."
                )
                or message.startswith(
                    "torch._scaled_grouped_mm is only supported on CUDA devices"
                )
                or message.startswith(
                    "Could not run 'aten::_scaled_grouped_mm' with arguments from"
                )
            ):
                raise
            base.torch_device_fn.synchronize()
            return message.split(". This could be because", 1)[0]

        base.torch_device_fn.synchronize()
        if result.device != a.device:
            return f"native output on {result.device}, expected {a.device}"
        key = torch._C._dispatch_key_for_device(a.device.type)
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::_scaled_grouped_mm", key
        ):
            return f"no native aten::_scaled_grouped_mm kernel for {key}"

        out_dtype = kwargs["out_dtype"]
        if result.dtype != out_dtype:
            return (
                "native result disagrees with reference: "
                f"expected {out_dtype}, got {result.dtype}"
            )

        from tests import accuracy_utils as utils
        from tests.test_scaled_grouped_mm import _reference

        expected = _reference(
            a,
            b.transpose(1, 2).cpu().transpose(1, 2),
            scale_a,
            scale_b,
            kwargs["offs"],
            kwargs["bias"],
            out_dtype,
        )
        # Match the core accuracy test. BF16 can round the tolerance up.
        try:
            utils.gems_assert_close(
                result.cpu().float(),
                expected.float(),
                torch.float32,
                atol=0.25,
                rtol=0.5,
            )
        except AssertionError as exc:
            return f"native result disagrees with reference: {str(exc)[:200]}"
        return None

    def _measure_row(self, inputs, dtype, reasons):
        reason = self._native_reason(inputs)
        if not reason:
            metric = self._measure_input(inputs, dtype=dtype)
            # The base class logs timing exceptions and otherwise continues.
            if metric.latency_base is None:
                pytest.fail("Native timing failed after a successful probe")
            return metric

        reasons.append(f"M={inputs[0].shape[0]}: {reason}")
        config = base.Config
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(config, "skip_native", True)
            # With no symbol and no matching external row, the base class
            # would discard the Gems timing. Preserve the exact miss reason.
            if self.torch_op is None and config.base_data is not None:
                shape = self.record_shapes(*inputs[:-1], **inputs[-1])
                record, miss = consts.lookup_base_record_ex(
                    config.base_data, self.op_name, dtype, shape
                )
                if record is None:
                    patch.setattr(config, "base_data", None)
                    metric = self._measure_input(inputs, dtype=dtype)
                    metric.base_miss_reason = miss
                    return metric
            return self._measure_input(inputs, dtype=dtype)

    def _run_legacy(self):
        config = base.Config
        if (
            flag_gems.vendor_name not in _PROBE_NATIVE
            or config.skip_native
            or "latency_base" not in self.to_bench_metrics
            or config.ref_as_candidate
        ):
            return super()._run_legacy()

        results = []
        for dtype in self.to_bench_dtypes:
            reasons = []
            metrics = [
                self._measure_row(inputs, dtype, reasons)
                for inputs in self.get_input_iter(dtype)
            ]
            with pytest.MonkeyPatch.context() as patch:
                if reasons:
                    patch.setattr(
                        config, "native_baseline_skip_reason", "; ".join(reasons)
                    )
                results.append(self._emit_result(dtype, metrics))
        return results

    def get_tflops(self, op, *args, **kwargs):
        mat_b = args[1]
        offs = kwargs["offs"]
        groups, K, N = mat_b.shape
        sizes = torch.diff(
            offs, prepend=torch.zeros(1, device=offs.device, dtype=offs.dtype)
        )
        total_flops = 0
        for group_idx in range(groups):
            total_flops += int(sizes[group_idx].item()) * N * K * 2
        return total_flops


def _skip_unsupported_native(test):
    if flag_gems.vendor_name == "kunlunxin":
        return pytest.mark.skip_native(
            vendors="kunlunxin",
            reason=(
                "native torch._scaled_grouped_mm has no executable XPU kernel: the FP8 "
                "schema ships Meta/CPU kernels only, while FP16 torch._grouped_mm does "
                "work on the device; only the FlagGems candidate is benchmarked"
            ),
        )(test)
    if (
        flag_gems.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] not in (9, 10)
    ):
        return pytest.mark.skip_native(
            vendors="nvidia",
            reason="NVIDIA native scaled grouped MM requires SM9x or SM10x",
        )(test)
    return test


@pytest.mark.scaled_grouped_mm
@_skip_unsupported_native
@pytest.mark.skipif(
    flag_gems.vendor_name in _NATIVE_UNSUPPORTED,
    reason=_NATIVE_UNSUPPORTED.get(flag_gems.vendor_name, "native baseline available"),
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "nvidia" and not torch.cuda.is_available(),
    reason="scaled_grouped_mm requires an available CUDA device on NVIDIA",
)
def test_scaled_grouped_mm_benchmark():
    bench = ScaledGroupedMMBenchmark()
    bench.run()
