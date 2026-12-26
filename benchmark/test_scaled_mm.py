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

import ctypes
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from itertools import product
from tempfile import TemporaryFile
from types import SimpleNamespace

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from tests.test_scaled_mm import (
    _unsupported_reason,
    case_id,
    case_reason,
    cases,
    comparison_tolerance,
    golden,
    make_inputs,
    require_case,
)

from . import base, conftest, consts

CORE_SHAPES = [(16, 16, 16), (128, 128, 128), (512, 512, 512)]
CASES = tuple(cases())
DTYPES = tuple(dict.fromkeys(case[0] for case in CASES))


@contextmanager
def _native_probe_output():
    state = SimpleNamespace(unsupported=False)
    if flag_gems.vendor_name != "metax":
        yield state
        return

    # MACA writes directly to native stdout/stderr, bypassing Python logging.
    # Keep unknown diagnostics even when the exception is a capability rejection.
    expected = (
        b"invalid matrix datatype, matC->type(2), matD->type(28)",
        b"invalid matrix datatype, matC->type(2), matD->type(29)",
        b"narrow-precision only supports block scaling_1D1D or 2D1D or tensorwide",
    )
    libc = ctypes.CDLL(None)
    libc.fflush.argtypes = [ctypes.c_void_p]
    libc.fflush.restype = ctypes.c_int

    def flush():
        sys.stdout.flush()
        sys.stderr.flush()
        libc.fflush(None)

    with ExitStack() as resources:
        streams = [
            (
                fd,
                resources.enter_context(TemporaryFile()),
                resources.enter_context(os.fdopen(os.dup(fd), "wb", buffering=0)),
            )
            for fd in (1, 2)
        ]
        flush()
        try:
            with ExitStack() as redirects:
                for fd, captured, original in streams:
                    redirects.callback(os.dup2, original.fileno(), fd)
                    os.dup2(captured.fileno(), fd)
                try:
                    yield state
                finally:
                    flush()
        finally:
            # Descriptors are restored before replay, including on exceptions.
            for _, captured, original in streams:
                captured.seek(0)
                for line in captured:
                    _, marker, message = line.partition(b"[MCBLASLT][E]")
                    if state.unsupported and marker and message.strip() in expected:
                        continue
                    original.write(line)


def _native_reason(op, case, inputs):
    if op is None:
        return "torch._scaled_mm is unavailable"
    *args, kwargs = inputs
    with _native_probe_output() as output:
        try:
            actual = op(*args, **kwargs)
            torch_device_fn.synchronize()
            tol = comparison_tolerance(actual.dtype)
            torch.testing.assert_close(
                actual.cpu().float(),
                golden(args, kwargs).float(),
                rtol=tol,
                atol=tol,
            )
        except AssertionError as exc:
            return f"Native probe disagrees with FP32 golden: {str(exc)[:300]}"
        except Exception as exc:
            reason = _unsupported_reason(
                exc, dtype=case[0], other_dtype=case[1], stage="native", scaling=case[3]
            )
            output.unsupported = bool(reason)
            return reason
    return None


class ScaledMMBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, dtype, use_out):
        self.use_out = use_out
        try:
            op = torch.ops.aten._scaled_mm.out if use_out else torch._scaled_mm
        except AttributeError:
            op = None
        super().__init__(
            op_name="scaled_mm_out" if use_out else "scaled_mm",
            torch_op=op,
            gems_op=flag_gems.scaled_mm_out if use_out else flag_gems.scaled_mm,
            dtypes=[dtype],
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = CORE_SHAPES
        self.shape_desc = "M, N, K"

    def _build_input(self):
        args, kwargs = make_inputs(self.case, self.shape)
        if self.use_out:
            kwargs["out"] = torch.empty(
                (self.shape[0], self.shape[1]),
                dtype=self.case[2] or self.case[0],
                device=flag_gems.device,
            )
        return (*args, kwargs)

    def _rows(self, dtype):
        return product((case for case in CASES if case[0] == dtype), self.shapes)

    def get_input_iter(self, dtype):
        # Kernel check needs just one input with a working native operator.
        for self.case, self.shape in self._rows(dtype):
            if case_reason(self.case):
                continue
            inputs = self._build_input()
            if not _native_reason(self.torch_op, self.case, inputs):
                yield inputs
                return
        pytest.skip(f"No native {self.op_name} input available for {dtype}")

    def _measure_row(self, dtype):
        require_case(self.case)
        inputs = self._build_input()
        config = conftest.Config
        with pytest.MonkeyPatch.context() as patch:
            if not config.skip_native:
                reason = _native_reason(self.torch_op, self.case, inputs)
                if reason:
                    patch.setattr(config, "skip_native", True)
                    patch.setattr(config, "native_baseline_skip_reason", reason)
            return self._measure_input(inputs, dtype=dtype)

    def _run_legacy(self):
        # Keep one table per A dtype and report failures after the remaining rows.
        results = []
        failed = total = 0
        for dtype in self.to_bench_dtypes:
            metrics = []
            for self.case, self.shape in self._rows(dtype):
                total += 1
                try:
                    metric = self._measure_row(dtype)
                except pytest.skip.Exception:
                    continue
                except (Exception, pytest.fail.Exception) as exc:
                    failed += 1
                    detail = self.record_shapes()
                    detail["error"] = str(exc)[-300:]
                    metric = consts.BenchmarkMetrics(
                        shape_detail=detail, error_msg=str(exc)
                    )
                metrics.append(metric)
            if not metrics:
                continue

            # Optest needs the table-level reason even for partially timed baselines.
            missing = sum(
                m.latency is not None and m.latency_base is None for m in metrics
            )
            config = conftest.Config
            with pytest.MonkeyPatch.context() as patch:
                if missing and not config.native_baseline_skip_reason:
                    reason = f"{missing}/{len(metrics)} {dtype} rows lack native timing"
                    patch.setattr(config, "native_baseline_skip_reason", reason)
                results.append(self._emit_result(dtype, metrics))

        if failed:
            pytest.fail(
                f"{failed}/{total} scaled_mm benchmark rows failed; see table/JSON"
            )
        if total and not results:
            pytest.skip(f"All {total} benchmark rows skipped")
        return results

    def record_shapes(self, *args, **kwargs):
        _, b_dtype, out_dtype, mode, has_bias = self.case
        key = {
            "shape": list(self.shape),
            "b_dtype": str(b_dtype),
            "out_dtype": None if out_dtype is None else str(out_dtype),
            "mode": mode,
            "has_bias": has_bias,
        }
        return {
            "baseline_key": json.dumps(key, sort_keys=True),
            "fp8_case": case_id(self.case),
            "M_N_K": self.shape,
        }

    def get_tflops(self, op, *args, **kwargs):
        return 2 * args[0].shape[0] * args[0].shape[1] * args[1].shape[1]


@pytest.mark.scaled_mm
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_scaled_mm_benchmark(dtype):
    ScaledMMBenchmark(dtype, False).run()


@pytest.mark.scaled_mm_out
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_scaled_mm_out_benchmark(dtype):
    ScaledMMBenchmark(dtype, True).run()
