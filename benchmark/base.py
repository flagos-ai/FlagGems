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

import gc
import inspect
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Any, Collection, Generator, List, Optional, Tuple

import pytest
import torch
import triton
import yaml

import flag_gems
from flag_gems.testing.reference import (
    ReferenceContractError,
    reference_execution,
    select_candidate,
)
from flag_gems.utils import shape_utils

from . import consts
from .baseline import BaselineData, describe_call
from .conftest import Config, emit_record_logger, update_case_list, update_result
from .consts import (
    MAX_BACKWARD_ELEMENTS,
    BenchmarkCaseList,
    BenchmarkCasePlan,
    BenchmarkCaseSpec,
    BenchmarkMetrics,
    BenchmarkResult,
    OperationAttribute,
    check_metric_dependencies,
    lookup_base_record_ex,
    lookup_scaling_factor,
    model_shapes,
)
from .gemm_shapes import blas_cases, input_metadata
from .reference import reference_failure

torch_backend_device = flag_gems.runtime.torch_backend_device
torch_device_fn = flag_gems.runtime.torch_device_fn
device = flag_gems.device
vendor_name = flag_gems.vendor_name
if device == "musa":
    torch.backends.mudnn.allow_tf32 = False
elif device == "npu":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
else:
    # Attempt to disallow tf32
    try:
        torch_backend_device.matmul.allow_tf32 = False
    except Exception:
        pass

# Prefix benchmark/consts.py uses when a baseline row exists but was recorded as
# deliberately out of scope ("native skips RoPE for padded rows", ...). Such a
# shape is not a missing baseline -- it must be skipped, not failed.
_UNSUPPORTED_ROW_PREFIX = "baseline row is marked unsupported:"


def measure_calls(fn, *, warmup_calls=0, repeat_calls=1):
    """Synchronized wall-time sample with explicit counts, without calibration.

    This is a readiness measurement, not headline kernel timing. In particular,
    zero warmup and one repeat invokes fn exactly once on every backend.
    """
    if type(warmup_calls) is not int or warmup_calls < 0:
        raise ValueError("warmup_calls must be a nonnegative integer")
    if type(repeat_calls) is not int or repeat_calls < 1:
        raise ValueError("repeat_calls must be a positive integer")
    for _ in range(warmup_calls):
        fn()
    torch_device_fn.synchronize()
    start = time.perf_counter()
    for _ in range(repeat_calls):
        fn()
    torch_device_fn.synchronize()
    return (time.perf_counter() - start) * 1000 / repeat_calls


def get_iter_count(fn):
    if Config.mode not in (consts.BenchMode.OPERATOR, consts.BenchMode.WRAPPER):
        raise ValueError("Unsupport Benchmark Mode.")
    # Warm up once before probing so one-time JIT/dispatch setup does not skew n_warm/n_rep.
    fn()
    if Config.mode == consts.BenchMode.OPERATOR:
        torch_device_fn.synchronize()
        start = time.time()
        for _ in range(5):
            fn()
        torch_device_fn.synchronize()
        end = time.time()
        latency = (end - start) / 5 * 1000
    else:
        torch_device_fn.synchronize()
        start = time.time()
        for _ in range(5):
            fn()
        end = time.time()
        torch_device_fn.synchronize()
        latency = (end - start) / 5 * 1000
    return max(1, int(Config.warm_up / latency)), max(
        1, int(Config.repetition / latency)
    )


class Benchmark:
    device: str = device
    aggregate_results_by_dtype = False
    # Some quantized operators have no native device kernel (PyTorch registers
    # them for QuantizedCPU only), so their benchmark baseline necessarily runs
    # on the host. Benchmarks in that situation set this flag so --kernel-check
    # verifies the candidate instead of the CPU-only baseline.
    cpu_only_baseline = False
    # Set by benchmarks whose operator has no device kernel at all (pure
    # host-side view/metadata ops). --kernel-check records an exempt entry
    # instead of failing; it never fabricates an invoked kernel.
    kernel_check_exempt = False
    hygon_native_cache_flush = False
    DEFAULT_METRICS = consts.DEFAULT_METRICS
    DEFAULT_DTYPES = consts.FLOAT_DTYPES
    DEFAULT_SHAPES = consts.DEFAULT_SHAPES
    DEFAULT_SHAPE_DESC = "M, N"
    DEFAULT_SHAPE_FILES = "core_shapes.yaml"
    MAX_BACKWARD_ELEMENTS = MAX_BACKWARD_ELEMENTS
    EPS = 1e-7
    """
    the base class for the operations benchmark
    """

    def __init__(
        self,
        op_name,
        torch_op,
        dtypes=None,
        is_backward=False,
        is_inplace=False,
        **kwargs,
    ):
        self.op_name = op_name
        if getattr(Config, "ref_as_candidate", False):
            if not callable(torch_op):
                raise ReferenceContractError(
                    f"Operator '{op_name}': --ref-as-candidate requires an explicit "
                    "callable torch_op reference"
                )
            if any(
                getattr(type(self), name) is not getattr(Benchmark, name)
                for name in ("run", "_measure_input", "get_latency", "_candidate_call")
            ):
                raise ReferenceContractError(
                    f"Operator '{op_name}': custom benchmark execution does not "
                    "support the --ref-as-candidate reference contract"
                )
        if is_backward and self.op_name.find("_backward") == -1:
            self.op_name += "_backward"
        if (
            getattr(Config, "reference_only", False)
            and type(self).run is not Benchmark.run
        ):
            Config.reference_records.append(
                {
                    "nodeid": Config.current_nodeid,
                    "operator": self.op_name,
                    "status": "UNSUPPORTED",
                    "reason": "custom benchmark run requires an explicit reference runner",
                }
            )
            pytest.skip("reference-only is unsupported for custom benchmark run")
        self.torch_op = torch_op
        self.gems_op = kwargs.get("gems_op", None)
        self.is_backward = is_backward
        self.is_inplace = is_inplace
        self._input_iter = None
        # Baseline sub-entry for operators that merge several precisions.
        self.base_variant = None
        # Precision used when picking the hardware scaling factor for the
        # "vs Base" column. None means "same as the benchmarked io dtype";
        # ops whose kernels compute in another precision set this to that
        # compute dtype.
        self.scaling_dtype = None

        # Theoretical supported dtypes, metrics for the operation.
        # These are set by default.
        self.dtypes = dtypes if dtypes is not None else self.DEFAULT_DTYPES
        self.metrics = self.DEFAULT_METRICS
        self.shapes = self.DEFAULT_SHAPES
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        self.shape_file = self.DEFAULT_SHAPE_FILES

        # Actual dtypes and metrics to be used in the benchmark,
        # can be influenced by user input.
        self.to_bench_dtypes = self.dtypes
        self.to_bench_metrics = self.metrics

        # additional properties
        for k in kwargs:
            if hasattr(self, k):
                setattr(self, k, kwargs[k])

    def set_metrics(self, user_desired_metrics: Optional[List[str]]):
        # Validate user-specified metrics
        if user_desired_metrics:
            invalid_metrics = [
                metric for metric in user_desired_metrics if metric not in self.metrics
            ]
            if invalid_metrics:
                raise ValueError(
                    f"Invalid metrics: {', '.join(invalid_metrics)} for operation: '{self.op_name}'"
                )
            unsatisfied_metrics = check_metric_dependencies(user_desired_metrics)
            if unsatisfied_metrics:
                raise ValueError(
                    f"Unsatisfied metric dependencies: {', '.join(unsatisfied_metrics)}"
                )

        self.to_bench_metrics = user_desired_metrics or self.metrics
        if (
            hasattr(self, "set_more_metrics")
            and callable(getattr(self, "set_more_metrics"))
            and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not Config.query
        ):
            for metric in self.set_more_metrics():
                if metric not in self.to_bench_metrics:
                    self.to_bench_metrics.append(metric)

    def set_more_metrics(self):
        """Base method (optional to override in subclasses). Returns additional shapes if applicable."""
        return []

    def set_dtypes(self, user_desired_dtypes: Optional[List[torch.dtype]]):
        # Validate user-specified dtypes
        if user_desired_dtypes and not all(
            dtype in self.dtypes for dtype in user_desired_dtypes
        ):
            invalid_dtypes = [
                dtype for dtype in user_desired_dtypes if dtype not in self.dtypes
            ]
            raise ValueError(
                f"Given dtype(s) '{', '.join(str(dtype) for dtype in invalid_dtypes)}'"
                f"can't be supported by this op '{self.op_name}'"
            )
        self.to_bench_dtypes = (
            user_desired_dtypes if user_desired_dtypes else self.dtypes
        )

    def set_shapes(self, shape_file_path: Optional[List[Any]] = None):
        # Validate user-spicified shapes files

        if not os.path.isfile(shape_file_path):
            raise FileNotFoundError(f"Shape file '{shape_file_path}' does not exist.")

        try:
            with open(shape_file_path, "r") as file:
                yaml_config = yaml.safe_load(file)
                if self.op_name in yaml_config:
                    self.shapes = yaml_config[self.op_name].get(
                        "shapes", self.DEFAULT_SHAPES
                    )
                    self.shape_desc = yaml_config[self.op_name].get(
                        "shape_desc", self.DEFAULT_SHAPE_DESC
                    )
                else:
                    for cls in type(self).__mro__:
                        class_name = cls.__name__
                        if class_name in yaml_config:
                            self.shapes = yaml_config[class_name].get(
                                "shapes", self.DEFAULT_SHAPES
                            )
                            self.shape_desc = yaml_config[class_name].get(
                                "shape_desc", self.DEFAULT_SHAPE_DESC
                            )
                            break
                    else:
                        self.shapes = self.DEFAULT_SHAPES

            self.shapes = [tuple(shape) for shape in self.shapes]
            if vendor_name == "kunlunxin":
                if self.op_name in ["isin", "nonzero"]:
                    # isin oom  # nonzero oot
                    self.shapes = [
                        shape for shape in self.shapes if math.prod(shape) < 1024 * 1024
                    ]

            # merge shapes from subclass If subclass has `set_more_shapes`,
            # call it to merge shapes
            if (
                hasattr(self, "set_more_shapes")
                and callable(getattr(self, "set_more_shapes"))
                and Config.bench_level == consts.BenchLevel.COMPREHENSIVE
                and not Config.query
            ):
                # Merge shapes using subclass-specific logic
                additional_shapes = self.set_more_shapes()
                if vendor_name == "kunlunxin":
                    if self.op_name in ["cummax"]:
                        additional_shapes = []

                # self.shapes = additional_shapes
                if additional_shapes:
                    self.shapes = list(dict.fromkeys(self.shapes + additional_shapes))

                if vendor_name == "enflame":
                    if self.op_name in ["isin"]:
                        self.shapes = [
                            shape for shape in self.shapes if math.prod(shape) < 2**28
                        ]
        except yaml.YAMLError as e:
            raise ValueError(
                f"Shape file '{shape_file_path}' is not a valid YAML file. Error: {e}"
            )

        # P2: For backward benchmarks, filter out shapes that exceed the
        # VRAM budget.  Backward passes retain the computation graph and
        # allocate gradient tensors, so peak memory is much higher than
        # forward.  Keep at least the shapes that fit within the limit.
        if self.is_backward and self.MAX_BACKWARD_ELEMENTS is not None:
            filtered = [
                s for s in self.shapes if math.prod(s) <= self.MAX_BACKWARD_ELEMENTS
            ]
            if filtered:
                self.shapes = filtered

    def set_more_shapes(self) -> Optional[list[list[Any] | tuple[Any]]]:
        """Base method (optional to override in subclasses).
        Returns additional shapes if applicable."""
        return []

    def record_shapes(self, *args, **kwargs):
        def deep_parse(item):
            if isinstance(item, torch.Tensor):
                return item.size()
            elif isinstance(item, (int, float, str, torch.dtype)):
                return item
            elif isinstance(item, (list, tuple)):
                return [deep_parse(sub_item) for sub_item in item]
            elif isinstance(item, dict):
                return {key: deep_parse(value) for key, value in item.items()}
            return None

        parsed_args = [deep_parse(arg) for arg in args]
        parsed_kwargs = {key: deep_parse(value) for key, value in kwargs.items()}
        if parsed_args and parsed_kwargs:
            return parsed_args, parsed_kwargs
        return parsed_args if parsed_args else parsed_kwargs

    def init_default_config(self):
        self.set_shapes(self.DEFAULT_SHAPE_FILES)

    def init_user_config(self):
        # TODO: device setting
        self.mode = Config.mode
        self.set_dtypes(Config.user_desired_dtypes)
        self.set_metrics(Config.user_desired_metrics)
        if vendor_name == "kunlunxin":
            Config.shape_file = os.path.join(
                os.path.dirname(__file__),
                "../src/flag_gems/runtime/backend/_kunlunxin/core_shapes.yaml",
            )  # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        elif vendor_name == "enflame":
            Config.shape_file = os.path.join(
                os.path.dirname(__file__),
                "../src/flag_gems/runtime/backend/_enflame/core_shapes.yaml",
            )
        self.set_shapes(Config.shape_file)

    def set_gems(self, gems_op):
        self.gems_op = gems_op

    def get_latency(self, op, *args, **kwargs):
        fn, xs = self._benchmark_callable(op, *args, **kwargs)
        try:
            return self._time_callable(fn, xs)
        finally:
            del fn, xs
            gc.collect()

    def _benchmark_callable(self, op, *args, **kwargs):
        fn = lambda: op(*args, **kwargs)
        xs = None
        if self.is_backward:
            out = fn()
            dout = torch.randn_like(out)
            # fn = lambda: out.backward(dout, retain_graph=True)
            xs = list(filter(lambda x: torch.is_tensor(x) and x.requires_grad, args))
            fn = lambda: torch.autograd.grad(
                (out,), xs, grad_outputs=(dout,), retain_graph=True
            )
        return fn, xs

    def _time_callable(self, fn, xs):
        if getattr(Config, "reference_only", False):
            return measure_calls(fn, warmup_calls=0, repeat_calls=1)
        if Config.mode == consts.BenchMode.OPERATOR:
            n_warm, n_rep = get_iter_count(fn)
            for i in range(n_warm):
                fn()
            torch_device_fn.synchronize()
            start = time.time()
            for i in range(n_rep):
                fn()
            torch_device_fn.synchronize()
            end = time.time()
            latency = (end - start) / n_rep * 1000
        elif Config.mode == consts.BenchMode.KERNEL:
            if vendor_name == "ascend":
                do_bench = triton.backends.ascend.testing.do_bench_npu
                latency = do_bench(
                    fn,
                    # do_bench_npu requires iterations, rather than duration
                    # warmup=Config.warm_up,
                    # active=Config.repetition,
                )
            else:
                do_bench = triton.testing.do_bench
                latency = do_bench(
                    fn,
                    warmup=Config.warm_up,
                    rep=Config.repetition,
                    return_mode="median",
                    grad_to_none=xs if self.is_backward else None,
                )
        elif Config.mode == consts.BenchMode.WRAPPER:
            n_warm, n_rep = get_iter_count(fn)
            for i in range(n_warm):
                fn()
            torch_device_fn.synchronize()
            start = time.time()
            for i in range(n_rep):
                fn()
            end = time.time()
            latency = (end - start) / n_rep * 1000
        elif Config.mode == consts.BenchMode.CUDAGRAPH:
            do_bench_cudagraph = triton.testing.do_bench_cudagraph
            latency = do_bench_cudagraph(
                fn,
                rep=Config.repetition,
                return_mode="median",
                grad_to_none=xs if self.is_backward else None,
            )
        else:
            raise ValueError("Undefined Value of Benchmark Mode.")
        # average latency in ms
        return latency

    def get_gbps(self, args, latency=None):
        # """Return the dynamic input iterator for each Operator."""
        raise NotImplementedError(
            "Each Benchmark must implement its own input iterator."
        )

    def get_tflops(self, op, *args, **kwargs):
        """This method is currently not really implemented and serves as a placeholder.
        A proper implementation will be developed in the future."""
        from torch.utils.flop_counter import FlopCounterMode

        fn = lambda: op(*args, **kwargs)
        with FlopCounterMode(display=False) as flop_counter:
            fn()
        return flop_counter.get_total_flops()

    def get_input_iter(self, dtype) -> Generator:
        """Return the dynamic input iterator for each Operator."""
        raise NotImplementedError(
            "Each Benchmark must implement its own input iterator."
        )

    def get_inputs(self, dtype):
        if self._input_iter is None:
            self._input_iter = self.get_input_iter(dtype)

        try:
            return next(self._input_iter)
        except StopIteration:
            return None

    def unpack_to_args_kwargs(self, input_tuple: Tuple[Any, ...]):
        args = []
        kwargs = {}
        for item in input_tuple:
            if (
                isinstance(item, torch.Tensor)
                or isinstance(item, (int, float, str))
                or item is None
                or isinstance(item, (list, tuple))
                or isinstance(item, torch.dtype)
            ):
                args.append(item)
            elif isinstance(item, dict):
                kwargs.update(item)
        if self.is_backward:
            # NOTE: We set requires_grad in-place instead of cloning first to avoid
            # doubling VRAM usage (backward already needs 3-4x the forward memory).
            # Safety constraint: all backward benchmarks MUST use pure-function
            # operators that do NOT modify input data in-place, because the same
            # args are reused for both baseline and candidate in _measure_input().
            # Currently all backward benchmarks satisfy this (is_backward=True and
            # is_inplace=True are mutually exclusive, and torch.autograd.grad()
            # itself never mutates input tensors).
            # If you add a new backward benchmark, ensure its operator is pure.
            args = [
                (
                    a.requires_grad_(True)
                    if torch.is_tensor(a) and torch.is_floating_point(a)
                    else a
                )
                for a in args
            ]
        return args, kwargs

    def supports_cases(self) -> bool:
        return (
            type(self).get_case_iter is not Benchmark.get_case_iter
            and type(self).build_inputs is not Benchmark.build_inputs
        )

    def _case_id(self, dtype, ordinal: int) -> str:
        nodeid = getattr(Config, "current_nodeid", None)
        if not nodeid:
            raise RuntimeError("Benchmark case IDs require an active pytest nodeid.")
        dtype_name = str(dtype).removeprefix("torch.")
        local_id = f"{Config.bench_level.value}::{dtype_name}::{ordinal}"
        return f"{nodeid}::{local_id}"

    def _case_from_plan(
        self, dtype, ordinal: int, plan: BenchmarkCasePlan
    ) -> BenchmarkCaseSpec:
        return BenchmarkCaseSpec(
            case_id=self._case_id(dtype, ordinal),
            ordinal=ordinal,
            dtype=dtype,
            shape=plan.shape,
            params=plan.params,
            builder_args=(plan,),
        )

    def get_case_iter(self, dtype) -> Generator:
        """Return lightweight cases without allocating their tensor inputs."""
        raise NotImplementedError(
            f"{type(self).__name__} does not provide benchmark cases."
        )

    def build_inputs(self, case: BenchmarkCaseSpec):
        """Build the exact legacy input tuple for one selected case."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot materialize benchmark case specs."
        )

    def _collect_cases(self) -> Tuple[BenchmarkCaseSpec, ...]:
        if not self.supports_cases():
            raise ValueError(
                f"Operator '{self.op_name}' does not support case listing yet."
            )
        cases = tuple(
            case for dtype in self.to_bench_dtypes for case in self.get_case_iter(dtype)
        )
        ids = [case.case_id for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Operator '{self.op_name}' generated duplicate case IDs.")
        return cases

    def list_cases(self, initialize: bool = True) -> BenchmarkCaseList:
        if initialize:
            self.init_user_config()
        return BenchmarkCaseList(
            op_name=self.op_name,
            level=Config.bench_level.value,
            cases=self._collect_cases(),
        )

    def _emit_result(self, dtype, metrics, benchmark_source=None, record_result=True):
        result = BenchmarkResult(
            level=Config.bench_level.value,
            op_name=self.op_name,
            dtype=str(dtype),
            mode=Config.mode.value,
            result=metrics,
        )
        if Config.native_baseline_skip_reason:
            result.native_baseline_skip_reason = Config.native_baseline_skip_reason
        print(result)
        result_dict = asdict(result)
        if benchmark_source is not None:
            result_dict["benchmark_source"] = benchmark_source
        if Config.native_baseline_skip_reason:
            result_dict["native_baseline_skip_reason"] = (
                Config.native_baseline_skip_reason
            )
        if record_result:
            update_result(
                self.op_name,
                result_dict,
                aggregate_by_dtype=self.aggregate_results_by_dtype,
            )
        emit_record_logger(result.to_json())
        return result

    def _run_legacy(self):
        results = []
        for dtype in self.to_bench_dtypes:
            metrics = []
            input_iter = self.get_input_iter(dtype)
            while True:
                try:
                    input = next(input_iter)
                except StopIteration:
                    break
                except Exception as e:
                    print(
                        f"\033[31mFAILED\033[0m: Operator={self.op_name} "
                        f"dtype={dtype} err=<<<{e}>>>"
                    )
                    pytest.fail(str(e))
                metrics.append(self._measure_with_external_baseline(input, dtype))
            results.append(self._emit_result(dtype, metrics))
        return results

    def _run_cases(self, case_ids: Optional[Collection[str]]):
        cases = self._collect_cases()
        available_ids = [case.case_id for case in cases]

        select_all = case_ids is None
        selected = set(case_ids or [])
        Config.available_case_ids.update(available_ids)
        state = reference_execution()
        if state is not None and state.ref_as_candidate and not select_all:
            state.benchmark_selection_empty = not any(
                case.case_id in selected for case in cases
            )

        results = []
        executed = []
        for dtype in self.to_bench_dtypes:
            metrics = []
            for case in cases:
                if case.dtype != dtype or (
                    not select_all and case.case_id not in selected
                ):
                    continue
                try:
                    input = self.build_inputs(case)
                except pytest.skip.Exception:
                    continue
                except Exception as e:
                    print(
                        f"\033[31mFAILED\033[0m: Operator={self.op_name} "
                        f"case_id={case.case_id} err=<<<{e}>>>"
                    )
                    pytest.fail(str(e))
                metrics.append(
                    self._measure_with_external_baseline(
                        input, dtype, case_id=case.case_id
                    )
                )
                executed.append(case.case_id)
            if metrics:
                results.append(self._emit_result(dtype, metrics))
        Config.executed_case_ids.update(executed)
        return results

    def _cache_flush_exclusions(self):
        if self.op_name == "zero_":
            return []
        if vendor_name == "hygon" and self.hygon_native_cache_flush:
            # Hygon's native zero_ redispatches to fill_ during cache flushing.
            return ["zero_", "fill_scalar_", "fill_tensor_"]
        return ["zero_"]

    def _candidate_call(self):
        """Resolve the same callable and dispatch scope for candidate-only modes."""
        if getattr(Config, "ref_as_candidate", False):
            return (
                select_candidate(None, self.torch_op, self.op_name),
                nullcontext(),
                False,
            )
        override = (
            Config.override_registry.get_override(self.op_name)
            if Config.override_registry is not None
            else None
        )
        op = override if override is not None else self.gems_op or self.torch_op
        dispatch = (
            nullcontext()
            if override is not None or self.gems_op
            else flag_gems.use_gems(exclude=self._cache_flush_exclusions())
        )
        return op, dispatch, override is not None

    def _run_preflight_cases(self, case_ids: Optional[Collection[str]]):
        """Check candidate executability, not correctness or performance."""
        if not self.supports_cases():
            raise ValueError(
                f"Operator '{self.op_name}' does not support --preflight-only yet."
            )
        cases = self._collect_cases()
        if not cases:
            raise ValueError(f"Operator '{self.op_name}' has no preflight cases.")
        Config.available_case_ids.update(case.case_id for case in cases)
        selected = None if case_ids is None else set(case_ids)
        executed = []
        for case in cases:
            if selected is not None and case.case_id not in selected:
                continue
            record = {
                "operator": self.op_name,
                "nodeid": Config.current_nodeid,
                "case_id": case.case_id,
                "override": False,
                "count": 0,
                "status": "failed",
            }
            Config.preflight_records.append(record)
            try:
                args, kwargs = self.unpack_to_args_kwargs(self.build_inputs(case))
                op, dispatch, record["override"] = self._candidate_call()
                with dispatch:
                    record["count"] = 1
                    op(*args, **kwargs)
                    torch_device_fn.synchronize()
            except pytest.skip.Exception as exc:
                record.update(status="skipped", reason=str(exc))
                # An exact one-case replay must expose its pytest skip to
                # callers (including the external injection probe plugin).
                if selected is not None and len(selected) == 1:
                    raise
                continue
            except Exception as exc:
                record["error"] = str(exc)
                raise
            record["status"] = "passed"
            Config.executed_case_ids.add(case.case_id)
            executed.append(case.case_id)
            del args, kwargs
        return executed

    def _run_reference_cases(self, case_ids: Optional[Collection[str]]):
        """Measure the original Torch baseline through the benchmark's own timer."""
        if not self.supports_cases():
            Config.reference_records.append(
                {
                    "nodeid": Config.current_nodeid,
                    "operator": self.op_name,
                    "status": "UNSUPPORTED",
                    "reason": "reference-only requires the benchmark case interface",
                }
            )
            pytest.skip("reference-only is unsupported for this benchmark")
        cases = self._collect_cases()
        if not cases:
            raise ValueError(f"Operator '{self.op_name}' has no reference cases.")
        Config.available_case_ids.update(case.case_id for case in cases)
        selected = None if case_ids is None else set(case_ids)
        executed = []
        selected_cases = [
            case for case in cases if selected is None or case.case_id in selected
        ]
        records = [
            {
                **case.to_dict(),
                "nodeid": Config.current_nodeid,
                "operator": self.op_name,
                "status": "NOT_RUN",
                "reason": "reference traversal stopped before this case",
            }
            for case in selected_cases
        ]
        Config.reference_records.extend(records)
        for case, record in zip(selected_cases, records):
            record.pop("reason")
            record["status"] = "FAILED"
            if Config.skip_native:
                record.update(status="SKIP", reason=Config.native_baseline_skip_reason)
                continue
            args = kwargs = None
            try:
                record["stage"] = "build_inputs"
                args, kwargs = self.unpack_to_args_kwargs(self.build_inputs(case))
                record["stage"] = "benchmark_reference"
                latency = float(self.get_latency(self.torch_op, *args, **kwargs))
                if not math.isfinite(latency) or latency < 0:
                    raise ValueError("reference benchmark returned invalid latency")
                record["latency_ms"] = latency
                record["stage"] = "synchronize"
                torch_device_fn.synchronize()
            except pytest.skip.Exception as error:
                record.update(status="SKIP", reason=str(error))
                continue
            except BaseException as error:
                record["failure"] = reference_failure(error)
                if (
                    not isinstance(error, Exception)
                    or record["stage"] == "synchronize"
                    or record["failure"]["category"] == "UNKNOWN"
                ):
                    raise
                # Only explicit capability errors can continue, and never if
                # queued accelerator work reports an additional failure.
                try:
                    torch_device_fn.synchronize()
                except BaseException as sync_error:
                    record["recovery_failure"] = reference_failure(sync_error)
                    raise
                continue
            finally:
                del args, kwargs
            record["status"] = "PASSED"
            Config.executed_case_ids.add(case.case_id)
            executed.append(case.case_id)
        failures = sum(record["status"] == "FAILED" for record in records)
        if failures:
            pytest.fail(
                f"{failures} reference cases failed; see per-case reference report",
                pytrace=False,
            )
        return executed

    def _run_profile_cases(self, case_ids: Collection[str]):
        """Run one candidate case with warmup/iterations owned by pytest."""
        if not self.supports_cases():
            raise ValueError(
                f"Operator '{self.op_name}' does not support --profile-only yet."
            )
        cases = self._collect_cases()
        available = {case.case_id for case in cases}
        Config.available_case_ids.update(available)
        selected = set(case_ids)
        executed = []
        for case in cases:
            if case.case_id not in selected:
                continue
            try:
                warmup_input = self.build_inputs(case)
                capture_input = self.build_inputs(case)
            except pytest.skip.Exception:
                continue
            args, kwargs = self.unpack_to_args_kwargs(warmup_input)
            capture_args, capture_kwargs = self.unpack_to_args_kwargs(capture_input)
            op, dispatch, _ = self._candidate_call()
            with dispatch:
                warmup_fn = lambda: op(*args, **kwargs)
                for _ in range(Config.profile_warmup):
                    warmup_fn()
                torch_device_fn.synchronize()
                capture_fn = lambda: op(*capture_args, **capture_kwargs)
                scope = (
                    Config.profile_hook(backend=vendor_name, case_id=case.case_id)
                    if Config.profile_hook is not None
                    else None
                )
                with scope if scope is not None else nullcontext():
                    for _ in range(Config.profile_iterations):
                        capture_fn()
                    torch_device_fn.synchronize()
            executed.append(case.case_id)
        Config.executed_case_ids.update(executed)
        return executed

    @staticmethod
    def _profile_invokes_kernel(fn):
        """Profile *fn* once and return whether any device kernel was launched.

        Runs *fn* under ``torch.profiler.profile`` and checks for at least one
        non-CPU event with recorded device time.  This is the single source of
        truth for kernel-launch detection, used by both the inline baseline
        guard (``_verify_base_invokes_kernel``) and the standalone
        ``--kernel-check`` mode.
        """
        from torch.autograd import DeviceType

        with torch.profiler.profile() as prof:
            fn()
            torch_device_fn.synchronize()

        return any(
            event.device_type != DeviceType.CPU and event.self_device_time_total > 0
            for event in prof.key_averages()
        )

    def _verify_base_invokes_kernel(self, op, args, kwargs):
        """Confirm the native baseline actually launches a device kernel.

        A baseline that silently falls back to a no-op or CPU-only path
        would make latency_base (and derived metrics like speedup) report
        comparisons against something that never touched the device.

        When no kernel is detected the test is *skipped* rather than failed,
        so it shows as SKIPPED in CI reports and does not pollute the FAILED
        count that is reserved for genuine benchmark errors.

        The result is cached per Benchmark instance so the profiling overhead
        is incurred at most once, even when multiple cases share the same op.
        """
        if hasattr(self, "_base_kernel_verified"):
            if not self._base_kernel_verified:
                pytest.skip(
                    f"Benchmark baseline for '{self.op_name}' did not invoke any "
                    "device kernel; latency_base would not reflect real execution"
                )
            return

        fn, _ = self._benchmark_callable(op, *args, **kwargs)
        invoked = self._profile_invokes_kernel(fn)
        self._base_kernel_verified = invoked
        if not invoked:
            pytest.skip(
                f"Benchmark baseline for '{self.op_name}' did not invoke any "
                "device kernel; latency_base would not reflect real execution"
            )

    def _kernel_check_subject(self):
        """Callable that --kernel-check must observe launching a device kernel.

        The native baseline is the default subject. A benchmark that declares
        ``cpu_only_baseline`` compares against a host-only upstream kernel
        (there is no native device kernel at all), so the FlagGems candidate is
        the only path that can launch one; profiling the baseline there would
        fail by construction.
        """
        if self.cpu_only_baseline and self.gems_op is not None:
            return self.gems_op, "candidate"
        return self.torch_op, "baseline"

    def _run_kernel_check_cases(self, case_ids=None):
        """Check that the baseline invokes at least one device kernel.

        Runs the torch baseline once per selected case under
        ``_profile_invokes_kernel`` and records whether a device kernel was
        observed.  The session passes as long as at least one case across the
        whole benchmark run launched a kernel (checked in pytest_sessionfinish).

        Legacy benchmarks (those using ``input_fn`` / ``get_input_iter`` rather
        than the case-based API) are also supported: the first input from the
        first dtype is profiled once and recorded as a single synthetic case.

        A benchmark that declares ``kernel_check_exempt`` records an exempt
        entry: its operator has no device kernel on any path, so there is
        nothing to profile and no failure to report.
        """
        if self.kernel_check_exempt:
            record = {
                "operator": self.op_name,
                "nodeid": Config.current_nodeid,
                "case_id": f"{self.op_name}-exempt",
                "invoked_kernel": False,
                "status": "exempt",
            }
            Config.kernel_check_records.append(record)
            Config.available_case_ids.add(record["case_id"])
            Config.executed_case_ids.add(record["case_id"])
            return [record["case_id"]]
        if not self.supports_cases():
            return self._run_kernel_check_legacy()
        cases = self._collect_cases()
        if not cases:
            raise ValueError(f"Operator '{self.op_name}' has no kernel-check cases.")
        Config.available_case_ids.update(case.case_id for case in cases)
        selected = None if case_ids is None else set(case_ids)
        executed = []
        for case in cases:
            if selected is not None and case.case_id not in selected:
                continue
            record = {
                "operator": self.op_name,
                "nodeid": Config.current_nodeid,
                "case_id": case.case_id,
                "invoked_kernel": False,
                "status": "failed",
            }
            Config.kernel_check_records.append(record)
            args = kwargs = None
            try:
                args, kwargs = self.unpack_to_args_kwargs(self.build_inputs(case))
                subject, subject_kind = self._kernel_check_subject()
                record["subject"] = subject_kind
                fn, _ = self._benchmark_callable(subject, *args, **kwargs)
                record["invoked_kernel"] = self._profile_invokes_kernel(fn)
            except pytest.skip.Exception as exc:
                record.update(status="skipped", reason=str(exc))
                continue
            except Exception as exc:
                record["error"] = str(exc)
                raise
            finally:
                del args, kwargs
            record["status"] = "passed"
            Config.executed_case_ids.add(case.case_id)
            executed.append(case.case_id)
        return executed

    def _run_kernel_check_legacy(self):
        """Kernel-check fallback for legacy benchmarks that use ``input_fn``.

        Legacy benchmarks expose ``get_input_iter(dtype)`` instead of the
        case-based API (``get_case_iter`` / ``build_inputs``).  For each dtype
        we grab the *first* input, profile it, and record a synthetic case so
        that ``pytest_sessionfinish`` can aggregate the result.

        Returns:
            list[str]: synthetic case-ids that were executed.
        """
        executed = []
        for dtype in self.to_bench_dtypes:
            case_id = f"{self.op_name}-legacy-{dtype}"
            record = {
                "operator": self.op_name,
                "nodeid": Config.current_nodeid,
                "case_id": case_id,
                "invoked_kernel": False,
                "status": "failed",
            }
            Config.kernel_check_records.append(record)
            try:
                input_iter = self.get_input_iter(dtype)
                input_data = next(input_iter)
                args, kwargs = self.unpack_to_args_kwargs(input_data)
                subject, subject_kind = self._kernel_check_subject()
                record["subject"] = subject_kind
                fn, _ = self._benchmark_callable(subject, *args, **kwargs)
                record["invoked_kernel"] = self._profile_invokes_kernel(fn)
            except Exception as exc:
                record["error"] = str(exc)
                raise
            finally:
                # release references to potentially large tensors
                try:
                    del args, kwargs
                except NameError:
                    pass
            record["status"] = "passed"
            Config.available_case_ids.add(case_id)
            Config.executed_case_ids.add(case_id)
            executed.append(case_id)
            # Stop at the first dtype that launches a device kernel. Some
            # operators (for example conj_physical) are no-ops for real dtypes
            # and only launch on complex inputs; stopping after the first dtype
            # would report them as having no device kernel.
            if record["invoked_kernel"]:
                break
        return executed

    def _usable_latency(self, value, label, dtype):
        """Return *value* if it is a real measurement, else None.

        The Ascend profiler reports 0 when it collects no device-side kernel
        time (``No profiling data on the device side``), and a wall clock can
        round a sub-tick operator to 0 as well. Neither is a timing: dividing
        by it raises ZeroDivisionError in the tflops metric and the
        EPS-guarded speedup would report a bogus ratio. Such timings are
        dropped so the dependent metrics stay unset and the benchmark run
        completes normally.
        """
        if value is None:
            return None
        if math.isfinite(value) and value > 0.0:
            return value
        print(
            f"\033[33mUNMEASURED\033[0m: Operator={self.op_name} dtype={dtype} "
            f"{label}={value!r}; no usable timing was collected, dependent "
            "metrics are left unset"
        )
        return None

    def _dashboard_baseline(self):
        """Operator-specific capture and validation take priority over dashboard lookup."""
        if getattr(Config, "base_data_mode", "kernelgen") != "dashboard":
            return None
        if (
            type(self)._capture_external_baseline
            is not Benchmark._capture_external_baseline
            or type(self)._apply_external_baseline
            is not Benchmark._apply_external_baseline
        ):
            return None
        return Config.base_data.data if Config.base_data is not None else None

    def _capture_external_baseline(self, args, kwargs):
        """Capture reference inputs before timing can mutate them."""
        base_data = getattr(Config, "base_data", None)
        if not isinstance(base_data, BaselineData):
            return None
        call = describe_call(args, kwargs)
        named_call = None
        try:
            bound = inspect.signature(self.torch_op).bind(*args, **kwargs)
            bound.apply_defaults()
            named_call = describe_call((), bound.arguments)["kwargs"]
        except (TypeError, ValueError):
            pass
        return base_data, call, named_call

    def _apply_external_baseline(self, metric, dtype, context):
        """Share comparison semantics with benchmark suites using custom timers."""
        if context is None:
            return
        base_data, call, named_call = context
        if call is None:
            metric.base_miss_reason = "input_metadata_unavailable"
            return
        try:
            chip = torch_device_fn.get_device_name()
        except (AttributeError, RuntimeError, TypeError):
            chip = ""
        base_data.apply(
            metric,
            self.op_name,
            dtype,
            call,
            named_call,
            vendor_name,
            chip,
            target_device=self.device,
        )

    def _measure_with_external_baseline(self, input, dtype, case_id=None):
        """Apply an optional baseline around the existing measurement override."""
        context = None
        if (
            isinstance(getattr(Config, "base_data", None), BaselineData)
            and self._dashboard_baseline() is None
        ):
            try:
                args, kwargs = self.unpack_to_args_kwargs(input)
                context = self._capture_external_baseline(args, kwargs)
                del args, kwargs
            except Exception:
                # Optional metadata must not prevent the benchmark from running.
                context = (Config.base_data, None, None)
        # Older operator-specific timers predate the dtype keyword. Do not
        # retry a failed timer, which may already have mutated its inputs.
        options = {} if case_id is None else {"case_id": case_id}
        if "dtype" in inspect.signature(self._measure_input).parameters:
            options["dtype"] = dtype
        metric = self._measure_input(input, **options)
        if context is not None:
            self._apply_external_baseline(metric, dtype, context)
        return metric

    def _measure_input(self, input, case_id=None, dtype=None):
        metric = BenchmarkMetrics(case_id=case_id)
        # Attach profiling time-share metadata when --model-profile was
        # supplied. The same metadata applies to every shape inside this op
        # because it comes from op-level profiling.
        if (
            getattr(Config, "model_profile", None)
            and self.op_name in Config.model_profile
        ):
            metric.time_share = Config.model_profile[self.op_name]
        try:
            args, kwargs = self.unpack_to_args_kwargs(input)
            metric.shape_detail = self.record_shapes(*args, **kwargs)
            metric.case_metadata = input_metadata(self.op_name, args)
            if (
                "latency_base" in self.to_bench_metrics
                and not Config.skip_native
                and self.torch_op is not None
            ):
                # A failing native baseline must not discard the candidate
                # measurement: leave latency_base unset so `speedup` stays N/A
                # while the external baseline below fills `compared_speedup`.
                # Queued accelerator
                # work is drained first, because a device-side failure would
                # otherwise be attributed to the candidate timing that follows.
                try:
                    metric.latency_base = self.get_latency(
                        self.torch_op, *args, **kwargs
                    )
                except pytest.skip.Exception:
                    raise
                except Exception as e:
                    torch_device_fn.synchronize()
                    print(
                        f"\033[33mBASELINE FAILED\033[0m: Operator={self.op_name} "
                        f"dtype={dtype} err=<<<{e}>>>"
                    )
            if "latency" in self.to_bench_metrics:
                op, dispatch, overridden = self._candidate_call()
                registry = Config.override_registry
                key = f"flag_gems.{self.op_name}"
                before = registry.call_counts().get(key, 0) if overridden else 0
                state = reference_execution()
                reference_before = state.candidate_calls if state is not None else 0
                with dispatch:
                    metric.latency = self.get_latency(op, *args, **kwargs)
                if getattr(Config, "ref_as_candidate", False):
                    metric.candidate_source = "reference"
                    if state is not None:
                        if state.candidate_calls <= reference_before:
                            raise ReferenceContractError(
                                "Reference candidate timer did not invoke its callable"
                            )
                        state.completed_timings += 1
                if overridden:
                    if registry.call_counts().get(key, 0) <= before:
                        raise RuntimeError(
                            "Benchmark did not invoke the injected candidate"
                        )
                    metric.candidate_source = "override"
            # A zero, negative or non-finite timing is not a measurement; see
            # _usable_latency. Drop it before any ratio divides by it.
            metric.latency = self._usable_latency(metric.latency, "latency", dtype)
            metric.latency_base = self._usable_latency(
                metric.latency_base, "latency_base", dtype
            )
            if "speedup" in self.to_bench_metrics:
                if metric.latency_base is not None and metric.latency is not None:
                    metric.speedup = (metric.latency_base + self.EPS) / (
                        metric.latency + self.EPS
                    )

            # Baseline priority (user rule, 2026-11-24): when the
            # vendor's own package ships this interface, the on-machine
            # vendor measurement IS the baseline -- no scaling factor,
            # no NV row. Only when the vendor lacks the interface
            # (or we are the reference chip ourselves) do we fall back
            # to the collected NV baseline and its scaling factor.
            # ``torch_op is None`` means "no vendor-native op here".
            # FGV_BASELINE_SOURCE=nvidia forces the H100 ruler even on a
            # vendor card: the vendor kernel may be runnable, but the number
            # we want is the one measured against the H100 baseline / factor.
            _force_nv_ruler = os.environ.get(
                "FGV_BASELINE_SOURCE", ""
            ).strip().lower() in (
                "nvidia",
                "nv",
                "h100",
            )
            dashboard = self._dashboard_baseline()
            _vendor_baseline = (
                not _force_nv_ruler
                and dashboard is not None
                and metric.latency_base is not None
                and metric.latency
                and vendor_name != "nvidia"
            )
            if _vendor_baseline:
                speedup = metric.latency_base / metric.latency
                metric.compared_speedup = speedup
                metric.base_data_source = "vendor-native"
                print(
                    f"[vs Base] {self.op_name} "
                    f"shape={metric.shape_detail} "
                    f"base={metric.latency_base:.6f}ms "
                    f"gems={metric.latency:.6f}ms "
                    f"factor=1.0 vs_base={speedup:.3f} "
                    f"source=vendor-native"
                )
            if not _vendor_baseline and dashboard is not None and metric.latency:
                base_rec, miss_reason = lookup_base_record_ex(
                    dashboard,
                    self.op_name,
                    dtype,
                    metric.shape_detail,
                    self.base_variant,
                )
                base_ms = base_rec.get("latency_ms") if base_rec else None
                if base_ms is not None:
                    # Both baseline (latency_ms) and metric.latency are in
                    # ms, so the raw ratio is dimensionless. Divide by this
                    # chip's scaling factor for the baseline's bottleneck
                    # resource (bandwidth for mem, compute peak for tensor
                    # points, using the precision the kernels actually run
                    # in when the op overrides scaling_dtype) to normalize
                    # away the hardware peak gap; missing factor -> raw
                    # ratio.
                    speedup = base_ms / metric.latency
                    factor = lookup_scaling_factor(
                        dashboard,
                        vendor_name,
                        base_rec.get("bottle_neck_unit"),
                        self.scaling_dtype or dtype,
                    )
                    if factor:
                        speedup /= factor
                    metric.compared_speedup = speedup
                    print(
                        f"[vs Base] {self.op_name} shape={metric.shape_detail} "
                        f"base={base_ms:.6f}ms gems={metric.latency:.6f}ms "
                        f"factor={factor} vs_base={speedup:.3f} "
                        f"source=nv-baseline"
                    )
                else:
                    # No baseline match: record and print the precise
                    # reason (op / shape / dtype missing) so it can be
                    # aggregated later.
                    metric.base_miss_reason = miss_reason
                    print(f"[vs Base][MISS] {miss_reason}")
                    # A baseline row explicitly marked unsupported is not
                    # a missing baseline: the shape was measured on the
                    # reference chip and deliberately excluded from
                    # like-for-like comparison (e.g. the NV native skips
                    # RoPE for padded rows, so it is not the same
                    # operator). Skip scoring this shape instead of
                    # failing the whole benchmark file -- same policy as
                    # tools/run_tests.py, which reports such rows as
                    # 'unsupported'.
                    if miss_reason.startswith(_UNSUPPORTED_ROW_PREFIX):
                        print(f"[vs Base][SKIP] {miss_reason}")
                        metric.unsupported_reason = miss_reason
                        return metric
                    # Method A hard error: when there is no on-machine
                    # reference (torch_op is None, i.e. the vendor has no
                    # native implementation) AND the NV baseline has no
                    # matching record, there is no usable baseline at all
                    # -> fail this case instead of silently yielding a
                    # speedup/compared_speedup that are both None.
                    if self.torch_op is None:
                        raise RuntimeError(
                            f"no baseline available for '{self.op_name}'"
                            f" (dtype={dtype}): vendor-native missing and"
                            f" NV baseline unmatched ({miss_reason})"
                        )

            if "gbps" in self.to_bench_metrics:
                if metric.latency_base is not None:
                    metric.gbps_base = self.get_gbps(args, latency=metric.latency_base)
                if metric.latency is not None:
                    metric.gbps = self.get_gbps(args, latency=metric.latency)

            if "tflops" in self.to_bench_metrics and metric.latency is not None:
                metric.tflops = (
                    self.get_tflops(self.torch_op, *args, **kwargs)
                    / metric.latency
                    / 1e12
                    * 1e3
                )
                # utilization = metric.tflops / metric.latency / 1e12 * 1e3
        except pytest.skip.Exception:
            raise  # let pytest.skip() propagate as SKIPPED
        except (RuntimeError, Exception) as e:
            metric.error_msg = str(e)
            pytest.fail(str(e))  # raise exception again
        finally:
            gc.collect()

        return metric

    def run(self, case_ids: Optional[Collection[str]] = None):
        if Config.query:
            self.init_default_config()
            attri = OperationAttribute(
                op_name=self.op_name,
                recommended_core_shapes=self.shapes,
                shape_desc=self.shape_desc,
            )
            print(attri)
            emit_record_logger(attri.to_dict())
            return

        self.init_user_config()
        if (
            getattr(Config, "ref_as_candidate", False)
            and "latency" not in self.to_bench_metrics
        ):
            raise ReferenceContractError(
                "--ref-as-candidate requires the candidate latency metric"
            )
        configured_case_ids = getattr(Config, "case_ids", None)
        selection_requested = case_ids is not None or configured_case_ids is not None
        selected_case_ids = case_ids if case_ids is not None else configured_case_ids

        if getattr(Config, "reference_only", False):
            return self._run_reference_cases(selected_case_ids)

        if getattr(Config, "preflight_only", False):
            return self._run_preflight_cases(selected_case_ids)

        if getattr(Config, "kernel_check", False):
            return self._run_kernel_check_cases(selected_case_ids)

        if getattr(Config, "profile_only", False):
            return self._run_profile_cases(selected_case_ids or [])

        if getattr(Config, "list_cases", False):
            if selected_case_ids:
                raise ValueError("--list-cases cannot be combined with --case-id.")
            case_list = self.list_cases(initialize=False)
            update_case_list(case_list.to_dict())
            print(f"Listed {len(case_list.cases)} benchmark cases for {self.op_name}.")
            return case_list

        if selection_requested and not self.supports_cases():
            raise ValueError(
                f"Operator '{self.op_name}' does not support --case-id yet."
            )
        if self.supports_cases():
            return self._run_cases(selected_case_ids)
        return self._run_legacy()


class GenericBenchmark(Benchmark):
    """
    A generic benchmark class for most of the operations.

    This class extends the Benchmark base class. It allows users to specify custom
    input functions and shapes, making it suitable for a wide range of tensor
    operations including both unary and binary operations.

    Usage example:
        benchmark = GenericBenchmark(op_name="add", torch_op=torch.add, input_fn=binary_input_fn)
        benchmark.run()
    """

    def __init__(
        self,
        *args,
        input_fn=None,
        case_fn=None,
        build_inputs_fn=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if input_fn is not None and (
            case_fn is not None or build_inputs_fn is not None
        ):
            raise ValueError(
                "GenericBenchmark accepts either legacy input_fn or the "
                "case_fn/build_inputs_fn pair, not both."
            )
        if (case_fn is None) != (build_inputs_fn is None):
            raise ValueError(
                "GenericBenchmark requires case_fn and build_inputs_fn together."
            )
        if input_fn is None and case_fn is None:
            raise ValueError(
                "GenericBenchmark requires input_fn or case_fn/build_inputs_fn."
            )
        self.input_fn = input_fn
        self.case_fn = case_fn
        self.build_inputs_fn = build_inputs_fn

    def set_more_shapes(self):
        more_shapes_1d = [
            (2**28,),
        ]
        more_shapes_2d = [(10000, 2**i) for i in (0, 8, 16)]
        more_shapes_3d = [(100, 2**i, 100) for i in (0, 8, 16)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def get_input_iter(self, dtype) -> Generator:
        if self.case_fn is not None:
            for case in self.get_case_iter(dtype):
                yield self.build_inputs(case)
            return
        for shape in self.shapes:
            yield from self.input_fn(shape, dtype, self.device)

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not GenericBenchmark.get_case_iter
            and type(self).build_inputs is not GenericBenchmark.build_inputs
        ):
            return True
        return (
            self.case_fn is not None
            and type(self).get_input_iter is GenericBenchmark.get_input_iter
        )

    def get_case_iter(self, dtype) -> Generator:
        ordinal = 0
        for shape in self.shapes:
            for plan in self.case_fn(shape, dtype):
                if not isinstance(plan, BenchmarkCasePlan):
                    raise TypeError("case_fn must yield BenchmarkCasePlan instances.")
                yield self._case_from_plan(dtype, ordinal, plan)
                ordinal += 1

    def build_inputs(self, case: BenchmarkCaseSpec):
        plan = case.builder_args[0]
        from .verified_case_skips import skip_verified_case

        try:
            skip_verified_case(vendor_name, case)
        except pytest.skip.Exception:
            Config.skipped_case_ids.add(case.case_id)
            raise
        return self.build_inputs_fn(plan, case.dtype, self.device)


class GenericBenchmarkFilterShapes(GenericBenchmark):
    def __init__(self, exclude_dims: Optional[int] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exclude_dims = exclude_dims

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        if self.exclude_dims is not None:
            return [shape for shape in shapes if len(shape) != self.exclude_dims]
        return shapes


class GenericBenchmarkExcluse1D(GenericBenchmarkFilterShapes):
    """
    exclude 1d shapes
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=1, *args, **kwargs)


class GenericBenchmarkExcluse3D(GenericBenchmarkFilterShapes):
    """
    exclude 3d shapes
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=3, *args, **kwargs)


class GenericBenchmark4DOnly(GenericBenchmarkFilterShapes):
    """
    4d shapes only
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=None, *args, **kwargs)

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        return [shape for shape in shapes if len(shape) == 4]


class GenericBenchmark2DOnly(GenericBenchmarkFilterShapes):
    """
    2d shapes only
    """

    def __init__(self, *args, **kwargs):
        super().__init__(exclude_dims=None, *args, **kwargs)

    def set_more_shapes(self):
        shapes = super().set_more_shapes()
        return [shape for shape in shapes if len(shape) == 2]


class UnaryReductionBenchmark(Benchmark):
    def set_more_metrics(self):
        return ["gbps"]

    def get_gbps(self, args, latency):
        inp = args[0]
        io_amount = sum([shape_utils.size_in_bytes(item) for item in [inp, inp]])
        return io_amount * 1e-9 / (latency * 1e-3)

    def set_more_shapes(self):
        more_shapes_1d = [
            (1025 * 1024,),
            (1024 * 1024 * 1024,),
        ]
        more_shapes_2d = [(1024, 2**i) for i in range(0, 21, 4)]
        more_shapes_3d = [(64, 2**i, 64) for i in range(0, 15, 4)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            if inp.ndim > 1:
                yield inp, 1
            else:
                yield inp,

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not UnaryReductionBenchmark.get_case_iter
            and type(self).build_inputs is not UnaryReductionBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is UnaryReductionBenchmark.get_input_iter

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, shape in enumerate(self.shapes):
            dim = 1 if len(shape) > 1 else None
            params = {"dim": dim} if dim is not None else {}
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"input": shape},
                    params=params,
                    builder_args=(shape, dim),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        plan = case.builder_args[0]
        shape, dim = plan.builder_args
        inp = generate_tensor_input(shape, case.dtype, self.device)
        return (inp, dim) if dim is not None else (inp,)


class TexGluBenchmark(Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]
    # Triton grid_y is capped at 65535, BLOCK_SIZE_H=64 -> last dim <= 8388480.
    MAX_LAST_DIM = 2 * 64 * 65535

    def set_more_shapes(self):
        # Last dim must be even for GLU operations to split
        special_shapes_2d = [[1024, 2**i] for i in range(1, 20, 4)]
        sp_shapes_3d = [[64, 64, 2**i] for i in range(1, 15, 4)]

        return special_shapes_2d + sp_shapes_3d

    def init_user_config(self):
        super().init_user_config()
        supported = []
        for shape in self.shapes:
            last_dim = shape[-1]
            if last_dim % 2 != 0:
                continue
            if last_dim > self.MAX_LAST_DIM:
                continue
            supported.append(shape)
        if not supported:
            pytest.skip(
                "No geglu shapes satisfy the constraints of FlagGems implementation."
            )
        self.shapes = supported


class TexGluForwardBenchmark(TexGluBenchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            x = generate_tensor_input(shape, dtype, self.device)
            # TE GLU APIs typically accept (input, quantizer).
            yield (x, None)

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not TexGluForwardBenchmark.get_case_iter
            and type(self).build_inputs is not TexGluForwardBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is TexGluForwardBenchmark.get_input_iter

    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"input": shape},
                    params={"quantizer": None},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        plan = case.builder_args[0]
        x = generate_tensor_input(plan.builder_args[0], case.dtype, self.device)
        return x, plan.params["quantizer"]

    def get_tflops(self, op, *args, **kwargs):
        # args[0] is the input tensor x
        shape = list(args[0].shape)
        return torch.tensor(shape).prod().item()


class TexGluBackwardBenchmark(TexGluBenchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            inp = generate_tensor_input(shape, dtype, self.device)

            out_shape = list(shape)
            out_shape[-1] = out_shape[-1] // 2

            grad_out = torch.randn(out_shape, dtype=dtype, device=self.device)

            yield grad_out, inp, None

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not TexGluBackwardBenchmark.get_case_iter
            and type(self).build_inputs is not TexGluBackwardBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is TexGluBackwardBenchmark.get_input_iter

    def get_case_iter(self, dtype):
        for ordinal, shape in enumerate(self.shapes):
            grad_out_shape = list(shape)
            grad_out_shape[-1] = grad_out_shape[-1] // 2
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"grad_out": grad_out_shape, "input": shape},
                    params={"quantizer": None},
                    builder_args=(shape, tuple(grad_out_shape)),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        plan = case.builder_args[0]
        shape, grad_out_shape = plan.builder_args
        inp = generate_tensor_input(shape, case.dtype, self.device)
        grad_out = torch.randn(grad_out_shape, dtype=case.dtype, device=self.device)
        return grad_out, inp, plan.params["quantizer"]

    def get_tflops(self, op, *args, **kwargs):
        # args[1] is the original input tensor 'inp'
        inp_shape = list(args[1].shape)
        # Proxy FLOPs estimate: forward + backward cost roughly approximated
        return torch.tensor(inp_shape).prod().item() * 2


class BlasBenchmark(Benchmark):
    """
    benchmark for blas
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, *args, input_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_fn = input_fn

    def get_input_iter(self, dtype) -> Generator:
        for b, m, n, k, column_major in blas_cases(
            self.op_name,
            self.shapes,
            Config.mm_layout,
            Config.bench_level == consts.BenchLevel.COMPREHENSIVE,
        ):
            yield from self.input_fn(b, m, n, k, dtype, self.device, column_major)

    def supports_cases(self) -> bool:
        # Subclasses that replace the standard BLAS case loop must provide
        # their own case enumeration before they can support selection.
        if (
            type(self).get_case_iter is not BlasBenchmark.get_case_iter
            and type(self).build_inputs is not BlasBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is BlasBenchmark.get_input_iter

    def get_case_iter(self, dtype) -> Generator:
        raw_cases = blas_cases(
            self.op_name,
            self.shapes,
            Config.mm_layout,
            Config.bench_level == consts.BenchLevel.COMPREHENSIVE,
        )

        for ordinal, (b, m, n, k, b_column_major) in enumerate(raw_cases):
            yield BenchmarkCaseSpec(
                case_id=self._case_id(dtype, ordinal),
                ordinal=ordinal,
                dtype=dtype,
                shape={"b": b, "m": m, "n": n, "k": k},
                params={"b_column_major": b_column_major},
                builder_args=(b, m, n, k, dtype, self.device, b_column_major),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        input_iter = iter(self.input_fn(*case.builder_args))
        try:
            input = next(input_iter)
        except StopIteration as e:
            raise ValueError(
                f"Input factory produced no inputs for case '{case.case_id}'."
            ) from e
        try:
            next(input_iter)
        except StopIteration:
            return input
        raise ValueError(
            "Lazy BlasBenchmark case providers must produce exactly one input tuple "
            f"per case; '{case.case_id}' produced more than one."
        )

    def set_more_shapes(self):
        large_k_shapes = [
            (8, 1848, 1536, 151936),
            (8, 1848, 1536, 128256),
            (8, 1848, 1536, 152064),
            (8, 4096, 1, 152064),
        ]

        model_shaps = model_shapes()
        return large_k_shapes + model_shaps

    def get_tflops(self, op, *args, **kwargs):
        total_flops = 0
        # shape(m,k)(k,n)
        # total_flops mxnx2k
        if self.op_name == "mm":
            total_flops = args[0].shape[0] * args[0].shape[1] * args[1].shape[1] * 2

        # shape(m,n)(n,p)
        # total_flops mxpx(2n+1)
        elif self.op_name == "addmm":
            total_flops = (
                args[0].shape[0] * args[1].shape[1] * (args[1].shape[0] * 2 + 1)
            )
        # total_flops bxnxpx2m
        elif self.op_name == "bmm":
            total_flops = (
                args[0].shape[0]
                * args[0].shape[1]
                * args[1].shape[2]
                * 2
                * args[0].shape[2]
            )
        return total_flops


class BinaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking binary pointwise operations.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [(1024, 2**i) for i in range(0, 20, 4)]
        shapes_3d = [(64, 64, 2**i) for i in range(0, 20, 4)]
        return special_shapes_2d + shapes_3d

    def get_input_iter(self, dtype) -> Generator:
        for shape in self.shapes:
            inp1 = generate_tensor_input(shape, dtype, self.device)
            inp2 = generate_tensor_input(shape, dtype, self.device)
            yield inp1, inp2

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not BinaryPointwiseBenchmark.get_case_iter
            and type(self).build_inputs is not BinaryPointwiseBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is BinaryPointwiseBenchmark.get_input_iter

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"inputs": [shape, shape]},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        shape = case.builder_args[0].builder_args[0]
        inp1 = generate_tensor_input(shape, case.dtype, self.device)
        inp2 = generate_tensor_input(shape, case.dtype, self.device)
        return inp1, inp2

    def get_tflops(self, op, *args, **kwargs):
        shape1 = list(args[0].shape)
        shape2 = list(args[0].shape)
        return torch.tensor(shape1).prod().item() + torch.tensor(shape2).prod().item()


class ScalarBinaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking binary pointwise operations with scalar input.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [(1024, 2**i) for i in range(0, 20, 4)]
        shapes_3d = [(64, 64, 2**i) for i in range(0, 20, 4)]
        return special_shapes_2d + shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp1 = 0.001  # Scalar input
            inp2 = generate_tensor_input(shape, cur_dtype, self.device)
            yield inp1, inp2

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not ScalarBinaryPointwiseBenchmark.get_case_iter
            and type(self).build_inputs
            is not ScalarBinaryPointwiseBenchmark.build_inputs
        ):
            return True
        return (
            type(self).get_input_iter is ScalarBinaryPointwiseBenchmark.get_input_iter
        )

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"input": shape},
                    params={"scalar": 0.001},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        shape = case.builder_args[0].builder_args[0]
        inp = generate_tensor_input(shape, case.dtype, self.device)
        return 0.001, inp

    def get_tflops(self, op, *args, **kwargs):
        shape = list(args[1].shape)  # Second argument is the tensor
        return torch.tensor(shape).prod().item()


class UnaryPointwiseBenchmark(Benchmark):
    """
    Base class for benchmarking unary pointwise operations.
    """

    DEFAULT_METRICS = consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        special_shapes_2d = [(1024, 2**i) for i in range(0, 20, 4)]
        sp_shapes_3d = [(64, 64, 2**i) for i in range(0, 15, 4)]
        return special_shapes_2d + sp_shapes_3d

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            yield inp,

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not UnaryPointwiseBenchmark.get_case_iter
            and type(self).build_inputs is not UnaryPointwiseBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is UnaryPointwiseBenchmark.get_input_iter

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"input": shape},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        shape = case.builder_args[0].builder_args[0]
        inp = generate_tensor_input(shape, case.dtype, self.device)
        return (inp,)

    def get_tflops(self, op, *args, **kwargs):
        shape = list(args[0].shape)
        return torch.tensor(shape).prod().item()


class UnaryPointwiseOutBenchmark(UnaryPointwiseBenchmark):
    output_dtype = None

    def get_input_iter(self, cur_dtype) -> Generator:
        for shape in self.shapes:
            inp = generate_tensor_input(shape, cur_dtype, self.device)
            out = torch.empty_like(inp, dtype=self.output_dtype)
            yield inp, {"out": out}

    def supports_cases(self) -> bool:
        if (
            type(self).get_case_iter is not UnaryPointwiseOutBenchmark.get_case_iter
            and type(self).build_inputs is not UnaryPointwiseOutBenchmark.build_inputs
        ):
            return True
        return type(self).get_input_iter is UnaryPointwiseOutBenchmark.get_input_iter

    def get_case_iter(self, dtype) -> Generator:
        for ordinal, shape in enumerate(self.shapes):
            yield self._case_from_plan(
                dtype,
                ordinal,
                BenchmarkCasePlan(
                    shape={"input": shape, "out": shape},
                    builder_args=(shape,),
                ),
            )

    def build_inputs(self, case: BenchmarkCaseSpec):
        shape = case.builder_args[0].builder_args[0]
        inp = generate_tensor_input(shape, case.dtype, self.device)
        out = torch.empty_like(inp, dtype=self.output_dtype)
        return inp, {"out": out}


class BoolUnaryPointwiseOutBenchmark(UnaryPointwiseOutBenchmark):
    """Unary pointwise op whose out argument must be bool.

    Predicates like isneginf/signbit reject non-boolean out tensors, so the
    output is allocated with torch.bool instead of the input dtype.
    """

    output_dtype = torch.bool


class MarginRankingLossBenchmark(GenericBenchmark):
    """
    A benchmark class specifically for margin_ranking_loss to avoid OOM issues.

    margin_ranking_loss requires 3 input tensors (x1, x2, target) of the same shape,
    which triples memory usage compared to unary ops. This class limits both the
    base shapes and the additional shapes to avoid GPU memory exhaustion.
    """

    # Maximum number of elements per tensor to avoid OOM.
    # With 3 inputs + 1 output + backward buffers, effective memory is ~8x per shape.
    # 2**24 elements * 4 bytes (float32) * 8 tensors ~ 512MB per shape, safe for most GPUs.
    MAX_ELEMENTS = 2**24  # ~16M elements

    def set_more_shapes(self):
        # Use smaller shapes to avoid OOM since margin_ranking_loss
        # allocates 3 input tensors + 1 output tensor per shape.
        more_shapes_1d = [
            (2**20,),
        ]
        more_shapes_2d = [(1024, 2**i) for i in (0, 8, 12)]
        more_shapes_3d = [(64, 2**i, 64) for i in (0, 4, 8)]
        return more_shapes_1d + more_shapes_2d + more_shapes_3d

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        # Filter out shapes that would cause OOM with multiple tensors
        self.shapes = [
            shape for shape in self.shapes if math.prod(shape) <= self.MAX_ELEMENTS
        ]


def generate_tensor_input(shape, dtype, device):
    if dtype in consts.FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)
    elif dtype in consts.INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)
    elif dtype in consts.BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)
    elif dtype in consts.COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)


def binary_input_fn(shape, cur_dtype, device):
    inp1 = generate_tensor_input(shape, cur_dtype, device)
    inp2 = generate_tensor_input(shape, cur_dtype, device)
    yield inp1, inp2


def unary_input_fn(shape, cur_dtype, device):
    yield generate_tensor_input(shape, cur_dtype, device),
