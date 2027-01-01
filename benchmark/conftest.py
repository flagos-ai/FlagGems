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

import importlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch
import triton
import yaml

import flag_gems
from flag_gems.cli_override import add_override_arguments, apply_overrides_from_args
from flag_gems.runtime import torch_device_fn
from flag_gems.testing.reference import validate_ref_as_candidate_options

from . import consts
from .profile_hook import ProfileHooks
from .reference import reference_report, validate_reference_options

device = flag_gems.device
vendor_name = flag_gems.vendor_name

recordLogger = logging.getLogger("flag_gems_benchmark")
recordLogger.propagate = False
Config = None

BUILTIN_MARKS = (
    "parametrize",
    "skip",
    "skipif",
    "xfail",
    "usefixtures",
    "filterwarnings",
    "timeout",
    "tryfirst",
    "trylast",
)
BENCHMARK_CONTROL_MARKS = ("op_timeout", "skip_native")
NON_OPERATOR_MARKS = BUILTIN_MARKS + BENCHMARK_CONTROL_MARKS
REGISTERED_MARKS = []
TEST_RESULTS = {}
CASE_LISTS = []
REPORT_FILE = "benchmark_result.json"


def update_result(op, data, *, aggregate_by_dtype=False):
    if not Config.record_json:
        return

    details = TEST_RESULTS.setdefault(op, {}).setdefault("details", [])
    if aggregate_by_dtype:
        for row in data["result"]:
            row["test_case"] = Config.current_nodeid
        # Optest reads one result block per dtype. Keep latency-only rows with
        # their native skip reason so they never enter native speedup averages.
        fields = ("dtype", "mode", "level", "native_baseline_skip_reason")
        for group in details:
            if all(group.get(key) == data.get(key) for key in fields):
                group["result"].extend(data["result"])
                return
    details.append(data)


def update_case_list(data):
    CASE_LISTS.append(data)


def emit_record_logger(message: str) -> None:
    if not Config.record_log:
        return

    if recordLogger.handlers:
        handler = recordLogger.handlers[0]
        if getattr(handler, "stream", None) is None:
            handler.acquire()
            try:
                handler.stream = handler._open()
            finally:
                handler.release()

    recordLogger.info(message)


class BenchConfig:
    def __init__(self):
        self.mode = consts.BenchMode.KERNEL
        self.bench_level = consts.BenchLevel.COMPREHENSIVE
        self.warm_up = consts.DEFAULT_WARMUP_TIME
        self.repetition = consts.DEFAULT_ITER_TIME
        self.warm_up_times = consts.DEFAULT_WARMUP_TIMES
        self.repet_times = consts.DEFAULT_REPET_TIMES

        # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        if vendor_name == "kunlunxin":
            self.warm_up = 1
            self.repetition = 1

        if vendor_name == "tsingmicro":
            self.warm_up = 1
            self.repetition = 1

        self.record_log = False
        self.record_json = False
        self.user_desired_dtypes = None
        self.user_desired_metrics = None
        self.shape_file = os.path.join(os.path.dirname(__file__), "core_shapes.yaml")
        self.query = False
        self.list_cases = False
        self.case_ids = None
        self.current_nodeid = None
        self.available_case_ids = set()
        self.executed_case_ids = set()
        self.skipped_case_ids = set()
        # Iterator skips validated against the active test and case selection.
        self.matched_skipped_case_ids = set()
        self.parallel = 0
        self.mm_layout = None
        self.profile_only = False
        self.preflight_only = False
        self.preflight_records = []
        self.reference_only = False
        self.ref_as_candidate = False
        self.reference_records = []
        self.profile_warmup = 10
        self.profile_iterations = 1
        self.profile_hook = None
        self.override_registry = None
        # Override names declared via --override that no timed case invoked.
        # Non-empty means the candidate was never measured, so the report must
        # not be written (see pytest_terminal_summary).
        self.override_unused = []
        self.skip_native = False
        self.native_baseline_skip_reason = None
        self.base_data = None
        self.base_data_path = None
        # Model profiling YAML loaded from --model-profile; None means disabled.
        # When set, each op's profiling.prefill/decode metadata is attached to
        # BenchmarkMetrics.time_share so it appears as an extra column.
        self.model_profile = None


@lru_cache(maxsize=None)
def read_baseline(path):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a baseline JSON object in {path}")
    return data


@lru_cache(maxsize=None)
def _load_base_data(path):
    """Load the NVIDIA baseline JSON for the optional 'vs Base' column.

    Returns the parsed dict, or None when no path is given or the file cannot
    be read/parsed. Never raises: a missing or malformed baseline must not
    break the benchmark run (silent degradation to N/A).
    """
    if not path:
        print("[base-data] --base-data not specified; 'vs Base' column disabled.")
        return None
    try:
        data = read_baseline(path)
        n_ops = sum(1 for k in data if not k.startswith("_"))
        has_sf = "_scaling_factors" in data
        print(
            f"[base-data] Loaded baseline {path}: "
            f"{n_ops} operators, _scaling_factors={'yes' if has_sf else 'no'}."
        )
        return data
    except (OSError, ValueError) as e:
        print(f"[base-data] Failed to load {path}: {e}; 'vs Base' column disabled.")
        return None


def _configure_baseline(config, item_path):
    Config.base_data_path = config.getoption("--base-data")
    Config.base_data = _load_base_data(Config.base_data_path)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _configure_baseline(item.config, item.path)


def _load_model_profile(path):
    """Load a model-profiling shapes YAML for the optional 'Time Share' column.

    Returns a dict  {op_name: {"prefill": {...}, "decode": {...}}}  extracted
    from each op's ``profiling:`` sub-block, or None on error.  Never raises.
    """
    if not path:
        return None
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            print(
                f"[model-profile] {path} is not a valid mapping; 'Time Share' column disabled."
            )
            return None
        result = {}
        for op_name, entry in data.items():
            if not isinstance(entry, dict):
                continue
            profiling = entry.get("profiling")
            if isinstance(profiling, dict):
                result[op_name] = profiling
        return result or None
    except Exception as e:
        print(
            f"[model-profile] Failed to load {path}: {e}; 'Time Share' column disabled."
        )
        return None


def _get_native_baseline_skip_reason(marker, current_vendor):
    if marker.args:
        raise pytest.UsageError(
            "skip_native only accepts the keyword arguments 'vendors' and 'reason'"
        )

    unexpected = set(marker.kwargs) - {"vendors", "reason"}
    if unexpected:
        raise pytest.UsageError(
            f"skip_native got unexpected argument(s): {', '.join(sorted(unexpected))}"
        )

    vendors = marker.kwargs.get("vendors")
    if isinstance(vendors, str):
        vendors = (vendors,)
    elif isinstance(vendors, (list, tuple, set, frozenset)):
        vendors = tuple(vendors)
    else:
        raise pytest.UsageError(
            "skip_native requires 'vendors' to be a vendor name or a collection of vendor names"
        )

    if not vendors or not all(
        isinstance(vendor, str) and vendor.strip() for vendor in vendors
    ):
        raise pytest.UsageError(
            "skip_native requires at least one non-empty vendor name"
        )

    reason = marker.kwargs.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise pytest.UsageError("skip_native requires a non-empty 'reason'")

    normalized_vendors = {vendor.strip().lower() for vendor in vendors}
    if current_vendor.lower() not in normalized_vendors:
        return None
    return reason.strip()


def _deactivate_inactive_native_marker(item, current_vendor):
    marker = item.get_closest_marker("skip_native")
    if marker is None:
        return

    try:
        reason = _get_native_baseline_skip_reason(marker, current_vendor)
    except pytest.UsageError:
        # Keep invalid markers visible so the setup fixture reports the error.
        return

    if reason is not None:
        return

    for node in reversed(item.listchain()):
        if marker in node.own_markers:
            node.own_markers.remove(marker)
            return


def pytest_addoption(parser):
    parser.addoption(
        "--base-data",
        action="store",
        default=None,
        required=False,
        help=(
            "Path to an NVIDIA baseline JSON (e.g. op_perf_baseline.json). "
            "Used for the optional 'vs Base' column."
        ),
    )
    parser.addoption(
        "--reference-only",
        action="store_true",
        default=False,
        help="Run original benchmark baseline only; no candidate or timing.",
    )
    parser.addoption(
        (
            "--mode" if vendor_name != "kunlunxin" else "--fg_mode"
        ),  # TODO: fix pytest-* common --mode args
        action="store",
        default="kernel",
        required=False,
        choices=[mode.value for mode in consts.BenchMode],
        help=(
            "Specify how to measure latency, 'kernel' for device kernel, "
            "'operator' for end2end operator, 'wrapper' for runtime wrapper, "
            "or 'cudagraph' for CUDA Graph captured execution."
        ),
    )

    parser.addoption(
        "--level",
        action="store",
        default=None,
        required=False,
        choices=[level.value for level in consts.BenchLevel],
        help="Benchmark level: reference-only defaults to core; other modes default to comprehensive.",
    )

    parser.addoption(
        "--warmup",
        default=consts.DEFAULT_WARMUP_TIME,
        help="Time(ms) of warmup runs before benchmark run.",
    )

    parser.addoption(
        "--iter",
        default=consts.DEFAULT_ITER_TIME,
        help="Time(ms) of reps for each benchmark run.",
    )

    parser.addoption(
        "--warmup-times",
        type=int,
        default=consts.DEFAULT_WARMUP_TIMES,
        help="Number of warmup iterations (used on Ascend NPU).",
    )

    parser.addoption(
        "--repet-times",
        type=int,
        default=consts.DEFAULT_REPET_TIMES,
        help="Number of timed iterations (used on Ascend NPU).",
    )

    parser.addoption(
        "--query", action="store_true", default=False, help="Enable query mode"
    )

    parser.addoption(
        "--list-cases",
        action="store_true",
        help="Write tensor-free workload descriptions to --output; do not benchmark.",
    )
    parser.addoption(
        "--case-id",
        action="append",
        default=None,
        help="Benchmark only this exact workload ID. May be repeated.",
    )
    parser.addoption(
        "--profile-only",
        action="store_true",
        help="Replay exactly one case with candidate-only profiling.",
    )
    parser.addoption(
        "--preflight-only",
        action="store_true",
        help="Run each selected candidate case once and synchronize; no timing or correctness comparison.",
    )
    parser.addoption("--profile-warmup", type=int, default=10)
    parser.addoption("--profile-iterations", type=int, default=1)

    parser.addoption(
        "--metrics",
        action="append",
        default=None,
        required=False,
        choices=consts.ALL_AVAILABLE_METRICS,
        help=(
            "Specify the metrics we want to benchmark. "
            "If not specified, the metric items will vary according to the specified operation's category and name."
        ),
    )

    parser.addoption(
        "--dtypes",
        action="append",
        default=None,
        required=False,
        choices=[
            str(ele).split(".")[-1]
            for ele in consts.FLOAT_DTYPES
            + consts.INT_DTYPES
            + consts.BOOL_DTYPES
            + [torch.int8, torch.cfloat, torch.float8_e4m3fn]
        ],
        help=(
            "Specify the data types for benchmarks. "
            "If not specified, the dtype items will vary according to the specified operation's category and name."
        ),
    )

    parser.addoption(
        "--shape_file",
        action="store",
        default=os.path.join(os.path.dirname(__file__), "core_shapes.yaml"),
        required=False,
        help="Specify the shape file name for benchmarks. If not specified, a default shape list will be used.",
    )

    try:
        parser.addoption(
            "--record",
            action="store",
            default="none",
            required=False,
            choices=["none", "log", "json"],
            help="Benchmark info recorded in log/json files or not",
        )
        parser.addoption(
            "--output",
            default=REPORT_FILE,
            help="Path to report file for JSON output",
        )
    except ValueError:
        # Mixed test+benchmark pytest runs may already register --record in
        # tests/conftest.py. Reuse the existing option in that case.
        pass

    parser.addoption(
        "--parallel",
        action="store",
        type=int,
        default=0,
        help=(
            "Enable multi-GPU parallel benchmark execution across shapes. "
            "Example: --parallel 8 means using GPU 0~7 in parallel. "
            "Default 0 means serial execution."
        ),
    )

    parser.addoption(
        "--mm-layout",
        action="store",
        default=None,
        choices=["nn", "nt", "both"],
        help=(
            "Select the B layout for the MM benchmark: nn uses row-major B, "
            "nt uses column-major B, and both runs both layouts. By default, "
            "core runs nn while comprehensive runs both."
        ),
    )

    parser.addoption(
        "--model-profile",
        action="store",
        default=None,
        required=False,
        help=(
            "Path to a model-profiling shapes YAML "
            "(e.g. benchmark/models_shapes/285B.yaml). "
            "When provided: (1) --shape_file is overridden with this path, "
            "so only shapes defined in the YAML are benchmarked; "
            "(2) each op's profiling.prefill/decode metadata (pct, calls) "
            "is loaded and shown as a 'Time Share' column. "
            "Ops not present in the YAML are silently skipped."
        ),
    )

    try:
        parser.addoption(
            "--collect-marks",
            default=None,
            help="Collect the tests with marker information and write to the specified file",
        )
    except ValueError:
        pass

    parser.addoption(
        "--kernel-check",
        action="store_true",
        default=False,
        help=(
            "Profile the torch baseline for each operator case and verify "
            "that at least one device kernel is launched. Operators that do "
            "not invoke any device kernel are reported at session end."
        ),
    )

    # Add dynamic operator override options
    add_override_arguments(parser)


def pytest_addhooks(pluginmanager):
    pluginmanager.add_hookspecs(ProfileHooks)


def pytest_configure(config):
    global Config  # noqa: F824
    global REPORT_FILE
    global REGISTERED_MARKS

    config.addinivalue_line(
        "markers",
        "skip_native(vendors, reason): skip the native benchmark baseline for selected vendors",
    )

    Config = BenchConfig()
    Config.ref_as_candidate = validate_ref_as_candidate_options(config)
    Config.reference_only = validate_reference_options(config)
    CASE_LISTS.clear()
    TEST_RESULTS.clear()

    REGISTERED_MARKS = {
        marker.split(":")[0].strip() for marker in config.getini("markers")
    }

    mode_value = config.getoption(
        "--mode" if vendor_name != "kunlunxin" else "--fg_mode"
    )
    Config.mode = consts.BenchMode(mode_value)

    Config.query = config.getoption("--query")
    Config.list_cases = config.getoption("--list-cases")
    Config.case_ids = config.getoption("--case-id")
    Config.profile_only = config.getoption("--profile-only")
    Config.preflight_only = config.getoption("--preflight-only")
    Config.profile_warmup = config.getoption("--profile-warmup")
    Config.profile_iterations = config.getoption("--profile-iterations")
    if Config.preflight_only and (
        Config.profile_only or Config.list_cases or Config.query
    ):
        raise pytest.UsageError(
            "--preflight-only cannot be combined with --profile-only, --list-cases or --query."
        )
    if Config.preflight_only and config.getoption("--parallel"):
        raise pytest.UsageError("--preflight-only does not support --parallel.")
    if Config.list_cases and Config.case_ids is not None:
        raise pytest.UsageError("--list-cases cannot be combined with --case-id.")
    if Config.query and (Config.list_cases or Config.case_ids is not None):
        raise pytest.UsageError(
            "--query cannot be combined with case listing/selection."
        )
    if Config.case_ids is not None and len(Config.case_ids) != len(
        set(Config.case_ids)
    ):
        raise pytest.UsageError("Duplicate --case-id values are not allowed.")
    if Config.profile_only and (Config.case_ids is None or len(Config.case_ids) != 1):
        raise pytest.UsageError("--profile-only requires exactly one --case-id.")
    if Config.profile_only and Config.list_cases:
        raise pytest.UsageError("--profile-only cannot be combined with --list-cases.")
    if Config.profile_warmup < 0 or Config.profile_iterations < 1:
        raise pytest.UsageError(
            "profile warmup must be non-negative and iterations positive"
        )

    Config.profile_hook = config.hook.pytest_flaggems_profile_scope

    Config.kernel_check = config.getoption("--kernel-check")
    Config.kernel_check_records = []
    if Config.kernel_check and (
        Config.preflight_only
        or Config.profile_only
        or Config.reference_only
        or Config.list_cases
        or Config.query
    ):
        raise pytest.UsageError(
            "--kernel-check cannot be combined with --preflight-only, "
            "--profile-only, --reference-only, --list-cases or --query."
        )

    level_value = config.getoption("--level")
    if level_value is None:
        level_value = "core" if Config.reference_only else "comprehensive"
    Config.bench_level = consts.BenchLevel(level_value)

    warmup_value = config.getoption("--warmup")
    Config.warm_up = int(warmup_value)

    iter_value = config.getoption("--iter")
    Config.repetition = int(iter_value)

    Config.warm_up_times = config.getoption("--warmup-times")
    Config.repet_times = config.getoption("--repet-times")
    if Config.warm_up_times < 0 or Config.repet_times < 1:
        raise pytest.UsageError(
            "warmup times must be non-negative and repet times positive"
        )

    types_str = config.getoption("--dtypes")
    dtypes = [getattr(torch, dtype) for dtype in types_str] if types_str else types_str
    Config.user_desired_dtypes = dtypes

    metrics = config.getoption("--metrics")
    Config.user_desired_metrics = metrics

    shape_file_str = config.getoption("--shape_file")
    Config.shape_file = shape_file_str

    # --model-profile: load profiling YAML and force --shape_file to it so
    # only the ops/shapes defined there are benchmarked.
    model_profile_path = config.getoption("--model-profile")
    if model_profile_path:
        loaded = _load_model_profile(model_profile_path)
        if loaded is not None:
            Config.model_profile = loaded
            Config.shape_file = model_profile_path
            print(
                f"[model-profile] Loaded {model_profile_path}: "
                f"{len(loaded)} operators; --shape_file overridden with this file."
            )

    Config.record_log = config.getoption("--record") == "log"
    Config.record_json = config.getoption("--record") == "json"

    Config.parallel = int(config.getoption("--parallel") or 0)
    Config.mm_layout = config.getoption("--mm-layout")
    if Config.record_json or Config.list_cases:
        Config.output = config.getoption("--output")
        REPORT_FILE = Config.output
    if Config.reference_only:
        Config.record_json = True
        REPORT_FILE = config.getoption("--output") or "reference_result.json"

    if Config.record_log:
        cmd_args = [
            arg.replace(".py", "").replace("=", "_").replace("/", "_")
            for arg in config.invocation_params.args
        ]

        log_file = "result_{}.log".format("_".join(cmd_args)).replace("_-", "-")

        for h in list(recordLogger.handlers):
            recordLogger.removeHandler(h)
            try:
                h.close()
            except Exception as e:
                import warnings

                warnings.warn(f"Failed to close handler: {e}")

        handler = logging.FileHandler(log_file, mode="w", encoding="utf-8", delay=False)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        recordLogger.addHandler(handler)
        recordLogger.setLevel(logging.INFO)
        emit_record_logger("Benchmark record logger enabled")

    # Apply dynamic operator overrides
    config._override_registry = apply_overrides_from_args(config.option)
    Config.override_registry = config._override_registry


def pytest_unconfigure(config):
    """Cleanup: restore all overridden operators."""
    if hasattr(config, "_override_registry"):
        config._override_registry.restore_all()


@pytest.fixture(scope="session", autouse=True)
def setup_once(request):
    if request.config.getoption("--query"):
        print("\nThis is query mode; all benchmark functions will be skipped.")
    elif (
        vendor_name == "mthreads"
        and Config.mode == consts.BenchMode.CUDAGRAPH
        and not (
            Config.list_cases
            or Config.preflight_only
            or Config.reference_only
            or Config.profile_only
        )
    ):
        # Graph benchmarks need CUDA-to-MUSA aliases, but collection does not.
        next_power_of_2 = triton.next_power_of_2
        try:
            importlib.import_module("torchada")
        finally:
            triton.next_power_of_2 = next_power_of_2


@pytest.fixture(scope="function", autouse=True)
def clear_function_cache(request):
    previous_nodeid = Config.current_nodeid
    Config.current_nodeid = request.node.nodeid
    try:
        yield
    finally:
        Config.current_nodeid = previous_nodeid
        if not Config.list_cases:
            torch_device_fn.empty_cache()


@pytest.fixture(scope="function", autouse=True)
def configure_native_baseline(request):
    Config.skip_native = False
    Config.native_baseline_skip_reason = None
    marker = request.node.get_closest_marker("skip_native")
    reason = (
        _get_native_baseline_skip_reason(marker, vendor_name)
        if marker is not None
        else None
    )
    Config.skip_native = reason is not None
    Config.native_baseline_skip_reason = reason
    try:
        yield
    finally:
        Config.skip_native = False
        Config.native_baseline_skip_reason = None


@pytest.fixture(scope="module", autouse=True)
def clear_module_cache():
    yield
    if not Config.list_cases:
        torch_device_fn.empty_cache()


@pytest.fixture()
def extract_and_log_op_attributes(request):
    print("")
    op_attributes = []

    # Extract the 'recommended_shapes' attribute from the pytest marker decoration.
    for mark in request.node.iter_markers():
        if mark.name in NON_OPERATOR_MARKS:
            continue
        op_specified_shapes = mark.kwargs.get("recommended_shapes")
        shape_desc = mark.kwargs.get("shape_desc", "M, N")
        rec_core_shapes = consts.get_recommended_shapes(mark.name, op_specified_shapes)

        if rec_core_shapes:
            attri = consts.OperationAttribute(
                op_name=mark.name,
                recommended_core_shapes=rec_core_shapes,
                shape_desc=shape_desc,
            )
            print(attri)
            op_attributes.append(attri.to_dict())

    if request.config.getoption("--query"):
        # Skip the real benchmark functions
        pytest.skip("Skipping benchmark due to the query parameter.")

    yield
    if Config.record_log and op_attributes:
        emit_record_logger(json.dumps(op_attributes, indent=2))


# When several tests share one operator mark, a failure stays visible and a
# skipped test never hides a passed one.
_RESULT_PRIORITY = {"skipped": 0, "passed": 1, "failed": 2}


@lru_cache(maxsize=1)
def _operator_ids():
    root = Path(__file__).resolve().parents[1]
    ids = set()
    for name in ("operators.yaml", "deprecated_operators.yaml"):
        path = root / "conf" / name
        if path.exists():
            with path.open() as f:
                data = yaml.safe_load(f) or {}
            ids.update(op["id"] for op in data.get("ops", []) if "id" in op)
    return frozenset(ids)


def _canonical_op_id(mark_name):
    """Invert tools/run_tests.py:op_marker() to the registered operator ID."""
    op_ids = _operator_ids()
    if mark_name in op_ids:
        return mark_name
    if mark_name.startswith("underscore_"):
        candidate = "_" + mark_name[len("underscore_") :]
        if candidate in op_ids:
            return candidate
    elif not mark_name.startswith("_"):
        candidate = "_" + mark_name
        if candidate in op_ids:
            return candidate
    return mark_name


def _record_outcome(op, outcome, test_case, reason):
    entry = TEST_RESULTS[op]
    previous = entry.get("result")
    if _RESULT_PRIORITY.get(previous, -1) > _RESULT_PRIORITY.get(outcome, -1):
        return
    entry["result"] = outcome
    entry["test_case"] = test_case
    entry["reason"] = reason


def get_reason(report):
    """Get reason for skipped or failed test."""

    if hasattr(report.longrepr, "reprcrash"):
        return report.longrepr.reprcrash.message

    if isinstance(report.longrepr, tuple):
        return report.longrepr[2]

    return str(report.longrepr)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    report = out.get_result()
    all_marks = [mark.name for mark in item.iter_markers()]
    # exclude pytest and benchmark control marks
    marks = [mark for mark in all_marks if mark not in NON_OPERATOR_MARKS]
    # Assume the first mark is the operator's ID, mapped back from op_marker().
    opid = _canonical_op_id(marks[0]) if marks else item.nodeid
    # Set the operator ID for the next function to use
    report.opid = opid


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    skipped_ids = []
    if report.when == "call":
        # Validate skips even when JSON recording is disabled.
        prefix = report.nodeid + "::"
        selected = getattr(Config, "case_ids", None)
        skipped_ids = sorted(
            case_id
            for case_id in getattr(Config, "skipped_case_ids", ())
            if case_id.startswith(prefix) and (selected is None or case_id in selected)
        )
    if Config.reference_only:
        if report.outcome in {"failed", "skipped"}:
            Config.reference_records.append(
                {
                    "nodeid": report.nodeid,
                    "operator": report.opid,
                    "status": "FAILED" if report.failed else "SKIP",
                    "reason": get_reason(report),
                    "pytest_phase": report.when,
                }
            )
        # Case iterators drop skipped workloads before yielding, so record them
        # here for the reference report and the --case-id validation.
        Config.reference_records.extend(
            {
                "case_id": case_id,
                "nodeid": report.nodeid,
                "operator": report.opid,
                "status": "SKIP",
                "reason": "Skipped by benchmark case iterator",
            }
            for case_id in skipped_ids
        )
        return
    if skipped_ids:
        Config.matched_skipped_case_ids.update(skipped_ids)
    if not Config.record_json:
        return

    if report.when != "call" and report.outcome == "passed":
        return

    op = report.opid
    result = TEST_RESULTS.setdefault(op, {})
    reason = None if report.outcome == "passed" else get_reason(report)
    outcome = report.outcome
    if report.when == "call":
        # Case iterators can skip workloads without raising pytest.skip().
        # IDs include the nodeid; keep skips attached to their owning test.
        if skipped_ids:
            result.setdefault("skipped_cases", []).extend(
                {
                    "test_case": report.nodeid,
                    "case_id": case_id,
                    "phase": report.when,
                    "reason": "Skipped by benchmark case iterator",
                }
                for case_id in skipped_ids
            )
            if outcome == "passed" and not any(
                case_id.startswith(prefix) for case_id in Config.executed_case_ids
            ):
                outcome = "skipped"
                reason = (
                    "All selected benchmark cases were skipped by the case iterator"
                )
    if report.outcome == "skipped":
        result.setdefault("skipped_cases", []).append(
            {"test_case": report.nodeid, "phase": report.when, "reason": reason}
        )
    _record_outcome(op, outcome, report.nodeid, reason)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Combine and dump the result into JSON."""
    if Config.override_unused:
        terminalreporter.write_line(
            "ERROR: --override named {} but no timed benchmark in this session "
            "invoked it. Those numbers would describe the built-in "
            "implementation rather than the requested candidate, so no report "
            "was written.".format(", ".join(repr(n) for n in Config.override_unused))
        )
        return
    if Config.reference_only:
        with open(REPORT_FILE, "w") as output:
            json.dump(
                reference_report(Config.reference_records, exitstatus=exitstatus),
                output,
                indent=2,
            )
        return
    if Config.preflight_only:
        if Config.record_json:
            with open(REPORT_FILE, "w") as f:
                json.dump(
                    {
                        "schema_version": "flaggems.preflight/v1",
                        "records": Config.preflight_records,
                    },
                    f,
                    indent=2,
                )
        return
    if Config.list_cases:
        with open(REPORT_FILE, "w") as f:
            json.dump(
                {
                    "schema_version": "flaggems.benchmark-case-list/v2",
                    "benchmarks": CASE_LISTS,
                },
                f,
                indent=2,
            )
        return
    if not Config.record_json:
        return

    data = TEST_RESULTS
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r") as f:
            existing_data = json.load(f)
        existing_data.update(TEST_RESULTS)
        data = existing_data

    with open(REPORT_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _unused_override_names():
    """Override names from --override that no timed case actually invoked.

    An override whose name does not match the operator being benchmarked is
    registered but never called, so the numbers describe the built-in
    implementation while still looking like a successful candidate run. Modes
    that never time a candidate are excluded: for them an unused override is
    expected rather than a mistake.
    """
    if Config is None or Config.override_registry is None:
        return []
    if (
        Config.query
        or Config.list_cases
        or Config.preflight_only
        or Config.reference_only
        or Config.ref_as_candidate
    ):
        return []
    return Config.override_registry.unused_overrides()


def pytest_sessionfinish(session, exitstatus):
    if Config is not None:
        Config.override_unused = _unused_override_names()
        if Config.override_unused and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if Config is not None and Config.reference_only:
        if reference_report(Config.reference_records)["status"] in {
            "UNSUPPORTED",
            "FAILED",
            "NO_CASES",
        }:
            if session.exitstatus == pytest.ExitCode.OK:
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if Config is not None and Config.preflight_only:
        incomplete = not Config.preflight_records or any(
            record["status"] != "passed" for record in Config.preflight_records
        )
        if incomplete and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if Config is not None and getattr(Config, "kernel_check", False):
        # Per-operator check: every operator must have at least one record
        # where invoked_kernel is True.  This prevents a kernel-launching
        # operator in the same file from masking a no-kernel operator.
        from collections import defaultdict

        by_operator = defaultdict(list)
        for record in Config.kernel_check_records:
            by_operator[record.get("operator", "<unknown>")].append(record)

        no_kernel_ops = sorted(
            op
            for op, records in by_operator.items()
            if not any(r.get("invoked_kernel") for r in records)
            and not any(r.get("status") == "exempt" for r in records)
        )
        if no_kernel_ops and session.exitstatus == pytest.ExitCode.OK:
            import sys

            print(
                f"\n⚠️  kernel-check FAILED — operators with no device kernel: "
                f"{', '.join(no_kernel_ops)}",
                file=sys.stderr,
            )
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        # Also fail when there are no records at all (nothing was checked).
        if not Config.kernel_check_records and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if Config is None or Config.case_ids is None:
        return
    requested = set(Config.case_ids)
    unknown = sorted(requested - Config.available_case_ids)
    skipped = (
        {r.get("case_id") for r in Config.reference_records if r["status"] == "SKIP"}
        if Config.reference_only
        else set()
    )
    if not Config.reference_only:
        skipped = requested & Config.matched_skipped_case_ids
        unknown = sorted(requested - Config.available_case_ids - skipped)
    not_executed = sorted(requested - Config.executed_case_ids - skipped)
    if unknown or not_executed:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line(
                f"FlagGems case selection failed: unknown={unknown}; not_executed={not_executed}"
            )
        # Preserve interrupts, configuration failures and internal errors.
        if session.exitstatus in (
            pytest.ExitCode.OK,
            pytest.ExitCode.NO_TESTS_COLLECTED,
        ):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_itemcollected(item):
    _deactivate_inactive_native_marker(item, vendor_name)


def pytest_collection_modifyitems(session, config, items):
    if Config.reference_only:
        correctness_root = Path(__file__).resolve().parents[1] / "tests"
        if any(
            Path(item.path).resolve().is_relative_to(correctness_root) for item in items
        ):
            raise pytest.UsageError(
                "--reference-only is for benchmark only; run correctness pytest separately"
            )
    collect_marks_file = config.getoption("--collect-marks")
    if not collect_marks_file:
        return

    report = []
    for item in items:
        data = {}

        # Collect some general information
        if item.cls:
            data["class"] = item.cls.__name__
        data["test_case"] = item.name
        if item.originalname:
            data["function"] = item.originalname
        data["file"] = item.location[0]

        all_marks = list(item.iter_markers())
        op_marks = [
            mark.name
            for mark in all_marks
            if mark.name not in NON_OPERATOR_MARKS and mark.name not in REGISTERED_MARKS
        ]

        data["marks"] = op_marks
        report.append(data)

    with open(collect_marks_file, "w") as f:
        yaml.dump(report, f, indent=2)

    # Skip all tests
    items.clear()


# ---------------------------------------------------------------------------
# Build-capability skips, mirroring tests/conftest.py.
#
# Benchmark tests can also hit vendor kernels that are stubs in this ATen build
# (cuDNN, mem-efficient attention, MKL-DNN, CUTLASS, cuSOLVER, QuantizedCUDA,
# ROCm grouped GEMM, vLLM fa3, ...). Turn exactly the backend's own build
# messages into skips; any other exception still fails, and a host that ships
# the kernel never raises.
_BACKEND_UNAVAILABLE_MESSAGES = (
    "not compiled with cuDNN support",
    "PyTorch was not compiled with cuDNN Flash Attention enabled",
    "USE_MEM_EFF_ATTENTION was not enabled for build",
    "MKL-DNN build is disabled",
    "CUTLASS not supported",
    "_sparse_semi_structured_tile: not supported",
    "_sparse_semi_structured_apply: not supported",
    "_sparse_semi_structured_apply_dense: not supported",
    "hipFFT doesn't support transforms of type",
    "is only supported on AMD gpu arch greater than or equal to CDNA2",
    "requires compiling PyTorch with cuSOLVER",
    "Could not run 'quantized::linear_prepack' with arguments from the "
    "'QuantizedCUDA' backend",
    "grouped gemm is not supported on ROCM",
    "hipSPARSELt not supported",
)
_BACKEND_MISSING_MODULES = ("No module named 'triton.language.extra.cuda'",)
_BACKEND_MISSING_ATTRS = ("object has no attribute 'get_scheduler_metadata'",)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except (
        RuntimeError,
        ModuleNotFoundError,
        AttributeError,
        pytest.fail.Exception,
    ) as exc:
        message = str(exc)
        unavailable = any(phrase in message for phrase in _BACKEND_UNAVAILABLE_MESSAGES)
        if isinstance(exc, ModuleNotFoundError):
            unavailable = unavailable or any(
                phrase in message for phrase in _BACKEND_MISSING_MODULES
            )
        if isinstance(exc, AttributeError):
            unavailable = unavailable or any(
                phrase in message for phrase in _BACKEND_MISSING_ATTRS
            )
        if unavailable:
            pytest.skip("backend capability unavailable: " + message.splitlines()[0])
        raise
