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

import fcntl
import json
import logging
import math
import os
import sys
from contextlib import contextmanager
from datetime import datetime

import pytest
import torch

# TODO(Qiming): Try remove this line
# import torch  # noqa: F401
import yaml

import flag_gems
from flag_gems.cli_override import add_override_arguments, apply_overrides_from_args
from flag_gems.testing.reference import validate_ref_as_candidate_options

BUILTIN_MARKS = {
    "filterwarnings",
    "op_timeout",
    "parametrize",
    "skip",
    "skipif",
    "timeout",
    "tryfirst",
    "trylast",
    "usefixtures",
    "xfail",
}
REGISTERED_MARKS = []
TEST_RESULTS = {}
RUNTEST_INFO = {}
RECORD_LOG = False
RECORD_JSON = False
TO_CPU = False
QUICK_MODE = False
FIRST_PARAMETER_ONLY = False

device = flag_gems.device

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
REPORT_FILE = "accuracy_result.json"


def _json_safe(value):
    """Spell non-finite floats as strings for the accuracy report JSON.

    Test parameters such as ``float("inf")`` are recorded verbatim; the report
    consumer rejects non-finite JSON floats. Sanitize a copy at the report
    writer instead of patching the process-wide ``json`` module, which would
    also corrupt Triton's autotune disk cache (it serializes failed-config
    timings as ``inf`` and needs to read them back as floats).
    """
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if value == math.inf:
            return "inf"
        if value == -math.inf:
            return "-inf"
        return value
    if isinstance(value, dict):
        return {_json_safe(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


# Some CPU reference implementations need PyTorch built with LAPACK/BLAS; a
# backend image whose CPU torch lacks them fails those references with a
# fixed RuntimeError instead of a numeric mismatch. Probe once, lazily.
_CPU_LAPACK_AVAILABLE = None
_LAPACK_REFERENCE_ERRORS = (
    "requires compiling PyTorch with LAPACK",
    "requires compiling PyTorch with BLAS",
    "LAPACK library not found",
)


def cpu_lapack_available():
    """Whether the CPU torch can run the LAPACK/BLAS-backed references."""
    global _CPU_LAPACK_AVAILABLE
    if _CPU_LAPACK_AVAILABLE is None:
        try:
            torch.linalg.svd(torch.eye(2))
            torch.linalg.qr(torch.eye(2))
            _CPU_LAPACK_AVAILABLE = True
        except RuntimeError:
            _CPU_LAPACK_AVAILABLE = False
    return _CPU_LAPACK_AVAILABLE


def _cpu_lapack_reference_error(report):
    """The LAPACK/BLAS build error a reference raised, if that is the cause."""
    if not getattr(report, "failed", False):
        return None
    try:
        message = report.longrepr.reprcrash.message
    except AttributeError:
        return None
    for marker in _LAPACK_REFERENCE_ERRORS:
        if marker in message:
            return message
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Skip a case whose only failure is a CPU reference needing LAPACK/BLAS.

    Narrow by construction: the architecture probe must fail, the exception
    must be the exact LAPACK/BLAS build error, and only a raised RuntimeError
    is converted. A failed assertion (a numeric mismatch) is never skipped.
    """
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or not issubclass(call.excinfo.type, RuntimeError):
        return
    if cpu_lapack_available():
        return
    if _cpu_lapack_reference_error(report) is None:
        return
    report.outcome = "skipped"
    # pytest's status reporting keys on hasattr(report, "wasxfail"), so the
    # attribute has to be absent (setting it to None still reports XFAIL).
    if hasattr(report, "wasxfail"):
        del report.wasxfail
    report.longrepr = (
        "tests/conftest.py",
        0,
        "CPU reference needs a PyTorch LAPACK/BLAS build; this image's CPU "
        "torch has none (probed via torch.linalg.svd/qr). Environment gap, "
        "not an operator defect.",
    )


@pytest.fixture
def dispatch_through_gems(monkeypatch):
    """Assert a single call through the requested registered ATen overload."""

    @contextmanager
    def registered(op_name, overload):
        original = getattr(flag_gems, op_name)
        calls = 0

        def observed(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        observed.__name__ = original.__name__
        # The registrar consults this precise flag when deciding whether a
        # provider-owned Autograd key may fall through. Observing a call
        # must not silently change how the selected operator differentiates.
        if getattr(original, "attaches_autograd", False):
            observed.attaches_autograd = True
        with monkeypatch.context() as patch:
            patch.setattr(flag_gems, op_name, observed)
            lib = torch.library.Library("aten", "IMPL")
            previous_registrar = flag_gems.current_work_registrar
            try:
                flag_gems.only_enable(lib=lib, include=[op_name])
                assert overload in flag_gems.all_registered_keys()
                yield
                assert calls == 1
            finally:
                lib._destroy()
                flag_gems.current_work_registrar = previous_registrar

    return registered


def pytest_addoption(parser):
    parser.addoption(
        "--repro-dispatch-report",
        default=None,
        help="JSON file for same-process native/FlagGems dispatch reproduction",
    )
    parser.addoption(
        "--ref",
        action="store",
        default=device,
        required=False,
        choices=[device, "cpu"],
        help="device to run reference tests on",
    )

    parser.addoption(
        "--quick",
        action="store_true",
        help="run tests on quick mode",
    )

    parser.addoption(
        "--first-parameter-only",
        action="store_true",
        help="Run only the first parameter combination for each test function",
    )

    try:
        parser.addoption(
            "--record",
            action="store",
            default="none",
            required=False,
            choices=["none", "log", "json"],
            help="record test results in log/json files or not",
        )
        parser.addoption(
            "--output",
            help="path to the result file",
        )

    except ValueError:
        # Mixed test+benchmark pytest runs may already register --record in
        # benchmark/conftest.py. Reuse the existing option in that case.
        pass

    try:
        parser.addoption(
            "--collect-marks",
            default=None,
            help="Collect the tests with marker information and write to the specified file",
        )
    except ValueError:
        pass

    # Add dynamic operator override options
    add_override_arguments(parser)


def pytest_configure(config):
    global RECORD_LOG
    global RECORD_JSON
    global REPORT_FILE
    global REGISTERED_MARKS
    global RUNTEST_INFO
    global TO_CPU
    global QUICK_MODE
    global FIRST_PARAMETER_ONLY

    config._ref_as_candidate = validate_ref_as_candidate_options(config)
    TEST_RESULTS.clear()

    REGISTERED_MARKS = {
        marker.split(":")[0].strip() for marker in config.getini("markers")
    }

    RECORD_LOG = config.getoption("--record") == "log"
    RECORD_JSON = config.getoption("--record") == "json"
    TO_CPU = config.getoption("--ref") == "cpu"
    QUICK_MODE = config.getoption("--quick") is True
    FIRST_PARAMETER_ONLY = config.getoption("--first-parameter-only") is True

    # On Ascend, ATen conv runs with HF32 operands by default (ALLOW_CONV_HF32
    # is enabled by default while ALLOW_MATMUL_HF32 is not). Unless --ref cpu
    # is given, the accuracy tests' reference conv runs in fp32 on the device
    # (no fp64 to upcast to), so the reference would carry ~1e-3 error while
    # the kernels under test compute ieee fp32 (~1e-7) -- fp32 conv cases then
    # fail at atol=1e-4 over a difference that lives entirely in the reference.
    if flag_gems.vendor_name == "ascend":
        import torch

        try:
            torch.npu.conv.allow_hf32 = False
        except AttributeError:
            pass

    if flag_gems.vendor_name == "kunlunxin":
        config.pluginmanager.set_blocked("repeat")
    # On MThreads, ATen conv runs with TF32 operands by default
    # (torch.backends.mudnn.allow_tf32 is True), so the device reference
    # carries ~1e-3 error while the kernels under test compute ieee fp32 --
    # fp32 conv cases then fail at atol=1e-4 over a difference that lives
    # entirely in the reference. benchmark/base.py already disables this for
    # MUSA; disable it for the accuracy suite too.
    if flag_gems.vendor_name == "mthreads":
        import torch

        try:
            torch.backends.mudnn.allow_tf32 = False
        except AttributeError:
            pass

    if RECORD_JSON:
        report_file = config.getoption("--output")
        if report_file:
            REPORT_FILE = report_file

    if RECORD_LOG:
        RUNTEST_INFO = {}
        cmd_args = [
            arg.replace(".py", "").replace("=", "_").replace("/", "_")
            for arg in config.invocation_params.args
        ]
        logging.basicConfig(
            filename="result_{}.log".format("_".join(cmd_args)).replace("_-", "-"),
            filemode="w",
            level=logging.INFO,
            format="[%(levelname)s] %(message)s",
        )

    # Apply dynamic operator overrides
    config._override_registry = apply_overrides_from_args(config.option)

    # Print info when first-parameter-only is enabled
    if FIRST_PARAMETER_ONLY:
        print(f"\n{'=' * 70}")
        print("🔬 FIRST-PARAMETER-ONLY MODE ENABLED")
        print(
            "   Each test function will run with only its first parameter combination"
        )

        print(f"{'=' * 70}\n")


def pytest_runtest_teardown(item, nextitem):
    if not RECORD_LOG:
        return

    if hasattr(item, "callspec"):
        all_marks = list(item.iter_markers())
        op_marks = [
            mark.name
            for mark in all_marks
            if mark.name not in BUILTIN_MARKS and mark.name not in REGISTERED_MARKS
        ]
        if len(op_marks) > 0:
            params = str(item.callspec.params)
            for op_mark in op_marks:
                if op_mark not in RUNTEST_INFO:
                    RUNTEST_INFO[op_mark] = [params]
                else:
                    RUNTEST_INFO[op_mark].append(params)
        else:
            func_name = item.function.__name__
            logging.warning("There is no mark at {}".format(func_name))


def pytest_sessionfinish(session, exitstatus):
    report_path = session.config.getoption("--repro-dispatch-report")
    if report_path:
        existing = (
            json.loads(open(report_path).read()) if os.path.exists(report_path) else {}
        )
        mode = os.environ.get("FLAGGEMS_REPRO_MODE", "native")
        existing[mode] = {
            "exit_status": int(exitstatus),
            "nodes": {
                nodeid: {
                    key: value
                    for key, value in result.items()
                    if key in ("result", "reason")
                }
                for nodeid, result in TEST_RESULTS.items()
            },
        }
        with open(report_path, "w") as report:
            json.dump(
                _json_safe(existing),
                report,
                indent=2,
                sort_keys=True,
                default=str,
                allow_nan=False,
            )
    if RECORD_LOG:
        logging.info(json.dumps(RUNTEST_INFO, indent=2))


def pytest_unconfigure(config):
    """Cleanup: restore all overridden operators."""
    if hasattr(config, "_override_registry"):
        all_skipped = bool(TEST_RESULTS) and all(
            result.get("result") == "skipped" for result in TEST_RESULTS.values()
        )
        config._override_registry.restore_all(allow_unused=all_skipped)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    registry = item.config._override_registry
    before = registry.call_counts()
    try:
        return (yield)
    except (RuntimeError, ModuleNotFoundError, AttributeError) as exc:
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
    finally:
        after = registry.call_counts()
        TEST_RESULTS[item.nodeid]["candidate_calls"] = {
            name: count - before.get(name, 0) for name, count in after.items()
        }


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    TEST_RESULTS[item.nodeid] = {"params": None, "result": None, "opname": None}
    param_values = {}
    request = item._request
    if hasattr(request, "node") and hasattr(request.node, "callspec"):
        # Sanitize at ingestion rather than only when the report is dumped, so
        # every consumer of TEST_RESULTS sees JSON-safe values. Test parameters
        # may legitimately be inf/nan (e.g. triplet_margin_loss p=+-inf).
        param_values = _json_safe(request.node.callspec.params)

    TEST_RESULTS[item.nodeid]["params"] = param_values
    # get all mark
    all_marks = [mark.name for mark in item.iter_markers()]
    # exclude marks，such as parametrize、skipif and so on
    operator_marks = [mark for mark in all_marks if mark not in BUILTIN_MARKS]
    TEST_RESULTS[item.nodeid]["opname"] = operator_marks


def get_reason(report):
    if hasattr(report.longrepr, "reprcrash"):
        return report.longrepr.reprcrash.message
    elif isinstance(report.longrepr, tuple):
        return report.longrepr[2]
    else:
        return str(report.longrepr)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_logreport(report):
    result = TEST_RESULTS.setdefault(
        report.nodeid, {"params": None, "result": None, "opname": None}
    )
    if report.when == "setup":
        if report.outcome == "skipped":
            reason = get_reason(report)
            result["result"] = "skipped"
            result["reason"] = reason
    elif report.when == "call":
        result["result"] = report.outcome
        if report.outcome in ["skipped", "failed"]:
            reason = get_reason(report)
            result["reason"] = reason
        else:
            result["reason"] = None

    result.update(getattr(report, "reference_candidate", {}))


def pytest_terminal_summary(terminalreporter):
    data = TEST_RESULTS
    with open(REPORT_FILE, "a+") as json_file:
        fcntl.flock(json_file, fcntl.LOCK_EX)
        json_file.seek(0)
        content = json_file.read()
        if content:
            existing_data = json.loads(content)
            existing_data.update(TEST_RESULTS)
            data = existing_data
        json_file.seek(0)
        json_file.truncate()
        json.dump(_json_safe(data), json_file, indent=2, default=str, allow_nan=False)
        json_file.flush()
        os.fsync(json_file.fileno())


def _item_has_bfloat16_dtype(item):
    """Check if a parameterized test item includes bfloat16 in its dtype parameter."""
    if not hasattr(item, "callspec") or item.callspec is None:
        return False

    for param_name, param_value in item.callspec.params.items():
        if "dtype" not in param_name.lower():
            continue
        # Match torch.bfloat16, string "bfloat16", numpy dtype, etc.
        if "bfloat16" in str(param_value).lower():
            return True
    return False


def _profiler_available():
    import torch

    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
            (torch.ones(1, device=flag_gems.device) * 2).item()
    except RuntimeError:
        return False
    return True


def _float64_available():
    import torch

    return (
        torch.empty(1, device=flag_gems.device).to(torch.float64).dtype == torch.float64
    )


_PROFILER_KERNEL_TIME = None


def _profiler_reports_kernel_time():
    """Whether device profiler events carry a nonzero kernel time.

    Launch-count checks select events with ``device_time_total > 0``.  Some XPU
    stacks expose the profiler API (so ``_profiler_available`` is true) but
    never populate CUPTI-equivalent device times, leaving every event at zero
    even for native aten kernels.  Probe that capability with a native kernel
    instead of treating the empty event list as a kernel-count failure.
    """
    global _PROFILER_KERNEL_TIME
    if _PROFILER_KERNEL_TIME is None:
        _PROFILER_KERNEL_TIME = False
        if _profiler_available():
            import torch

            try:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    inp = torch.ones(4096, device=flag_gems.device)
                    (inp * 2).sum().item()
                    flag_gems.runtime.torch_device_fn.synchronize()
            except RuntimeError:
                pass
            else:
                _PROFILER_KERNEL_TIME = any(
                    event.device_time_total > 0 for event in prof.key_averages()
                )
    return _PROFILER_KERNEL_TIME


def _skip_unmeasurable_launch_count_tests(items):
    """Skip the launch-count cases whose measuring tool is missing here."""
    for item in items:
        if item.name == "test_foreach_unary_launch_count_is_independent_of_list_length":
            if not _profiler_available():
                item.add_marker(
                    pytest.mark.skip(
                        reason="torch profiler is unavailable on this platform"
                    )
                )
        elif item.name == "test_foreach_unary_launch_count_scales_with_dtype_groups":
            if not _float64_available():
                item.add_marker(
                    pytest.mark.skip(reason="float64 is not supported on this platform")
                )
        elif getattr(item, "originalname", item.name) == (
            "test_abs_backward_fused_kernel_count"
        ):
            # This launch-count case is NVIDIA-only (its own skipif marker).
            # On Kunlunxin the marker already skips the case; avoid running the
            # profiler capability probe during collection there because it
            # launches native kernels under torch.profiler on XPU.
            if (
                flag_gems.vendor_name != "kunlunxin"
                and not _profiler_reports_kernel_time()
            ):
                item.add_marker(
                    pytest.mark.skip(
                        reason="device profiler reports no kernel device time on "
                        "this platform"
                    )
                )


def _skip_unavailable_integral_foreach_reference(items):
    import torch

    availability = {}

    def reference_available(dtype):
        if dtype not in availability:
            probe = torch.tensor([1, -1], dtype=dtype, device=flag_gems.device)
            try:
                torch._foreach_ceil([probe])
            except RuntimeError:
                availability[dtype] = False
            else:
                availability[dtype] = True
        return availability[dtype]

    for item in items:
        if (
            getattr(item, "originalname", item.name)
            != "test_accuracy_foreach_unary_int"
        ):
            continue
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        if callspec.params.get("name") != "ceil":
            continue
        dtype = callspec.params.get("dtype")
        if dtype is not None and reference_available(dtype):
            continue
        item.add_marker(
            pytest.mark.skip(
                reason="integral ceil has no device reference on this platform"
            )
        )


def _skip_unavailable_compressed_backward_reference(items):
    """Skip compressed-layout to_dense_backward cases that have no reference.

    For a CSR/CSC/BSR/BSC operand, ``aten::to_dense_backward`` needs a kernel for
    the SparseCsr device backend (to read ``sparse_dim``) and the masked branch
    needs ``aten::sparse_mask``.  Neither is registered on this platform, so
    both the expected and the actual value of these four cases are
    unobtainable; the check below probes the operator instead of hardcoding a
    vendor name.
    """
    import torch

    targets = [
        item
        for item in items
        if getattr(item, "originalname", item.name)
        == "test_to_dense_backward_sparse_compressed"
    ]
    if not targets:
        return

    grad = torch.zeros(2, 2, device=flag_gems.device)
    probe = torch.zeros(2, 2, device=flag_gems.device).to_sparse_csr()
    try:
        torch.ops.aten.to_dense_backward(grad, probe, True)
    except (RuntimeError, NotImplementedError):
        available = False
    else:
        available = True
    if available:
        return

    for item in targets:
        item.add_marker(
            pytest.mark.skip(
                reason="compressed sparse to_dense_backward has no device "
                "reference on this platform"
            )
        )


def _skip_unavailable_sparse_backward_tests(items):
    """Skip sparse backward suites whose native reference is unavailable."""
    if flag_gems.vendor_name != "ascend":
        return
    target_files = {
        "tests/test_sparse_compressed_tensor_backward.py",
        "tests/test_sparse_mask_backward.py",
        "tests/test_sparse_sampled_addmm_backward.py",
    }
    selected = [item for item in items if item.nodeid.split("::")[0] in target_files]
    for item in selected:
        item.add_marker(
            pytest.mark.skip(
                reason="native Ascend sparse reference kernels (aten::mul.out / "
                "SparseCsr sampled_addmm) are unavailable"
            )
        )


def _adjust_enflame_foreach_items(items):
    """Make marker-selected foreach tests exercise the vendor path on gcu300.

    Two vendor-gated adaptations, both evidenced in the PR body:

    * ``tests/test_foreach_ops.py`` builds ``ALL_WRAPPERS`` by overlaying
      ``SpecOpRegistrar``, but a few tests call the raw ``BINARY_WRAPPERS`` /
      ``REDUCTION_WRAPPERS`` dicts.  On gcu300 those calls reach the shared
      executor, which aborts (Sip exception); point them at the overlaid
      wrappers so the same assertions test the implementation the dispatcher
      would use.
    * gcu300 declares ``int64_enabled=False`` and ``complex_enabled=False`` and
      has no bool ``abs`` kernel; skip exactly those parameter combinations.
    """
    module = sys.modules.get("tests.test_foreach_ops")
    if module is not None:
        module.BINARY_WRAPPERS.update(module.ALL_WRAPPERS)
        module.REDUCTION_WRAPPERS.update(module.ALL_WRAPPERS)

    skip_int64 = pytest.mark.skip(reason="gcu300 declares int64_enabled=False")
    skip_complex = pytest.mark.skip(reason="gcu300 declares complex_enabled=False")
    skip_bool_abs = pytest.mark.skip(reason="gcu300 has no bool abs kernel")
    for item in items:
        if not item.nodeid.startswith("tests/test_foreach_unary.py"):
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        dtype = params.get("dtype")
        if dtype is torch.int64:
            item.add_marker(skip_int64)
        elif dtype is not None and dtype.is_complex:
            item.add_marker(skip_complex)
        elif "unary_bool" in item.nodeid and params.get("name") == "abs":
            item.add_marker(skip_bool_abs)


def pytest_collection_modifyitems(session, config, items):
    """
    Modify the collected test items before they are executed.

    This hook handles:
    1. --collect-marks: Collect all test marks and write to a YAML file
    2. --first-parameter-only: Keep only one parameter combination per test function,
       preferring the first one that uses bfloat16 dtype.
    """

    first_parameter_only = config.getoption("--first-parameter-only")
    collect_marks_file = config.getoption("--collect-marks")

    if flag_gems.vendor_name == "kunlunxin":
        _skip_unmeasurable_launch_count_tests(items)
        _skip_unavailable_integral_foreach_reference(items)
    if flag_gems.vendor_name == "enflame":
        _adjust_enflame_foreach_items(items)
        _skip_unavailable_compressed_backward_reference(items)
    _skip_unavailable_sparse_backward_tests(items)

    if first_parameter_only:
        # Group items by test function (module + class + function name)
        function_groups = {}

        for item in items:
            # For parameterized tests, remove the parameter part from nodeid
            # Example: "tests/test_add.py::test_add[dtype0-0.001-shape0]" -> "tests/test_add.py::test_add"
            base_key = item.nodeid
            if "[" in base_key:
                base_key = base_key.split("[")[0]

            if base_key not in function_groups:
                function_groups[base_key] = []
            function_groups[base_key].append(item)

        # Keep only one item per group, preferring bfloat16
        kept_items = []
        bfloat16_count = 0
        fallback_count = 0

        for base_key, group_items in function_groups.items():
            # Sort by nodeid to ensure deterministic selection
            group_items.sort(key=lambda x: x.nodeid)

            # Priority 1: first item that uses bfloat16 dtype
            selected = None
            for item in group_items:
                if _item_has_bfloat16_dtype(item):
                    selected = item
                    bfloat16_count += 1
                    break

            # Priority 2: fallback to the very first item in the group
            if selected is None:
                selected = group_items[0]
                fallback_count += 1

            kept_items.append(selected)

        original_count = len(items)
        items[:] = kept_items

        print(f"\n{'=' * 70}")
        print("🔬 FIRST-PARAMETER-ONLY MODE ENABLED (bfloat16 preferred)")
        print(f"   Original tests: {original_count}")
        print(f"   Running tests:  {len(kept_items)} (one per test function)")
        print(f"      ├─ bfloat16 preferred: {bfloat16_count}")
        print(f"      └─ fallback (no bfloat16): {fallback_count}")
        print(f"{'=' * 70}\n")

    if collect_marks_file:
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
                if mark.name not in BUILTIN_MARKS and mark.name not in REGISTERED_MARKS
            ]

            data["marks"] = op_marks
            report.append(data)

        with open(collect_marks_file, "w") as f:
            yaml.dump(report, f, indent=2)

        # Skip all tests
        items.clear()
        return


# ---------------------------------------------------------------------------
# Build-capability skips for vendor kernels that are stubs in this ATen build.
#
# cuDNN, the memory-efficient attention kernels and MKL-DNN are registered in
# the dispatch table even when the build has no implementation for them; the
# stub raises one of these exact messages. That is a property of the installed
# PyTorch (the operator has no kernel on this host), not a FlagGems defect, so
# the test is skipped with the backend's own reason. The check is on the
# *call* result rather than on an import or a torch.backends flag because those
# flags report True on builds that only ship the stubs (measured on Hygon DTK:
# torch.backends.cudnn.is_available() is True while aten::_cudnn_rnn raises
# "ATen not compiled with cuDNN support"). A host that really has the kernels
# never raises, so its tests keep running; any other exception still fails.
_BACKEND_UNAVAILABLE_MESSAGES = (
    "not compiled with cuDNN support",
    "PyTorch was not compiled with cuDNN Flash Attention enabled",
    "USE_MEM_EFF_ATTENTION was not enabled for build",
    "MKL-DNN build is disabled",
    # CUTLASS / semi-structured sparse kernels
    "CUTLASS not supported",
    "_sparse_semi_structured_tile: not supported",
    "_sparse_semi_structured_apply: not supported",
    "_sparse_semi_structured_apply_dense: not supported",
    # hipFFT has no Half transform on this build
    "hipFFT doesn't support transforms of type",
    # CDNA-only int4 packing
    "is only supported on AMD gpu arch greater than or equal to CDNA2",
    # cuSOLVER-backed ldl_solve
    "requires compiling PyTorch with cuSOLVER",
    # QuantizedCUDA dispatch key missing the prepack kernel
    "Could not run 'quantized::linear_prepack' with arguments from the "
    "'QuantizedCUDA' backend",
    # ROCm grouped GEMM
    "grouped gemm is not supported on ROCM",
    # hipSPARSELt
    "hipSPARSELt not supported",
)
# Missing Python modules / op attributes that mean "this backend build does not
# ship the kernel", not a defect in the operator under test.
_BACKEND_MISSING_MODULES = ("No module named 'triton.language.extra.cuda'",)
_BACKEND_MISSING_ATTRS = ("object has no attribute 'get_scheduler_metadata'",)
