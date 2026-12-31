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

import logging
import re

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issues #3832: logger get '_sunrise.ops.xx', test need 'flag_gems.ops.xx'.",
)


def ops_list_to_str(ops_list):
    return "_".join(ops_list).replace(".", "_").replace("-", "_")


def _vendor_log_root(fn):
    """Return the top-level logger name used by *fn*'s module, or None if
    already under the flag_gems hierarchy."""
    root = fn.__module__.split(".")[0]
    return None if root == "flag_gems" else root


def _missing_op_logs(log_content, expected):
    logged = set(re.findall(r"^\[DEBUG\] ([^\s:]+):", log_content, re.MULTILINE))
    missing = []
    for name in expected:
        if name in logged:
            continue
        # Vendor modules can use logging.getLogger("flag_gems").getChild(__name__).
        if not name.startswith("flag_gems.") and f"flag_gems.{name}" in logged:
            continue
        missing.append(name)
    return missing


def _vendor_log_roots(*fns):
    """Return the set of non-flag_gems top-level logger names used by *fns*.

    A backend may override only some ops (e.g. hopper overrides ``mul`` but not
    ``add``), so every probed op has to be checked, not just one of them.
    """
    return {r for r in (_vendor_log_root(fn) for fn in fns) if r is not None}


def _capture_vendor_logs(caplog, vendor_roots):
    for root in vendor_roots:
        caplog.set_level(logging.DEBUG, logger=root)


def _extra_log_text(caplog, vendor_roots):
    """Format caplog records from *vendor_roots* as '[DEBUG] name.funcName: msg' lines."""
    if not vendor_roots:
        return ""
    if isinstance(vendor_roots, str):
        vendor_roots = {vendor_roots}
    return "\n".join(
        f"[DEBUG] {r.name}.{r.funcName}: {r.getMessage()}"
        for r in caplog.records
        if any(r.name.startswith(root) for root in vendor_roots)
    )


def run_ops_and_logs(tmp_path, filename, include=None, exclude=None):
    path_file = tmp_path / filename
    with flag_gems.use_gems(
        include=include, exclude=exclude, record=True, path=path_file
    ):
        a = torch.tensor([1.0, 2.0, 3.0], device=flag_gems.device)
        b = torch.tensor([4.0, 5.0, 6.0], device=flag_gems.device)
        v = torch.tensor(0.5, device=flag_gems.device)
        _ = a + b
        _ = a * b
        _ = torch.sum(a)
        cond = a > 0
        _ = torch.masked_fill(a, ~cond, v)

    assert path_file.exists(), f"Log file {path_file} not found"
    log_content = path_file.read_text()
    return log_content


def test_enable_vendor_log_names():
    logs = (
        "[DEBUG] flag_gems.ampere.ops.mul.mul: GEMS MUL\n"
        "[DEBUG] ampere.ops.sum.sum: GEMS SUM\n"
    )
    expected = ["ampere.ops.mul.mul", "ampere.ops.sum.sum"]
    assert not _missing_op_logs(logs, expected)
    unrelated = (
        "[DEBUG] flag_gems.hopper.ops.mul.mul: GEMS MUL\n"
        "[DEBUG] ampere.ops.sum.sum_dim: GEMS SUM_DIM\n"
    )
    assert _missing_op_logs(unrelated, expected) == expected


def test_enable(tmp_path, caplog):
    # Ops that must appear in the log. We use the actual functions so the logger
    # name and funcName are derived from the real implementation regardless of
    # which vendor backend has overridden them.
    _probe_ops = [
        flag_gems.add,
        flag_gems.mul,
        flag_gems.sum,
        flag_gems.gt_scalar,
        flag_gems.bitwise_not,
        flag_gems.masked_fill,
    ]
    vendor_roots = _vendor_log_roots(*_probe_ops)
    _capture_vendor_logs(caplog, vendor_roots)
    log_content = run_ops_and_logs(tmp_path, "gems_enable.log")
    log_content += _extra_log_text(caplog, vendor_roots)
    expected = [f"{fn.__module__}.{fn.__name__}" for fn in _probe_ops]
    missing = _missing_op_logs(log_content, expected)
    assert not missing, f"Missing expected log entries: {missing}"


@pytest.mark.parametrize(
    "exclude_op", [["masked_fill", "masked_fill_"], ["mul", "sum", "sum_dim"]]
)
def test_enable_with_exclude(exclude_op, tmp_path):
    log_content = run_ops_and_logs(
        tmp_path,
        f"gems_enable_without_{ops_list_to_str(exclude_op)}.log",
        exclude=exclude_op,
    )

    log_prefixes = {
        line.split(":", 1)[0].strip()
        for line in log_content.splitlines()
        if line.strip() and ":" in line
    }

    for op in exclude_op:
        present = [p for p in log_prefixes if op in p]
        assert not present, f"Found excluded op '{op}' in log file: {present}"


@pytest.mark.parametrize(
    "include_op", [["sum"], ["mul", "sum"], ["bitwise_not", "masked_fill"]]
)
def test_only_enable(include_op, tmp_path, caplog):
    vendor_roots = _vendor_log_roots(
        flag_gems.add, flag_gems.mul, flag_gems.sum, flag_gems.masked_fill
    )
    _capture_vendor_logs(caplog, vendor_roots)
    log_content = run_ops_and_logs(
        tmp_path,
        f"gems_only_enable_{ops_list_to_str(include_op)}.log",
        include=include_op,
    )
    log_content += _extra_log_text(caplog, vendor_roots)
    pattern = r"\[DEBUG\] \S+\.(\w+):"
    found_ops = set(re.findall(pattern, log_content))
    for op in found_ops:
        assert (
            op in include_op
        ), f"Found unexpected op '{op}' in log file. Allowed op: {include_op}"


def test_only_enable_with_yaml(tmp_path, caplog):
    include_ops = ["sum", "mul"]
    yaml_path = tmp_path / "only_enable.yaml"
    yaml_path.write_text("include:\n  - sum\n  - mul\n")

    vendor_roots = _vendor_log_roots(
        flag_gems.add, flag_gems.mul, flag_gems.sum, flag_gems.masked_fill
    )
    _capture_vendor_logs(caplog, vendor_roots)
    log_content = run_ops_and_logs(
        tmp_path,
        "gems_only_enable_yaml.log",
        include=str(yaml_path),
    )
    log_content += _extra_log_text(caplog, vendor_roots)
    # Match funcName (last segment after the last dot before the colon)
    pattern = r"\[DEBUG\] \S+\.(\w+):"
    found_ops = set(re.findall(pattern, log_content))

    assert found_ops, "No ops were logged; expected YAML include to be applied"
    assert "sum" in found_ops, "Expected 'sum' to be registered via YAML include"
    assert "mul" in found_ops, "Expected 'mul' to be registered via YAML include"
    unexpected = found_ops - set(include_ops)
    assert not unexpected, f"Found unexpected ops via YAML include: {unexpected}"


def test_only_enable_default(tmp_path, monkeypatch, caplog):
    # Create a mock YAML file with known include ops
    include_ops = ["sum", "mul", "add"]
    yaml_content = "include:\n" + "\n".join(f"  - {op}" for op in include_ops)
    yaml_path = tmp_path / "mock_enable_configs.yaml"
    yaml_path.write_text(yaml_content)

    monkeypatch.setattr(
        flag_gems.config,
        "get_default_enable_config",
        lambda vendor_name, arch_name: [yaml_path],
    )

    log_file = "gems_only_enable_default_mock.log"
    path_file = tmp_path / log_file

    # Map ops to torch functions for dynamic execution
    op_map = {
        "sum": lambda a, b: torch.sum(a),
        "mul": lambda a, b: a * b,
        "add": lambda a, b: a + b,
    }

    vendor_roots = _vendor_log_roots(flag_gems.add, flag_gems.mul, flag_gems.sum)
    if vendor_roots:
        caplog.clear()
        _capture_vendor_logs(caplog, vendor_roots)
    with flag_gems.use_gems(include="default", record=True, path=path_file):
        a = torch.tensor([1.0, 2.0, 3.0], device=flag_gems.device)
        b = torch.tensor([4.0, 5.0, 6.0], device=flag_gems.device)
        # Run a couple of ops from the include list to ensure they log.
        for op in include_ops[:2]:
            if op in op_map:
                _ = op_map[op](a, b)
            else:
                # Fallback: exercise a basic op to trigger logging.
                _ = a + b

    assert path_file.exists(), f"Log file {path_file} not found"
    log_content = path_file.read_text()
    log_content += _extra_log_text(caplog, vendor_roots)

    pattern = r"\[DEBUG\] \S+\.(\w+):"
    found_ops = set(re.findall(pattern, log_content))
    assert found_ops, "No ops were logged for default include"
    assert found_ops.issubset(
        set(include_ops)
    ), f"Found unexpected ops via default include: {found_ops - set(include_ops)}"


def test_index_backward_registration_only_enable(monkeypatch):
    def fail(exc):
        raise exc

    monkeypatch.setattr(flag_gems.runtime.error, "register_error", fail)

    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["index_backward"])
    finally:
        del lib
