# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep parameterized benchmark outcomes visible in the operator report."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

conftest = SimpleNamespace(pytest_runtest_logreport=None, pytest_sessionfinish=None)


@pytest.fixture
def recording(monkeypatch):
    config = SimpleNamespace(
        reference_only=False,
        record_json=True,
        reference_records=[],
        case_ids=None,
        available_case_ids=set(),
        executed_case_ids=set(),
        skipped_case_ids=set(),
        matched_skipped_case_ids=set(),
        override_registry=None,
        preflight_only=False,
    )
    records = {}
    path = Path(__file__).resolve().parents[2] / "benchmark/conftest.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "get_reason",
        "_record_outcome",
        "_unused_override_names",
        "pytest_runtest_logreport",
        "pytest_sessionfinish",
    }
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "_RESULT_PRIORITY"
                for t in node.targets
            )
        )
    ]
    nodes.extend(
        node
        for node in ast.parse(path.with_name("reference.py").read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "reference_report"
    )
    namespace = {"pytest": pytest, "Config": config, "TEST_RESULTS": records}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    for name in ("pytest_runtest_logreport", "pytest_sessionfinish"):
        monkeypatch.setattr(conftest, name, namespace[name])
    return config, records


def _report(outcome, when="call", nodeid="test_metadata[case]"):
    return SimpleNamespace(
        outcome=outcome,
        when=when,
        nodeid=nodeid,
        opid="underscore_assert_tensor_metadata",
        failed=outcome == "failed",
        longrepr=("test_metadata.py", 1, outcome + " reason"),
    )


@pytest.mark.parametrize("skip_when", ["setup", "call"])
@pytest.mark.parametrize("skip_first", [False, True])
def test_supported_timings_survive_partial_skips(recording, skip_when, skip_first):
    _, records = recording
    metrics = [{"latency": 1.0, "latency_base": 1.0}]
    records["underscore_assert_tensor_metadata"] = {"details": metrics}
    passed = _report("passed", nodeid="test_metadata[supported]")
    skipped = _report("skipped", skip_when, "test_metadata[device-layout]")
    for report in ([skipped, passed] if skip_first else [passed, skipped]):
        conftest.pytest_runtest_logreport(report)
    result = records[passed.opid]
    assert result["result"] == "passed"
    assert result["test_case"] == passed.nodeid
    assert result["reason"] is None
    assert result["details"] is metrics
    assert result["skipped_cases"] == [
        {"test_case": skipped.nodeid, "phase": skip_when, "reason": "skipped reason"}
    ]


@pytest.mark.parametrize("failure_when", ["setup", "call", "teardown"])
@pytest.mark.parametrize("later_outcome", ["passed", "skipped"])
def test_later_parameter_cannot_hide_failure(recording, failure_when, later_outcome):
    _, records = recording
    failed = _report("failed", failure_when, "test_metadata[failed]")
    conftest.pytest_runtest_logreport(failed)
    conftest.pytest_runtest_logreport(_report(later_outcome))
    result = records[failed.opid]
    assert result["result"] == "failed"
    assert result["test_case"] == failed.nodeid
    assert result["reason"] == "failed reason"


def test_teardown_failure_overrides_successful_call(recording):
    _, records = recording
    conftest.pytest_runtest_logreport(_report("passed"))
    conftest.pytest_runtest_logreport(_report("failed", "teardown"))
    result = records["underscore_assert_tensor_metadata"]
    assert result["result"] == "failed"
    assert result["reason"] == "failed reason"


def test_all_skipped_parameters_remain_skipped(recording):
    _, records = recording
    for nodeid in ["test_metadata[device]", "test_metadata[layout]"]:
        conftest.pytest_runtest_logreport(_report("skipped", "setup", nodeid))
    result = records["underscore_assert_tensor_metadata"]
    assert result["result"] == "skipped"
    assert len(result["skipped_cases"]) == 2


def test_reference_only_reporting_is_unchanged(recording):
    config, records = recording
    config.reference_only = True
    report = _report("failed", "teardown")
    conftest.pytest_runtest_logreport(report)
    assert records == {}
    assert config.reference_records == [
        {
            "nodeid": report.nodeid,
            "operator": report.opid,
            "status": "FAILED",
            "reason": "failed reason",
            "pytest_phase": "teardown",
        }
    ]


def test_recording_disabled_leaves_results_untouched(recording):
    config, records = recording
    config.record_json = False
    conftest.pytest_runtest_logreport(_report("failed"))
    assert records == {}


def _session(exitstatus=pytest.ExitCode.OK):
    messages = []
    reporter = SimpleNamespace(write_line=messages.append)
    config = SimpleNamespace(
        pluginmanager=SimpleNamespace(get_plugin=lambda name: reporter)
    )
    return SimpleNamespace(exitstatus=exitstatus, config=config), messages


@pytest.mark.parametrize(
    "executed,outcome,expected",
    [
        (False, "passed", "skipped"),
        (True, "passed", "passed"),
        (True, "failed", "failed"),
    ],
)
def test_iterator_skips_preserve_timings_and_failures(
    recording, executed, outcome, expected
):
    config, records = recording
    report = _report(outcome)
    skipped = [f"{report.nodeid}::core::float16::{i}" for i in (0, 1)]
    config.skipped_case_ids.update(reversed(skipped))
    metrics = [{"latency": 1.0}]
    if executed:
        config.executed_case_ids.add(f"{report.nodeid}::core::float32::0")
        records[report.opid] = {"details": metrics}
    for phase in ("setup", "call", "teardown"):
        conftest.pytest_runtest_logreport(
            _report(outcome if phase == "call" else "passed", phase)
        )
    result = records[report.opid]
    assert result["result"] == expected
    assert [row["case_id"] for row in result["skipped_cases"]] == skipped
    assert all(
        row["test_case"] == report.nodeid and row["phase"] == "call" and row["reason"]
        for row in result["skipped_cases"]
    )
    if executed:
        assert result["details"] is metrics
    else:
        assert "details" not in result
    if outcome == "failed":
        assert result["reason"] == "failed reason"
        conftest.pytest_runtest_logreport(_report("passed"))
        assert result["result"] == "failed"


@pytest.mark.parametrize(
    "selected,executed,record_json,failed,unresolved",
    [
        (("skip",), False, True, False, None),
        (("skip", "run"), True, True, False, None),
        (("skip", "unknown"), False, True, False, "unknown"),
        (("foreign",), False, True, False, "foreign"),
        (("skip",), False, False, False, None),
        (("skip", "unknown"), False, False, False, "unknown"),
        (("run",), True, True, False, None),
        (("skip",), False, True, True, None),
    ],
    ids=[
        "all-skip",
        "mixed",
        "unknown",
        "foreign",
        "no-json",
        "no-json-unknown",
        "unselected",
        "failed",
    ],
)
def test_iterator_case_selection(
    recording, selected, executed, record_json, failed, unresolved
):
    config, records = recording
    report = _report("failed" if failed else "passed")
    ids = {
        name: f"{report.nodeid}::core::float16::{i}"
        for i, name in enumerate(("skip", "run", "unknown"))
    }
    ids["foreign"] = f"{report.nodeid}[other]::core::float16::0"
    config.case_ids = [ids[name] for name in selected]
    config.record_json = record_json
    config.skipped_case_ids.update((ids["skip"], ids["foreign"]))
    if executed:
        config.available_case_ids.add(ids["run"])
        config.executed_case_ids.add(ids["run"])
    conftest.pytest_runtest_logreport(report)
    session, messages = _session(
        pytest.ExitCode.TESTS_FAILED if failed else pytest.ExitCode.OK
    )
    conftest.pytest_sessionfinish(session, session.exitstatus)
    assert session.exitstatus == (
        pytest.ExitCode.TESTS_FAILED if failed or unresolved else pytest.ExitCode.OK
    )
    if unresolved:
        assert messages == [
            f"FlagGems case selection failed: unknown={[ids[unresolved]]}; not_executed={[ids[unresolved]]}"
        ]
    else:
        assert messages == []
    assert config.matched_skipped_case_ids == (
        {ids["skip"]} if "skip" in selected else set()
    )
    assert ids["skip"] not in config.available_case_ids | config.executed_case_ids
    if record_json:
        assert [
            row["case_id"] for row in records[report.opid].get("skipped_cases", [])
        ] == sorted(config.matched_skipped_case_ids)
    else:
        assert records == {}


@pytest.mark.parametrize("available", [False, True])
def test_reference_selection_keeps_its_own_skip_contract(recording, available):
    config, records = recording
    report = _report("passed")
    case_id = f"{report.nodeid}::core::float16::0"
    config.reference_only = True
    config.case_ids = [case_id]
    config.skipped_case_ids.add(case_id)
    if available:
        config.available_case_ids.add(case_id)
    conftest.pytest_runtest_logreport(report)
    assert [
        (r["case_id"], r["nodeid"], r["operator"], r["status"])
        for r in config.reference_records
    ] == [(case_id, report.nodeid, report.opid, "SKIP")]
    session, _ = _session()
    conftest.pytest_sessionfinish(session, session.exitstatus)
    assert session.exitstatus == (
        pytest.ExitCode.OK if available else pytest.ExitCode.TESTS_FAILED
    )
    assert config.matched_skipped_case_ids == set()
    assert records == {}
