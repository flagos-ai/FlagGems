# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only integration checks for shared backend test revision handling."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def executable(path, body):
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.mark.parametrize("containerized", [True, False])
@pytest.mark.parametrize("existing", [True, False])
def test_ondemand_uses_requested_base_revision(tmp_path, containerized, existing):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-b", "master")
    git(origin, "config", "user.email", "ci@example.com")
    git(origin, "config", "user.name", "CI Test")
    (origin / "tests").mkdir()
    (origin / "tests/test_op.py").write_text(
        "@pytest.mark.add\n" if existing else "@pytest.mark.other\n"
    )
    (origin / "tools").mkdir()
    executable(
        origin / "tools/run_tests.py",
        'printf "%s|%s|%s\\n" "$(git rev-parse HEAD)" "$*" "${NATIVE_ACTIVE:-no}" >> "$TRACE"\n'
        'while [[ "$1" != --output-dir ]]; do shift; done\n'
        'mkdir "$2"\ngit rev-parse HEAD > "$2/revision"\n',
    )
    executable(origin / "tools/psum_text", 'printf "report\\n" > report.md\n')
    git(origin, "add", ".")
    git(origin, "commit", "-m", "baseline")
    base = git(origin, "rev-parse", "HEAD")
    work = tmp_path / "work"
    subprocess.run(
        ["git", "clone", str(origin), str(work)], check=True, capture_output=True
    )
    git(work, "config", "user.email", "ci@example.com")
    git(work, "config", "user.name", "CI Test")
    (work / "tests/test_op.py").write_text("@pytest.mark.add\n# head revision\n")
    git(work, "add", ".")
    git(work, "commit", "-m", "head")
    head = git(work, "rev-parse", "HEAD")
    if not containerized:
        activate = work / ".venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.write_text("export NATIVE_ACTIVE=yes\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(
        bin_dir / "pip",
        'printf "install|%s|%s\\n" "$(git rev-parse HEAD)" "$*" >> "$TRACE"\n',
    )
    # Stale artifacts must not become part of this request's comparison.
    (work / "results").mkdir()
    (work / "results/stale").touch()
    trace = tmp_path / "trace"
    subprocess.run(
        ["bash", str(ROOT / ".github/scripts/backend-ondemand-test.sh")],
        cwd=work,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TRACE": str(trace),
            "CONTAINERIZED": str(containerized).lower(),
            "BACKEND": "ascend-cann900",
            "OPS": "add",
            "BASELINE_REF": base,
            "AVAILABLE_GPUS": "2,3",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert (work / "report.md").read_text() == "report\n"
    assert not (work / "results/stale").exists()
    lines = trace.read_text().splitlines()
    assert lines[0].startswith(f"{head}|--ops add --gpus 2,3 ")
    assert lines[0].endswith("|no" if containerized else "|yes")
    if existing:
        assert lines[1] == f"install|{base}|install --no-deps ."
        assert lines[2].startswith(f"{base}|--ops add --gpus 2,3 ")
        assert (work / "results/before/revision").read_text().strip() == base
        assert (work / "results/after/revision").read_text().strip() == head
    else:
        assert len(lines) == 1
        assert (work / "results/revision").read_text().strip() == head


def test_all_entrypoints_use_shared_backend_dispatcher():
    for filename, jobs in {
        "daily.yaml": ["ascend-op"],
        "unittest.yaml": ["backend-tests", "alpha-ops"],
        "command.yaml": ["test-operator"],
    }.items():
        workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
        for name in jobs:
            job = workflow["jobs"][name]
            assert job["uses"] == "./.github/workflows/backend-test-matrix.yaml"
            assert "strategy" not in job
    executor = yaml.safe_load(
        (ROOT / ".github/workflows/backend-test.yaml").read_text()
    )
    assert list(executor["jobs"]) == ["test"]


def test_hygon_pr_retry_uses_event_commit():
    # A queued workflow can outlive refs/pull/<number>/merge. The retry
    # action defaults to github.ref even after the first checkout succeeded.
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/backend-test.yaml").read_text()
    )
    retries = [
        step
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("uses", "").startswith("flagos-ai/FlagOps/actions/checkout-retry@")
    ]
    first, requested = retries
    assert first["with"]["ref"] == (
        "${{ github.event_name == 'pull_request' && "
        "startsWith(env.BACKEND, 'hygon-') && github.sha || '' }}"
    )
    assert requested["with"]["ref"] == "${{ inputs.checkout_ref }}"
