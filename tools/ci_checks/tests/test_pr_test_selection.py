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

"""CPU-only regression checks for PR routing and zero-test failures."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "path,required",
    [
        ("src/flag_gems/ops/conv_transpose2d.py", True),
        ("src/flag_gems/ops/__init__.py", True),
        ("src/flag_gems/runtime/op_registrar.py", True),
        ("src/flag_gems/runtime/backend/device_finder.py", True),
        ("src/flag_gems/utils/libentry.py", True),
        ("tests/test_slice_copy.py", True),
        ("src/flag_gems/runtime/backend/_mthreads/ops/add.py", False),
        ("README.md", False),
    ],
)
def test_workflow_routes_source_changes(path, required):
    workflow = yaml.safe_load((ROOT / ".github/workflows/unittest.yaml").read_text())
    steps = workflow["jobs"]["preprocess"]["steps"]
    script = next(s for s in steps if s.get("id") == "test-requirements")["with"][
        "script"
    ]
    result = subprocess.run(
        [
            "node",
            "-e",
            "const core = {setOutput: (_, value) => console.log(value)};\n" + script,
        ],
        env={**os.environ, "CHANGED_FILES": path},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(required).lower()
    assert "requires_triton_tests" in workflow["jobs"]["triton-test"]["if"]


@pytest.mark.parametrize(
    "required,extra,code",
    [
        (["covered"], [], 0),
        (["missing"], [], 4),
        (["covered", "missing"], [], 4),
        (["covered"], ["-k", "nothing_matches"], 4),
    ],
)
@pytest.mark.parametrize("shadow_tools", [False, True])
def test_required_markers_fail_individually(
    tmp_path, required, extra, code, shadow_tools
):
    pythonpath = [str(ROOT / "tools")]
    if shadow_tools:
        # Reproduce container images with an unrelated regular tools package.
        package = tmp_path / "installed" / "tools"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        pythonpath.append(str(package.parent))
    (tmp_path / "test_example.py").write_text(
        "import pytest\n@pytest.mark.covered\ndef test_example(): pass\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--data-file",
            str(tmp_path / ".coverage"),
            "-m",
            "pytest",
            "-p",
            "ci_checks.pytest_required_tests",
            *[f"--require-op-marker={marker}" for marker in required],
            *extra,
            "-q",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(pythonpath),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == code, result.stdout + result.stderr
    if code:
        assert "zero selected accuracy tests" in result.stderr


def test_unknown_generic_operator_is_not_dropped():
    result = subprocess.run(
        [
            sys.executable,
            "tools/ci_checks/derive_changed_operators.py",
            "--ops-only",
            "--require-generic-tests",
            "--changed-files",
            "src/flag_gems/ops/ci_missing_operator.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "ci_missing_operator"


@pytest.mark.parametrize(
    "path,smoke,derive_fails",
    [
        ("src/flag_gems/utils/libentry.py", True, False),
        ("src/flag_gems/runtime/backend/device_finder.py", True, False),
        ("src/flag_gems/ops/__init__.py", True, False),
        ("src/flag_gems/runtime/backend/_mthreads/utils.py", False, False),
        ("README.md", False, False),
        ("src/flag_gems/ops/conv_transpose2d.py", False, False),
        ("src/flag_gems/ops/conv_transpose2d.py", False, True),
    ],
)
def test_shell_test_selection(tmp_path, path, smoke, derive_fails):
    scripts = tmp_path / "bin"
    scripts.mkdir()
    # Only substitute the test runner: exercise the real shell selection logic.
    for name, content in {
        "python3": (
            '#!/bin/bash\nif [[ "$1" == "-c" ]]; then\n'
            f'  printf "%s\\n" "{scripts}"\n'
            'else\n  [[ "${DERIVE_FAIL:-}" == "1" ]] && exit 1\n'
            "  echo conv_transpose2d\nfi\n"
        ),
        "coverage": (
            '#!/bin/bash\nprintf "%s\\n" "PYTHONPATH=$PYTHONPATH $*" ' '>> "$RUN_LOG"\n'
        ),
        "timeout": '#!/bin/bash\n[[ "$1" == --kill-after=* ]] && shift\nshift\nexec "$@"\n',
    }.items():
        target = scripts / name
        target.write_text(content)
        target.chmod(0o755)
    log = tmp_path / "commands.log"
    result = subprocess.run(
        ["bash", str(ROOT / "tools/test-op.sh"), "ci-selection-test"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(scripts) + os.pathsep + os.environ["PATH"],
            "CHANGED_FILES": path,
            "GITHUB_SHA": "1234567890",
            "RUN_LOG": str(log),
            "DERIVE_FAIL": "1" if derive_fails else "0",
        },
        capture_output=True,
        text=True,
    )
    if derive_fails:
        assert result.returncode == 1
        assert "Cannot derive tests" in result.stdout
        return
    assert result.returncode == 0, result.stdout + result.stderr
    commands = log.read_text() if log.exists() else ""
    assert ("test_enable_api.py::test_enable" in commands) == smoke
    if smoke:
        assert "test_libentry_cached_binding.py" in commands
        assert "test_dynamic_function_without_non_tensor_args" in commands
    if path == "src/flag_gems/ops/conv_transpose2d.py":
        assert "--require-op-marker=conv_transpose2d" in commands
        assert "-p ci_checks.pytest_required_tests" in commands
        assert f"PYTHONPATH={ROOT / 'tools'}" in commands


@pytest.mark.parametrize("quick_cpu_exit", ["success", "failure", "hang"])
def test_quick_cpu_test_reports_failure_without_hanging(tmp_path, quick_cpu_exit):
    scripts = tmp_path / "bin"
    scripts.mkdir()
    coverage = scripts / "coverage"
    coverage.write_text(
        "#!/bin/bash\n"
        'if [[ "$*" == *"--ref=cpu --quick"* ]]; then\n'
        '  case "$QUICK_CPU_EXIT" in\n'
        "    failure) exit 2 ;;\n"
        "    hang) sleep 10 ;;\n"
        "  esac\n"
        "fi\n"
    )
    coverage.chmod(0o755)
    # The script prepends Python's scripts directory to PATH; place the fake
    # coverage in that directory for this test.
    python = scripts / "python3"
    python.write_text(f'#!/bin/bash\nprintf "%s\\n" "{scripts}"\n')
    python.chmod(0o755)

    result = subprocess.run(
        ["bash", str(ROOT / "tools/test-op.sh"), "ci-timeout-test"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(scripts) + os.pathsep + os.environ["PATH"],
            "CHANGED_FILES": "tests/test_layernorm.py",
            "GITHUB_SHA": "1234567890",
            "TEST_BATCH_TIMEOUT": "0.2",
            "QUICK_CPU_EXIT": quick_cpu_exit,
        },
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == (0 if quick_cpu_exit == "success" else 1)
    if quick_cpu_exit == "hang":
        assert (
            "tests/test_layernorm.py (quick-cpu) timed out after 0.2s" in result.stderr
        )
