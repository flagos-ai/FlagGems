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
    "paths,expected_files,expected_markers",
    [
        (
            ["src/flag_gems/ops/take.py"],
            ["src/flag_gems/ops/take.py"],
            ["take_backward"],
        ),
        (
            [
                "tests/test_unbind_copy.py",
                "src/flag_gems/runtime/backend/_ascend/ops/unbind_copy.py",
            ],
            [
                "src/flag_gems/runtime/backend/_ascend/ops/unbind_copy.py",
                "tests/test_unbind_copy.py",
            ],
            [],
        ),
        (["tests/test_take_backward.py"], ["tests/test_take_backward.py"], []),
        (["README.md", "src/flag_gems/runtime/backend/_mthreads/ops/add.py"], [], []),
    ],
)
def test_ascend_pr_routing(paths, expected_files, expected_markers, tmp_path):
    files, markers = ascend_selection(ROOT, paths, tmp_path)
    assert files == expected_files
    assert markers == expected_markers


def ascend_selection(repo, paths, tmp_path):
    output = tmp_path / "github-output"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/ci_checks/derive_changed_operators.py"),
            "--ascend-pr",
            "--base",
            "HEAD",
            "--changed-files",
            " ".join(paths),
        ],
        cwd=repo,
        env={**os.environ, "GITHUB_OUTPUT": str(output), "ASCEND_LABELED": "false"},
        check=True,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return outputs["files"].split(), outputs["markers"].split()


def test_ascend_registration_diff_selects_only_affected_tests(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True)

    git("init", "-q")
    (repo / "conf").mkdir()
    (repo / "conf/operators.yaml").write_text(
        "ops: [{id: take, for: [take]}, {id: take_backward, for: [take]}]\n"
    )
    (repo / "conf/deprecated_operators.yaml").write_text("ops: []\n")
    (repo / "tests").mkdir()
    (repo / "tests/test_take.py").write_text("pytest.mark.take\npytest.mark.sub\n")
    init = repo / "src/flag_gems/__init__.py"
    init.parent.mkdir(parents=True)
    unchanged = '_FULL_CONFIG = (("sub.Tensor", sub),)\n'
    init.write_text(
        unchanged + 'if vendor_name == "amd":\n    _FULL_CONFIG += (("take", take),)\n'
    )
    git("add", ".")
    git(
        "-c",
        "user.name=CI Test",
        "-c",
        "user.email=ci@example.com",
        "commit",
        "-qm",
        "baseline",
    )
    init.write_text(
        unchanged
        + 'if vendor_name == "ascend":\n    _FULL_CONFIG += (("take", take),)\n'
    )

    files, markers = ascend_selection(repo, ["src/flag_gems/__init__.py"], tmp_path)
    assert files == ["src/flag_gems/__init__.py"]
    assert markers == ["take", "take_backward"]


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
            "OPERATOR_MARKERS": (
                "conv_transpose2d take_backward"
                if path == "src/flag_gems/ops/conv_transpose2d.py"
                else ""
            ),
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
        assert commands.count("--require-op-marker=conv_transpose2d") == 1
        assert "--require-op-marker=take_backward" in commands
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


@pytest.mark.parametrize(
    "backend,changed_files,excluded",
    [
        ("ascend-cann900", "__ALL__", True),
        ("nvidia-cuda133", "__ALL__", False),
        ("ascend-cann900", "tests/test_kept.py tests/test_excluded.py", False),
    ],
)
def test_ascend_daily_deselects_failing_cases_only(
    tmp_path, backend, changed_files, excluded
):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_kept.py").touch()
    (tmp_path / "tests/test_excluded.py").touch()
    (tmp_path / "ascend-daily-op-blacklist.txt").write_text(
        "# comment\n\n"
        "tests/test_excluded.py  # whole file\n"
        "tests/test_kept.py::test_unsupported  # individual case\n"
    )
    test_script = tmp_path / "test-op.sh"
    test_script.write_bytes((ROOT / "tools/test-op.sh").read_bytes())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "python3": 'printf "%s\\n" "${0%/*}"\n',
        "coverage": (
            'printf "%s\\n" "$*" >> "$RUN_LOG"\n'
            'if [[ "$1" == html ]]; then mkdir htmlcov; fi\n'
        ),
    }.items():
        script = bin_dir / name
        script.write_text(f"#!/bin/bash\n{body}")
        script.chmod(0o755)
    log = tmp_path / "commands.log"
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "CHANGED_FILES": changed_files,
        "GITHUB_SHA": "1234567890",
        "BACKEND": backend,
        "RUN_LOG": str(log),
    }
    env.pop("BASH_ENV", None)
    env.pop("TOTAL_SHARDS", None)
    env.pop("SHARD_INDEX", None)
    subprocess.run(
        ["bash", str(test_script), "ci-selection-test"],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    commands = log.read_text()
    assert " tests/test_kept.py" in commands
    assert (" tests/test_excluded.py" in commands) != excluded
    selector = "--deselect=tests/test_kept.py::test_unsupported"
    assert (selector in commands) == excluded
