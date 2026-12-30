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

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_operator_paths.py"
sys.path.insert(0, str(SCRIPT.parent))

from check_operator_paths import declared_functions, valid_operator_path  # noqa: E402


@pytest.mark.parametrize(
    "path",
    [
        Path("src/flag_gems/ops/add.py"),
        Path("src/flag_gems/fused/rms_norm.py"),
        Path("src/flag_gems/experimental_ops/foo.py"),
        Path("src/flag_gems/deprecated/bar.py"),
        Path("src/flag_gems/modules/rotary.py"),
        Path("src/flag_gems/runtime/backend/_nvidia/ops/add.py"),
        Path("src/flag_gems/runtime/backend/_nvidia/hopper/ops/mm.py"),
        Path("src/flag_gems/runtime/backend/_ascend/ops/fla/chunk.py"),
        Path("src/flag_gems/runtime/backend/_ascend/deprecated/old_op.py"),
    ],
)
def test_accepts_valid_operator_paths(path):
    assert valid_operator_path(path)


@pytest.mark.parametrize(
    "path",
    [
        Path("src/flag_gems/runtime/backend/_ascend/fla/chunk.py"),
        Path("src/flag_gems/runtime/backend/_nvidia/hopper/grouped_topk.py"),
        Path("src/flag_gems/runtime/backend/_metax/int_mm.py"),
        Path("src/flag_gems/runtime/backend/_evas/utils/pointwise_dynamic.py"),
    ],
)
def test_rejects_invalid_backend_paths(path):
    assert not valid_operator_path(path)


def test_only_registered_top_level_functions_are_operator_entries():
    source = (
        "def chunk_kda():\n    pass\n\n"
        "def helper():\n    pass\n\n"
        "class Foo:\n    def other_op(self):\n        pass\n"
    )
    assert declared_functions(source, {"chunk_kda", "other_op"}) == {"chunk_kda"}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _commit(cwd: Path, message: str) -> str:
    _git(cwd, "add", ".")
    _git(
        cwd,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        message,
    )
    return _git(cwd, "rev-parse", "HEAD")


def test_cli_flags_only_changed_backend_files_outside_ops(tmp_path):
    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "operators.yaml").write_text(
        "ops:\n- id: my_op\n- id: legacy_op\n", encoding="utf-8"
    )
    legacy = tmp_path / "src/flag_gems/runtime/backend/_ascend/fla/legacy.py"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("def legacy_op():\n    pass\n", encoding="utf-8")

    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "core.autocrlf", "false")
    base = _commit(tmp_path, "base")

    bad = tmp_path / "src/flag_gems/runtime/backend/_metax/bad_op.py"
    bad.parent.mkdir(parents=True)
    bad.write_text("def my_op():\n    pass\n", encoding="utf-8")
    good = tmp_path / "src/flag_gems/runtime/backend/_metax/ops/my_op.py"
    good.parent.mkdir(parents=True)
    good.write_text("def my_op():\n    pass\n", encoding="utf-8")
    head = _commit(tmp_path, "pr")

    res = subprocess.run(
        [sys.executable, str(SCRIPT), "--base", base, "--head", head],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 1
    assert "bad_op.py: registered operator(s) my_op" in res.stdout
    assert "legacy.py" not in res.stdout
    assert "ops/my_op.py" not in res.stdout
