import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_exported_symbols.py"
INVENTORY = (
    "ops:\n- id: configured_export\n- id: legacy_missing\n  for: [_legacy_missing]\n"
)
MISSING_EXPORTS = "conf/operators_without_exports.yaml"


@pytest.fixture
def repo(tmp_path):
    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "operators.yaml").write_text(INVENTORY)
    (conf / "unrecognized_operators.yaml").write_text("ops:\n- id: _legacy_missing\n")
    (tmp_path / MISSING_EXPORTS).write_text("- legacy_missing\n")
    generic = tmp_path / "src/flag_gems/ops"
    generic.mkdir(parents=True)
    (generic / "__init__.py").write_text('__all__ = ["_legacy_missing"]\n')
    backend = tmp_path / "src/flag_gems/runtime/backend/_vendor/model/ops"
    backend.mkdir(parents=True)
    init = backend / "__init__.py"
    init.write_text('__all__ = ["configured_export"]\n')
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Base exports",
        ],
        cwd=tmp_path,
        check=True,
    )
    return tmp_path, init


def run_check(root, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=root, capture_output=True, text=True
    )


def test_full_audit_requires_exact_id(repo):
    root, _ = repo
    result = run_check(root)
    assert result.returncode == 1
    assert (
        "Operator id 'legacy_missing' has no same-named __all__ export" in result.stdout
    )
    assert "Operator id 'configured_export'" not in result.stdout
    assert "0 undeclared export(s)" in result.stdout


def test_pr_checks_selected_operator_with_existing_missing_export(repo):
    root, _ = repo
    assert run_check(root, "--base", "HEAD").returncode == 0
    result = run_check(root, "--base", "HEAD", "--operators", '["legacy_missing"]')
    assert result.returncode == 1
    assert (
        "Operator id 'legacy_missing' has no same-named __all__ export" in result.stdout
    )


def test_pr_checks_new_and_modified_metadata(repo):
    root, init = repo
    (root / "conf/operators.yaml").write_text(
        INVENTORY + "  description: Updated description\n- id: new_operator\n"
    )
    init.write_text('__all__ = ["configured_export", "new_operator"]\n')
    result = run_check(root, "--base", "HEAD")
    assert result.returncode == 1
    assert (
        "Operator id 'legacy_missing' has no same-named __all__ export" in result.stdout
    )
    assert "Operator id 'new_operator'" not in result.stdout

    init.write_text('__all__ = ["configured_export"]\n')
    (root / MISSING_EXPORTS).write_text("- legacy_missing\n- new_operator\n")
    result = run_check(root, "--base", "HEAD")
    assert result.returncode == 1
    assert (
        "Operator id 'new_operator' has no same-named __all__ export" in result.stdout
    )


def test_pr_checks_removal_of_last_export(repo):
    root, init = repo
    init.unlink()
    result = run_check(root, "--base", "HEAD")
    assert result.returncode == 1
    assert (
        "Operator id 'configured_export' has no same-named __all__ export"
        in result.stdout
    )
    assert "Operator id 'legacy_missing'" not in result.stdout

    (root / "src/flag_gems/ops/__init__.py").write_text(
        '__all__ = ["_legacy_missing", "configured_export"]\n'
    )
    assert run_check(root, "--base", "HEAD").returncode == 0


def test_pr_checks_list_of_existing_missing_exports(repo):
    root, init = repo
    (root / MISSING_EXPORTS).write_text("[]\n")
    result = run_check(root, "--base", "HEAD")
    assert result.returncode == 1
    assert (
        "Operator id 'legacy_missing' has no same-named __all__ export" in result.stdout
    )

    init.write_text('__all__ = ["configured_export", "legacy_missing"]\n')
    (root / MISSING_EXPORTS).write_text("- legacy_missing\n")
    result = run_check(root, "--base", "HEAD")
    assert result.returncode == 1
    assert (
        "Remove 'legacy_missing' from conf/operators_without_exports.yaml"
        in result.stdout
    )

    (root / MISSING_EXPORTS).write_text("[]\n")
    assert run_check(root, "--base", "HEAD").returncode == 0
