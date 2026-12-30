#!/usr/bin/env python3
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

"""Check paths of registered operator implementations changed by a PR.

Ported from FlagGems-vllm ``tools/ci_checks/check_operator_paths.py``.
Generic operators belong under ``ops/``, ``fused/``, ``experimental_ops/``,
``deprecated/``, or ``modules/``. Backend operators belong under a vendor's
``ops/`` or ``deprecated/`` package (including grouped subpackages such as
``ops/fla/``).

Exit codes:
  0 - all checks pass
  1 - rule violations found
  2 - script internal error
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

import yaml

GENERIC_OPERATOR_ROOTS = (
    Path("src/flag_gems/ops"),
    Path("src/flag_gems/fused"),
    Path("src/flag_gems/experimental_ops"),
    Path("src/flag_gems/deprecated"),
    Path("src/flag_gems/modules"),
)
BACKEND_ROOT = Path("src/flag_gems/runtime/backend")
REGISTRY_FILES = (Path("conf/operators.yaml"), Path("conf/deprecated_operators.yaml"))


def load_operator_ids() -> set[str]:
    operator_ids: set[str] = set()
    for path in REGISTRY_FILES:
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            operator_ids.update(op["id"] for op in data.get("ops", []) if "id" in op)
    return operator_ids


def changed_python_files(base: str, head: str, repo_root: Path) -> list[Path]:
    output = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "-z",
            "--diff-filter=ACMR",
            f"{base}...{head}",
            "--",
            BACKEND_ROOT.as_posix(),
        ],
        cwd=repo_root,
    )
    return [
        Path(path)
        for path in output.decode("utf-8").split("\0")
        if path.endswith(".py") and path
    ]


def declared_functions(source: str, operator_ids: set[str]) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in operator_ids
    }


def valid_operator_path(path: Path) -> bool:
    if any(root in path.parents for root in GENERIC_OPERATOR_ROOTS):
        return True
    try:
        parts = path.relative_to(BACKEND_ROOT).parts
    except ValueError:
        return False
    if len(parts) < 3 or not parts[0].startswith("_"):
        return False
    subdirs = parts[1:-1]
    return any(part in {"ops", "deprecated"} for part in subdirs)


def check_paths(base: str, head: str, repo_root: Path) -> list[str]:
    operator_ids = load_operator_ids()
    violations = []
    for path in changed_python_files(base, head, repo_root):
        if BACKEND_ROOT in path.parents and not valid_operator_path(path):
            source = subprocess.check_output(
                ["git", "show", f"{head}:{path.as_posix()}"], cwd=repo_root
            ).decode("utf-8")
            functions = declared_functions(source, operator_ids)
            if functions:
                names = ", ".join(sorted(functions))
                violations.append(
                    f"{path.as_posix()}: registered operator(s) {names} must live under "
                    "ops/ or deprecated/"
                )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check registered operator source paths"
    )
    parser.add_argument("--base", required=True, help="target branch commit")
    parser.add_argument("--head", required=True, help="PR head commit")
    args = parser.parse_args()

    try:
        violations = check_paths(args.base, args.head, Path.cwd())
    except (subprocess.CalledProcessError, OSError, yaml.YAMLError) as exc:
        print(f"::error::check_operator_paths failed: {exc}", file=sys.stderr)
        return 2

    if violations:
        for violation in violations:
            print(f"::error::{violation}")
        return 1
    print("check_operator_paths: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
