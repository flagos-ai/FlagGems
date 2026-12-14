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

"""Check that tests and benchmarks do not import operators directly from
flag_gems submodules.

Rule: a name in ``__all__`` of ``flag_gems.ops``, ``flag_gems.fused`` or
``flag_gems.deprecated`` is an operator. It surfaces on ``flag_gems.<name>``,
where a backend may override it. Importing it with
``from flag_gems.ops[.<submod>] import <name>`` (also ``fused``, ``deprecated``,
with or without ``as``, on one line or several) binds the *generic*
implementation and silently bypasses the backend override.

Tests must reference such names via ``flag_gems.<name>``. Helpers that are not
exported (reference implementations, classes, constants) may be imported from
their module. A deliberate wiring test can opt out with
``# noqa: flag_gems_dispatch`` on any line of the import.

Exit codes:
  0 - all checks pass
  1 - violations found
  2 - script internal error
"""

import argparse
import ast
import re
import sys
from pathlib import Path

TESTS_DIR = Path("tests")
SRC = Path("src/flag_gems")
OPERATOR_PACKAGES = ("ops", "fused", "deprecated")
SUBMODULE_RE = re.compile(r"flag_gems\.(ops|fused|deprecated)(\.|$)")
NOQA_RE = re.compile(r"#\s*noqa:.*flag_gems_dispatch", re.IGNORECASE)


def _load_all(init: Path) -> set:
    """Return the string entries of ``__all__`` in *init*."""
    if not init.exists():
        print(f"::error::Cannot find {init}", file=sys.stderr)
        sys.exit(2)
    names: set = set()
    for node in ast.walk(ast.parse(init.read_text(encoding="utf-8"), str(init))):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                names |= {
                    e.value
                    for e in node.value.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)
                }
    return names


def _scan_file(path: Path, operators: set) -> list:
    """Return list of (line_no, name, source_line) violations in *path*."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"::warning::Cannot read {path}: {exc}", file=sys.stderr)
        return []
    if "flag_gems." not in source:
        return []
    try:
        tree = ast.parse(source, str(path))
    except SyntaxError as exc:
        print(f"::warning::Cannot parse {path}: {exc}", file=sys.stderr)
        return []

    lines = source.splitlines()
    violations = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module
            and SUBMODULE_RE.match(node.module)
        ):
            continue
        span = lines[node.lineno - 1 : node.end_lineno]
        if any(NOQA_RE.search(line) for line in span):
            continue
        for alias in node.names:
            if alias.name in operators:
                violations.append((node.lineno, alias.name, lines[node.lineno - 1]))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check tests/benchmarks for direct imports of operators."
    )
    parser.add_argument(
        "--tests-dir",
        default=str(TESTS_DIR),
        help="Root directory of test files (default: tests/)",
    )
    parser.add_argument(
        "--benchmark-dir",
        default=None,
        help="Optional benchmark directory to also scan (not scanned by default).",
    )
    parser.add_argument(
        "--src-dir",
        default=str(SRC),
        help="Path to the flag_gems package (default: src/flag_gems)",
    )
    args = parser.parse_args()

    operators: set = set()
    for pkg in OPERATOR_PACKAGES:
        operators |= _load_all(Path(args.src_dir) / pkg / "__init__.py")
    if not operators:
        print("::warning::operator __all__ is empty; skipping check.", file=sys.stderr)
        return 0

    scan_dirs = [Path(args.tests_dir)]
    if args.benchmark_dir is not None:
        scan_dirs.append(Path(args.benchmark_dir))
    all_violations: list[tuple[Path, int, str, str]] = []

    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.py")):
            for lineno, name, src_line in _scan_file(path, operators):
                all_violations.append((path, lineno, name, src_line))

    if not all_violations:
        print("check_direct_ops_imports: OK")
        return 0

    print(
        "FAIL: The following test/benchmark files import operators directly from\n"
        "      flag_gems submodules. This bypasses backend overrides.\n"
        "      Use ``flag_gems.<name>`` at call time instead.\n",
        file=sys.stderr,
    )
    for path, lineno, name, src_line in all_violations:
        print(
            f"  {path}:{lineno}: '{name}' is an operator - use flag_gems.{name}",
            file=sys.stderr,
        )
        print(f"    {src_line.strip()}", file=sys.stderr)
    print(
        f"\n{len(all_violations)} violation(s) in "
        f"{len(set(p for p, *_ in all_violations))} file(s).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
