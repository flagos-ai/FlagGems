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

"""Check that tests and benchmarks do not import from flag_gems submodules.

Rule: tests and benchmarks must not import anything from ``flag_gems.ops``,
``flag_gems.fused`` or ``flag_gems.deprecated`` or their submodules. A name
that is an operator surfaces on ``flag_gems.<name>``, where a backend may
override it, and importing it from the submodule silently bypasses the
override. Internal helpers must not be reached into either.

Use ``flag_gems.<name>`` at call time. Names that are not exported yet are
listed in tools/ci_checks/direct_imports_allowlist.txt (``<file>::<name>``);
the check fails on imports that are not listed and on stale entries.
A deliberate wiring test can opt out with ``# noqa: flag_gems_dispatch`` on any
line of the import.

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
ALLOWLIST = Path(__file__).with_name("direct_imports_allowlist.txt")
PACKAGES = ("ops", "fused", "deprecated")
MODULE_RE = re.compile(r"flag_gems\.(%s)(\.|$)" % "|".join(PACKAGES))
NOQA_RE = re.compile(r"#\s*noqa:.*flag_gems_dispatch", re.IGNORECASE)


def _scan_file(path: Path) -> list:
    """Return list of (line_no, name, source_line) violations in *path*."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"::warning::Cannot read {path}: {exc}", file=sys.stderr)
        return []
    if "flag_gems" not in source:
        return []
    try:
        tree = ast.parse(source, str(path))
    except SyntaxError as exc:
        print(f"::warning::Cannot parse {path}: {exc}", file=sys.stderr)
        return []

    lines = source.splitlines()
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and MODULE_RE.match(module):
                names = [alias.name for alias in node.names]
            elif node.level == 0 and module == "flag_gems":
                # ``from flag_gems import ops`` reaches the same submodules.
                names = [a.name for a in node.names if a.name in PACKAGES]
            else:
                continue
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if MODULE_RE.match(a.name)]
        else:
            continue
        span = lines[node.lineno - 1 : node.end_lineno]
        if any(NOQA_RE.search(line) for line in span):
            continue
        for name in names:
            violations.append((node.lineno, name, lines[node.lineno - 1]))
    return violations


def _read_allowlist() -> set:
    if not ALLOWLIST.exists():
        return set()
    return {
        line.strip()
        for line in ALLOWLIST.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check tests/benchmarks for imports from flag_gems submodules."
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
        "--write-allowlist",
        action="store_true",
        help="rewrite the allowlist with the current violations",
    )
    args = parser.parse_args()

    scan_dirs = [Path(args.tests_dir)]
    if args.benchmark_dir is not None:
        scan_dirs.append(Path(args.benchmark_dir))
    found: dict[str, tuple[Path, int, str, str]] = {}

    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.py")):
            for lineno, name, src_line in _scan_file(path):
                found.setdefault(
                    f"{path.as_posix()}::{name}", (path, lineno, name, src_line)
                )

    if args.write_allowlist:
        header = (
            "# Imports from flag_gems.ops / fused / deprecated submodules that tests and\n"
            "# benchmarks still need. Format: <file>::<name>.\n"
            "# Export the name through flag_gems and delete the line; do not add new ones.\n"
        )
        ALLOWLIST.write_text(header + "".join(f"{k}\n" for k in sorted(found)))
        print(f"Wrote {len(found)} entries to {ALLOWLIST}")
        return 0

    allowed = _read_allowlist()
    new = [found[k] for k in sorted(found) if k not in allowed]
    stale = sorted(k for k in allowed if k not in found)

    for path, lineno, name, src_line in new:
        print(
            f"::error file={path.as_posix()},line={lineno}::'{name}' is imported from "
            "a flag_gems submodule, use flag_gems.<name> instead",
            file=sys.stderr,
        )
        print(f"    {src_line.strip()}", file=sys.stderr)
    for key in stale:
        print(
            f"::error::stale entry, delete it from {ALLOWLIST.name}: {key}",
            file=sys.stderr,
        )
    if new or stale:
        print(
            f"\n{len(new)} violation(s), {len(stale)} stale allowlist entry(ies).\n"
            "Tests must reference operators via flag_gems.<name>; this bypasses\n"
            "backend overrides otherwise.",
            file=sys.stderr,
        )
        return 1
    print(f"check_direct_ops_imports: OK ({len(allowed)} allowlisted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
