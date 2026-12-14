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

"""Check that operator implementations follow the API logging convention.

Scope: only the function named after an operator ID listed in
conf/operators.yaml or conf/deprecated_operators.yaml is checked. Helpers,
kernels and other public functions are not.

Convention:
  1. Each operator source file must import logging and create a logger:
       import logging
       logger = logging.getLogger(__name__)

  2. The operator function must contain a logger.debug("<PREFIX> <OP_ID>")
     call, where <OP_ID> is the operator ID in uppercase and <PREFIX> is:
       GEMS            for generic ops (src/flag_gems/ops)
       GEMS_<VENDOR>   for files under src/flag_gems/runtime/backend/_<vendor>/ops
                       (e.g. GEMS_NVIDIA, GEMS_ASCEND)
       GEMS_<VENDOR>_<MODEL>
                       for per-model folders _<vendor>/<model>/ops
                       (e.g. GEMS_NVIDIA_HOPPER, GEMS_ENFLAME_GCU300)
     e.g. logger.debug("GEMS ADD") or logger.debug("GEMS_NVIDIA ADD").
     The message may be a string literal, an f-string, a module-level string
     constant, or built with +, % or .format(), as long as its statically
     known beginning is "<PREFIX> <OP_ID>" (e.g. f"GEMS ADD {x.shape}").

With --base/--head, only operator functions touched by the PR (their line
span overlaps an added line) are checked, so legacy operators without logs do
not block unrelated changes. Without --base the whole operator file is checked.

Violations fail the check unless --warn-only is given.

Exit codes:
  0 - all checks pass (or --warn-only)
  1 - violations found
  2 - script internal error
"""

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

OPERATORS_YAML = Path("conf/operators.yaml")
OPS_DIR = Path("src/flag_gems/ops")
BACKEND_DIR = Path("src/flag_gems/runtime/backend")


def load_operators_yaml() -> dict[str, dict]:
    """Load active and deprecated metadata, keyed by operator ID."""
    operators = {}
    for path in (Path(OPERATORS_YAML), Path("conf/deprecated_operators.yaml")):
        if not path.exists():
            print(f"::error::Cannot find {path}", file=sys.stderr)
            sys.exit(2)
        with open(path) as f:
            data = yaml.safe_load(f)
        for op in data.get("ops", []):
            if "id" in op:
                if op["id"] in operators:
                    print(
                        f"::error::Duplicate operator ID: {op['id']}", file=sys.stderr
                    )
                    sys.exit(2)
                operators[op["id"]] = op
    return operators


def iter_ops_dirs() -> list[Path]:
    """Collect every "ops" directory to search: the generic one plus every
    vendor backend's, including vendors that split further into per-model
    subfolders (e.g. ``_enflame/gcu300``, ``_nvidia/hopper``).

    Each vendor's own ``ops/`` directory, if present, plus each of its
    immediate subdirectories' ``ops/`` directory (if any) is included, so a
    vendor can have either a flat layout or a model-specific one without this
    script needing to know its name.
    """
    ops_dirs = [OPS_DIR]

    if not BACKEND_DIR.is_dir():
        return ops_dirs

    for vendor_dir in sorted(BACKEND_DIR.iterdir()):
        if not vendor_dir.is_dir() or not vendor_dir.name.startswith("_"):
            continue

        direct = vendor_dir / "ops"
        if direct.is_dir():
            ops_dirs.append(direct)

        for model_dir in sorted(vendor_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            nested = model_dir / "ops"
            if nested.is_dir():
                ops_dirs.append(nested)

    return ops_dirs


def find_op_sources(op_id: str, ops_dirs: list[Path]) -> list[Path]:
    """Find every source file implementing an operator.

    Looks in the generic ops directory plus every vendor (and per-model)
    backend ops directory collected by ``iter_ops_dirs``, since a vendor may
    override an operator for one or more of its models.
    """
    names = [op_id]
    # Some ops use different file names, e.g. abs_ might be in abs.py
    if op_id.endswith("_"):
        names.append(op_id[:-1])

    sources = []
    for ops_dir in ops_dirs:
        for name in names:
            candidate = ops_dir / f"{name}.py"
            if candidate.exists():
                sources.append(candidate)
    return sources


def check_logging_setup(tree: ast.Module) -> bool:
    """Check if the file has proper logging setup."""
    has_import = False
    has_logger = False

    for node in ast.walk(tree):
        # Check: import logging
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "logging":
                    has_import = True
        # Check: logger = logging.getLogger(__name__)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "logger":
                    has_logger = True

    return has_import and has_logger


def _has_skip_decorator(node: ast.FunctionDef, skip_names: set[str]) -> bool:
    """Check if a function has any decorator that marks it as a kernel/helper."""
    for dec in node.decorator_list:
        # @triton.jit or @pointwise_dynamic
        if isinstance(dec, ast.Attribute):
            if dec.attr in skip_names:
                return True
            # e.g., triton.jit -> check "jit"
        if isinstance(dec, ast.Name):
            if dec.id in skip_names:
                return True
        # @decorator(...) call form
        if isinstance(dec, ast.Call):
            func = dec.func
            if isinstance(func, ast.Attribute) and func.attr in skip_names:
                return True
            if isinstance(func, ast.Name) and func.id in skip_names:
                return True
    return False


def added_lines(path: Path, base: str, head: str | None) -> set[int]:
    """Line numbers added relative to base; head=None compares with the working tree."""
    rev = f"{base}...{head}" if head else base
    out = subprocess.run(
        ["git", "diff", "-U0", "--no-color", rev, "--", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, count = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def op_functions(
    tree: ast.Module, op_id: str, only_lines: set[int] | None = None
) -> list[ast.FunctionDef]:
    """Top-level functions that implement the operator ``op_id``.

    Only the function named exactly after the operator ID is returned;
    helpers and kernels are not subject to the logging rule. If only_lines
    is given, functions whose span has no line in it are skipped.
    """
    # Decorator names that indicate Triton kernels / internal helpers
    SKIP_DECORATORS = {"triton.jit", "pointwise_dynamic", "jit", "autotune"}

    nodes = []
    for node in ast.iter_child_nodes(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != op_id:
            continue
        # Skip Triton kernels and decorated kernel functions
        if _has_skip_decorator(node, SKIP_DECORATORS):
            continue
        # Skip functions the PR did not touch
        if only_lines is not None and only_lines.isdisjoint(
            range(node.lineno, (node.end_lineno or node.lineno) + 1)
        ):
            continue
        nodes.append(node)
    return nodes


def expected_log_prefix(path: Path) -> str:
    """Log prefix required for an operator source file.

    Generic ops use ``GEMS``. Files under ``runtime/backend/_<vendor>/ops/``
    use ``GEMS_<VENDOR>`` (e.g. ``GEMS_NVIDIA``); files under
    ``runtime/backend/_<vendor>/<model>/ops/`` also carry the model, e.g.
    ``GEMS_NVIDIA_HOPPER``.
    """
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if (
            part == "backend"
            and i > 0
            and parts[i - 1] == "runtime"
            and i + 1 < len(parts) - 1
            and parts[i + 1].startswith("_")
        ):
            prefix = f"GEMS_{parts[i + 1].lstrip('_').upper()}"
            model_start = i + 2
            rest = parts[model_start:-1]
            if len(rest) >= 2 and rest[1] == "ops":
                prefix += f"_{rest[0].upper()}"
            return prefix
    return "GEMS"


def module_str_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level ``NAME = "literal"`` assignments, used to resolve names."""
    consts = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            consts[node.targets[0].id] = node.value.value
    return consts


def static_head(node: ast.expr, consts: dict[str, str]) -> tuple[str, bool] | None:
    """Statically known leading text of a log message.

    Returns ``(text, complete)``: ``text`` is the literal prefix of the message
    and ``complete`` is True when the whole message is known. Returns None if
    nothing can be determined. Handles string literals, f-strings, module-level
    string constants, ``+`` concatenation, ``%`` formatting and ``.format()``.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id], True
    if isinstance(node, ast.JoinedStr):
        text = ""
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                text += part.value
            else:
                return text, False
        return text, True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = static_head(node.left, consts)
        if left is None or not left[1]:
            return left
        right = static_head(node.right, consts)
        if right is None:
            return left[0], False
        return left[0] + right[0], right[1]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        left = static_head(node.left, consts)
        if left is None:
            return None
        return left[0].split("%", 1)[0], False
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        base = static_head(node.func.value, consts)
        if base is None:
            return None
        return base[0].split("{", 1)[0], False
    return None


def message_matches(head: tuple[str, bool], prefix: str, op_name: str) -> bool:
    """True if the message starts with ``<prefix> <op_name>``.

    ``<op_name>`` must end at a non-identifier character (space, comma, colon,
    ...), so ``ADD_FORWARD`` does not match ``ADD``. For a partially known
    message that end must lie inside the known text, so ``f"GEMS ADD{x}"``
    does not match ``ADD``.
    """
    text, complete = head
    m = re.match(rf"{re.escape(prefix)}\s+{re.escape(op_name)}(?![A-Za-z0-9_])", text)
    return bool(m) and (complete or m.end() < len(text))


def _has_expected_log(
    node: ast.FunctionDef, expected: str, consts: dict[str, str]
) -> bool:
    """True if node has logger.debug("<prefix> <OP_ID>...") with a static head."""
    prefix, op_name = expected.split(" ", 1)
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "debug"
            and isinstance(func.value, ast.Name)
            and func.value.id == "logger"
            and child.args
        ):
            continue
        head = static_head(child.args[0], consts)
        if head is not None and message_matches(head, prefix, op_name):
            return True
    return False


def check_debug_calls(
    nodes: list[ast.FunctionDef], op_id: str, prefix: str, consts: dict[str, str]
) -> list[str]:
    """Check that each operator function has logger.debug("<prefix> <OP_ID>").

    Returns list of violation messages.
    """
    expected = f"{prefix} {op_id.upper()}"
    return [
        f"Function '{node.name}' at line {node.lineno} "
        f'missing logger.debug("{expected}") call'
        for node in nodes
        if not _has_expected_log(node, expected, consts)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Check operator API logging convention"
    )
    parser.add_argument(
        "--operators",
        help="JSON list of operator IDs to check (incremental mode)",
        default="",
    )
    parser.add_argument(
        "--base",
        help="only check functions touched between this git ref and --head",
    )
    parser.add_argument(
        "--head", help="head ref for --base (default: the working tree)"
    )
    parser.add_argument(
        "--warn-only", action="store_true", help="report violations but exit 0"
    )
    args = parser.parse_args()

    if not args.operators:
        print("No operators specified. Use --operators with a JSON list.")
        sys.exit(0)

    try:
        op_ids = json.loads(args.operators)
    except json.JSONDecodeError:
        op_ids = [op.strip() for op in args.operators.split(",") if op.strip()]

    if not op_ids:
        print("No operators to check.")
        sys.exit(0)

    all_operators = load_operators_yaml()
    ops_to_check = [op_id for op_id in op_ids if op_id in all_operators]

    if not ops_to_check:
        print("None of the specified operators found in registry.")
        sys.exit(0)

    print(f"Checking API logging for {len(ops_to_check)} operator(s)...")
    all_violations = []
    ops_dirs = iter_ops_dirs()

    for op_id in sorted(ops_to_check):
        source_files = find_op_sources(op_id, ops_dirs)
        if not source_files:
            # Not all operators have a direct source file (backend-specific, etc.)
            continue

        for source_file in source_files:
            try:
                source = source_file.read_text()
                tree = ast.parse(source)
            except (SyntaxError, UnicodeDecodeError):
                continue

            only = None
            if args.base:
                only = added_lines(source_file, args.base, args.head)
                if not only:
                    continue

            # Only the function named after the operator ID must log
            nodes = op_functions(tree, op_id, only)
            if not nodes:
                continue

            # Check logging setup
            if not check_logging_setup(tree):
                all_violations.append(
                    f"{source_file}: operator '{op_id}' missing logging setup "
                    f"(import logging + logger = logging.getLogger(__name__))"
                )
                continue

            # Check debug call in the operator function
            fn_warnings = check_debug_calls(
                nodes,
                op_id,
                expected_log_prefix(source_file),
                module_str_constants(tree),
            )
            for w in fn_warnings:
                all_violations.append(f"{source_file}: {w}")

    if all_violations:
        level = "warning" if args.warn_only else "error"
        print(f"\n❌ Found {len(all_violations)} violation(s):\n")
        for v in all_violations:
            print(f"::{level}::{v}")
            print(f"  • {v}")
        sys.exit(0 if args.warn_only else 1)
    else:
        print("✅ All operators follow the API logging convention.")
        sys.exit(0)


if __name__ == "__main__":
    main()
