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

"""Check that operator YAML declarations and exported symbols agree.

conf/operators.yaml and conf/deprecated_operators.yaml are the operator API of
the repository. conf/unrecognized_operators.yaml lists exports that are not
registered there yet; they are accepted, but each should be moved over.

Every name listed in ``__all__`` of the operator packages (ops, fused,
deprecated and the backend ops/ and deprecated/ packages) must be an ``id`` in
one of these files. The top-level ``flag_gems`` package may additionally export
the public helpers in PUBLIC_API.

Every id in conf/operators.yaml must also appear by its exact name in one of
those export lists. conf/operators_without_exports.yaml tracks the existing
exceptions. With --base, the check examines all missing IDs outside that list
and still reports listed IDs when the PR changes their metadata, touches their
operators, or removes their last export.

Exit codes:
  0 - all checks pass
  1 - rule violations found
  2 - script internal error
"""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

import yaml

SAFE_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
SRC = Path("src/flag_gems")
OPERATORS_YAML = Path("conf/operators.yaml")
DEPRECATED_YAML = Path("conf/deprecated_operators.yaml")
MISSING_EXPORTS_YAML = Path("conf/operators_without_exports.yaml")
# Exported names that are not registered in the two files above yet. They count as
# declared, but must not repeat an id of the registered files.
UNRECOGNIZED_YAML = Path("conf/unrecognized_operators.yaml")

MAIN_INIT = SRC / "__init__.py"
GENERIC_INITS = [
    MAIN_INIT,
    SRC / "ops" / "__init__.py",
    SRC / "fused" / "__init__.py",
    SRC / "deprecated" / "__init__.py",
]
BACKEND_ROOT = SRC / "runtime" / "backend"

# ``__all__ = ["*"]`` in a backend package means "everything in the module".
WILDCARD = "*"

# Public, non-operator API that flag_gems itself is allowed to export.
PUBLIC_API = {
    "all_registered_keys",
    "all_registered_ops",
    "enable",
    "flagtune",
    "only_enable",
    "use_gems",
}


def read_operators(source: str) -> dict[str, dict]:
    data = yaml.load(source, Loader=SAFE_YAML_LOADER) or {}
    return {op["id"]: op for op in data.get("ops", []) if "id" in op}


def _read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(read_operators(path.read_text()))


def read_missing_export_ids() -> set[str]:
    ids = yaml.load(MISSING_EXPORTS_YAML.read_text(), Loader=SAFE_YAML_LOADER)
    if not isinstance(ids, list) or not all(isinstance(op_id, str) for op_id in ids):
        raise ValueError(f"{MISSING_EXPORTS_YAML} must contain a list of IDs")
    unique_ids = set(ids)
    if len(unique_ids) != len(ids):
        raise ValueError(f"{MISSING_EXPORTS_YAML} contains duplicate IDs")
    return unique_ids


def is_operator_init(path: Path) -> bool:
    return path in GENERIC_INITS or (
        path.is_relative_to(BACKEND_ROOT)
        and path.parent.name in ("ops", "deprecated")
        and path.name == "__init__.py"
    )


def collect_inits() -> list[Path]:
    """Generic operator packages plus every backend ops/ and deprecated/ package.

    Backend packages that are not operator namespaces (utils/, fla/, kernels)
    are not checked.
    """
    inits = [p for p in GENERIC_INITS if p.exists()]
    inits += sorted(
        path for path in BACKEND_ROOT.rglob("__init__.py") if is_operator_init(path)
    )
    return inits


def _str_elements(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple)):
        return [
            e.value
            for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
    return []


def read_all(source: str) -> list[tuple[str, int]]:
    """Return (name, line) for every literal name added to ``__all__``.

    Handles ``__all__ = [...]``, ``__all__ += [...]``, ``__all__.extend([...])``
    and ``__all__.append("x")``, including inside ``if``/``try`` blocks.
    """
    names: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(source)):
        values: list[str] = []
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            values = _str_elements(node.value)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            values = _str_elements(node.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "__all__"
            and node.args
        ):
            arg = node.args[0]
            if node.func.attr == "extend":
                values = _str_elements(arg)
            elif node.func.attr == "append" and isinstance(arg, ast.Constant):
                values = [arg.value] if isinstance(arg.value, str) else []
        names += [(v, node.lineno) for v in values]
    return names


def find_violations(
    exports: dict[Path, list[tuple[str, int]]], ids: set[str]
) -> list[tuple[Path, str, int]]:
    violations = []
    for init, names in exports.items():
        allowed = ids | {WILDCARD}
        if init == MAIN_INIT:
            allowed |= PUBLIC_API
        for name, line in names:
            if name not in allowed:
                violations.append((init, name, line))
    return violations


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, check=True, text=True
    ).stdout


def find_changed_missing_exports(
    operators: dict[str, dict],
    missing: set[str],
    base: str,
    changed_ids: set[str],
) -> set[str]:
    if not missing:
        return set()

    base_operators = read_operators(git("show", f"{base}:{OPERATORS_YAML}"))
    base_exports = set()
    # A name missing in the current checkout could only have been exported
    # in the base by an initializer that changed or was deleted.
    changed_paths = git(
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-filter=DMT",
        base,
        "--",
        str(SRC),
    )
    for name in changed_paths.split("\0"):
        path = Path(name)
        if is_operator_init(path):
            base_exports.update(
                symbol for symbol, _ in read_all(git("show", f"{base}:{path}"))
            )
    return {
        op_id
        for op_id in missing
        if op_id in changed_ids
        or op_id in base_exports
        or operators[op_id] != base_operators.get(op_id)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="PR base commit for comparing missing exports")
    parser.add_argument(
        "--operators", default="[]", help="JSON list of changed operator IDs"
    )
    args = parser.parse_args()
    try:
        changed_ids = json.loads(args.operators)
    except json.JSONDecodeError as e:
        parser.error(f"invalid --operators JSON: {e}")
    if not isinstance(changed_ids, list) or not all(
        isinstance(op_id, str) for op_id in changed_ids
    ):
        parser.error("--operators must be a JSON list of operator IDs")

    try:
        operators = read_operators(OPERATORS_YAML.read_text())
        registered = operators.keys() | _read_ids(DEPRECATED_YAML)
        unrecognized = _read_ids(UNRECOGNIZED_YAML)
        exports = {init: read_all(init.read_text()) for init in collect_inits()}
        violations = find_violations(exports, registered | unrecognized)
        exported_names = {name for names in exports.values() for name, _ in names}
        missing = operators.keys() - exported_names
        known_missing = read_missing_export_ids()
        stale = known_missing - missing
        if args.base:
            missing = (missing - known_missing) | find_changed_missing_exports(
                operators, missing & known_missing, args.base, set(changed_ids)
            )
    except subprocess.CalledProcessError as e:
        print(
            f"::error::check_exported_symbols failed: {e.stderr.strip()}",
            file=sys.stderr,
        )
        return 2
    except (OSError, yaml.YAMLError, SyntaxError, KeyError, ValueError) as e:
        print(f"::error::check_exported_symbols failed: {e}", file=sys.stderr)
        return 2

    duplicates = sorted(unrecognized & registered)
    for name in duplicates:
        print(
            f"::error file={UNRECOGNIZED_YAML.as_posix()}::'{name}' is already "
            "registered in conf/operators.yaml or conf/deprecated_operators.yaml, "
            "delete it from the unrecognized list"
        )
    for init, name, line in violations:
        print(
            f"::error file={init.as_posix()},line={line}::'{name}' is exported in "
            "__all__ but is not an id in conf/operators.yaml, "
            "conf/deprecated_operators.yaml or conf/unrecognized_operators.yaml"
        )
    for op_id in sorted(missing):
        print(
            f"::error file={OPERATORS_YAML.as_posix()}::Operator id '{op_id}' "
            "has no same-named __all__ export under src/flag_gems"
        )
    for op_id in sorted(stale):
        print(
            f"::error file={MISSING_EXPORTS_YAML.as_posix()}::Remove '{op_id}' "
            f"from {MISSING_EXPORTS_YAML}; it is no longer an active ID missing an export"
        )
    if duplicates or violations or missing or stale:
        print(
            f"\n{len(duplicates)} duplicate id(s), {len(violations)} undeclared export(s), "
            f"{len(missing)} operator id(s) without an export, "
            f"{len(stale)} stale missing-export id(s)."
        )
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
