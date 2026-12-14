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

"""Check that exported symbols are declared in the operator yaml files.

conf/operators.yaml and conf/deprecated_operators.yaml are the operator API of
the repository. conf/unrecognized_operators.yaml lists exports that are not
registered there yet; they are accepted, but each should be moved over.

Every name listed in ``__all__`` of the operator packages (ops, fused,
deprecated and the backend ops/ and deprecated/ packages) must be an ``id`` in
one of these files. The top-level ``flag_gems`` package may additionally export
the public helpers in PUBLIC_API.

Fix a violation by adding the operator to the yaml, or by not exporting the
symbol (import it from its submodule where it is needed).

Exit codes:
  0 - all checks pass
  1 - rule violations found
  2 - script internal error
"""

import ast
import sys
from pathlib import Path

import yaml

SRC = Path("src/flag_gems")
YAML_FILES = [Path("conf/operators.yaml"), Path("conf/deprecated_operators.yaml")]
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


def _read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = yaml.safe_load(path.read_text()) or {}
    return {op["id"] for op in data.get("ops", []) if "id" in op}


def load_yaml_ids() -> set[str]:
    """Ids of the registered operator yaml files and of the unrecognized list."""
    ids = set()
    for path in YAML_FILES:
        ids |= _read_ids(path)
    return ids | _read_ids(UNRECOGNIZED_YAML)


def find_duplicate_unrecognized() -> set[str]:
    registered = set()
    for path in YAML_FILES:
        registered |= _read_ids(path)
    return _read_ids(UNRECOGNIZED_YAML) & registered


def collect_inits() -> list[Path]:
    """Generic operator packages plus every backend ops/ and deprecated/ package.

    Backend packages that are not operator namespaces (utils/, fla/, kernels)
    are not checked.
    """
    inits = [p for p in GENERIC_INITS if p.exists()]
    if BACKEND_ROOT.exists():
        for pkg in ("ops", "deprecated"):
            inits += sorted(BACKEND_ROOT.glob(f"**/{pkg}/__init__.py"))
    return inits


def _str_elements(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple)):
        return [
            e.value
            for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
    return []


def read_all(path: Path) -> list[tuple[str, int]]:
    """Return (name, line) for every literal name added to ``__all__``.

    Handles ``__all__ = [...]``, ``__all__ += [...]``, ``__all__.extend([...])``
    and ``__all__.append("x")``, including inside ``if``/``try`` blocks.
    """
    names: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(path.read_text())):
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


def find_violations(ids: set[str]) -> list[tuple[Path, str, int]]:
    violations = []
    for init in collect_inits():
        allowed = ids | {WILDCARD}
        if init == MAIN_INIT:
            allowed |= PUBLIC_API
        for name, line in read_all(init):
            if name not in allowed:
                violations.append((init, name, line))
    return violations


def main() -> int:
    try:
        violations = find_violations(load_yaml_ids())
    except (OSError, yaml.YAMLError, SyntaxError, KeyError) as e:
        print(f"::error::check_exported_symbols failed: {e}", file=sys.stderr)
        return 2

    duplicates = sorted(find_duplicate_unrecognized())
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
    if duplicates or violations:
        print(
            f"\n{len(duplicates)} duplicate id(s), {len(violations)} violation(s). "
            "Add the operator to the yaml, or stop exporting the symbol."
        )
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
