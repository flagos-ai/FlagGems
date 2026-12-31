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

"""
Auto-sort __all__ exports in Python files and operators in operators.yaml.

Usage:
    # Check if files are sorted (exit 0 if sorted, 1 if not)
    python tools/ci_checks/sort_exports.py --check

    # Fix sorting in all files
    python tools/ci_checks/sort_exports.py --fix

    # Fix specific files only
    python tools/ci_checks/sort_exports.py --fix --files src/flag_gems/__init__.py

    # Dry run (show what would be changed)
    python tools/ci_checks/sort_exports.py --fix --dry-run
"""

import argparse
import ast
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def sort_python_all(file_path: Path, fix: bool = False, dry_run: bool = False) -> bool:
    """
    Sort __all__ list in a Python file by casefold.

    Args:
        file_path: Path to Python file
        fix: If True, modify the file; if False, only check
        dry_run: If True with fix, show changes but don't write

    Returns:
        True if file is already sorted, False otherwise
    """
    if not file_path.exists():
        print(f"Warning: {file_path} not found")
        return True

    source = file_path.read_text()

    # Locate the module-level `__all__ = [...]` assignment via AST instead of a
    # regex. A DOTALL regex that looks for the next line-leading "]" can swallow
    # unrelated code (e.g. all the intervening imports) when a file contains more
    # than one `__all__` definition, such as an empty `__all__ = []` placeholder
    # followed later by the real list. Parsing with ast pins the exact node.
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        print(f"❌ {file_path}: cannot parse ({exc})")
        return False

    all_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        and isinstance(node.value, ast.List)
    ]

    if not all_nodes:
        # No __all__ list found, that's fine
        return True

    if len(all_nodes) > 1:
        # Multiple `__all__ = [...]` definitions collapse to whichever runs last
        # at import time and are almost always a mistake. Refuse to rewrite so we
        # never guess wrong and clobber code between them.
        lines_at = ", ".join(str(n.lineno) for n in all_nodes)
        print(
            f"❌ {file_path}: found {len(all_nodes)} `__all__` list definitions "
            f"(lines {lines_at}); expected exactly one. Skipping to avoid data loss."
        )
        return False

    node = all_nodes[0]
    items = [
        elt.value
        for elt in node.value.elts
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
    ]

    # Boundaries of the `__all__ = [ ... ]` statement (1-indexed inclusive).
    node_start = node.lineno - 1
    node_end = node.end_lineno - 1
    prefix = "__all__ = ["
    suffix = "]"

    if not items:
        return True

    # Remove duplicates while preserving order, then sort by casefold
    seen = set()
    unique_items = []
    duplicates = []
    for item in items:
        if item in seen:
            duplicates.append(item)
        else:
            seen.add(item)
            unique_items.append(item)

    # Sort by casefold
    sorted_items = sorted(unique_items, key=str.casefold)

    if items == sorted_items:
        return True  # Already sorted and no duplicates

    if not fix:
        print(f"❌ {file_path}: __all__ is not sorted by casefold")
        if duplicates:
            print(
                f"   Found {len(duplicates)} duplicate(s): {', '.join(set(duplicates))}"
            )
        # Show first mismatch
        for i, (actual, expected) in enumerate(zip(unique_items, sorted_items)):
            if actual != expected:
                print(f"   Position {i}: got '{actual}', expected '{expected}'")
                break
        return False

    if not fix:
        print(f"❌ {file_path}: __all__ is not sorted by casefold")
        # Show first mismatch
        for i, (actual, expected) in enumerate(zip(items, sorted_items)):
            if actual != expected:
                print(f"   Position {i}: got '{actual}', expected '{expected}'")
                break
        return False

    # Detect indent and quote style from the existing __all__ block
    source_lines = source.split("\n")
    block_lines = source_lines[node_start : node_end + 1]
    quote = '"'
    indent = 4  # default
    for line in block_lines[1:]:  # skip the `__all__ = [` line itself
        stripped = line.strip()
        if stripped and stripped != "]":
            if line != line.lstrip():
                indent = len(line) - len(line.lstrip())
            quote = '"' if '"' in stripped else "'"
            break

    indent_str = " " * indent

    # Rebuild only the `__all__ = [ ... ]` statement, replacing it in place by
    # line range so nothing outside the assignment can be touched.
    new_block = [prefix]
    new_block += [f"{indent_str}{quote}{item}{quote}," for item in sorted_items]
    new_block.append(suffix)

    new_source = "\n".join(
        source_lines[:node_start] + new_block + source_lines[node_end + 1 :]
    )

    if dry_run:
        msg = f"Would sort {file_path}: {len(unique_items)} items"
        if duplicates:
            msg += f" (removing {len(duplicates)} duplicate(s))"
        print(msg)
        print(f"  First item: '{sorted_items[0]}'")
        print(f"  Last item: '{sorted_items[-1]}'")
        return False

    file_path.write_text(new_source)
    msg = f"✅ {file_path}: sorted {len(sorted_items)} items in __all__"
    if duplicates:
        msg += f" (removed {len(duplicates)} duplicate(s): {', '.join(sorted(set(duplicates)))})"
    print(msg)
    return False


def sort_operators_yaml(
    file_path: Path, fix: bool = False, dry_run: bool = False
) -> bool:
    """
    Sort operators.yaml by id.casefold().

    Args:
        file_path: Path to operators.yaml
        fix: If True, modify the file; if False, only check
        dry_run: If True with fix, show changes but don't write

    Returns:
        True if file is already sorted, False otherwise
    """
    if yaml is None:
        print(
            "Error: pyyaml is required for sorting operators.yaml. Install with: pip install pyyaml",
            file=sys.stderr,
        )
        sys.exit(2)

    if not file_path.exists():
        print(f"Warning: {file_path} not found")
        return True

    with open(file_path, "r") as f:
        data = yaml.safe_load(f)

    ops = data.get("ops", [])
    if not ops:
        return True

    # Extract ids
    ids = [op["id"] for op in ops]
    sorted_ids = sorted(ids, key=str.casefold)

    if ids == sorted_ids:
        return True  # Already sorted

    if not fix:
        print(f"❌ {file_path}: operators not sorted by id.casefold()")
        # Show first mismatch
        for i, (actual, expected) in enumerate(zip(ids, sorted_ids)):
            if actual != expected:
                print(f"   Position {i}: got '{actual}', expected '{expected}'")
                break
        return False

    # Sort the ops list
    sorted_ops = sorted(ops, key=lambda x: x["id"].casefold())

    if dry_run:
        print(f"Would sort {file_path}: {len(ops)} operators")
        print(f"  First: '{sorted_ops[0]['id']}'")
        print(f"  Last: '{sorted_ops[-1]['id']}'")
        return False

    # Read original file to preserve header comments
    original = file_path.read_text()
    lines = original.splitlines()

    # Find the "ops:" line
    ops_line_idx = None
    for i, line in enumerate(lines):
        if line.strip() == "ops:":
            ops_line_idx = i
            break

    if ops_line_idx is None:
        print(f"Error: Cannot find 'ops:' line in {file_path}", file=sys.stderr)
        return False

    # Preserve header (copyright + "ops:")
    header = "\n".join(lines[: ops_line_idx + 1]) + "\n"

    # Write sorted YAML
    data["ops"] = sorted_ops
    yaml_content = yaml.dump(
        data, default_flow_style=False, allow_unicode=True, sort_keys=False
    )

    # Extract only the ops list from dumped YAML (skip "ops:" line)
    yaml_lines = yaml_content.splitlines()
    ops_start = None
    for i, line in enumerate(yaml_lines):
        if line.strip() == "ops:":
            ops_start = i + 1
            break

    if ops_start is None:
        print("Error: Cannot parse dumped YAML", file=sys.stderr)
        return False

    ops_body = "\n".join(yaml_lines[ops_start:])

    new_content = header + ops_body + "\n"
    file_path.write_text(new_content)
    print(f"✅ {file_path}: sorted {len(ops)} operators")
    return False


def _find_full_config_node(tree: ast.Module) -> ast.Assign | None:
    """Find the Tuple-valued `_FULL_CONFIG = (...)` assignment node."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "_FULL_CONFIG"
                    and isinstance(node.value, ast.Tuple)
                ):
                    return node
    return None


def _collect_module_config_vars(
    tree: ast.Module, stop_lineno: int
) -> dict[str, list[ast.expr]]:
    """Collect module-level assignments before `stop_lineno`, including if/else."""
    var_defs: dict[str, list[ast.expr]] = {}

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if stmt.lineno >= stop_lineno:
                break
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        var_defs.setdefault(target.id, []).append(stmt.value)
            elif isinstance(stmt, ast.If):
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)

    _visit_stmts(tree.body)
    return var_defs


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _extract_keys_from_expr(
    expr: ast.expr,
    var_defs: dict[str, list[ast.expr]],
    _seen_vars: set[str] | None = None,
) -> list[str]:
    """Extract operator key names from a `_FULL_CONFIG` entry expression.

    Handles plain `(op_name, ...)` tuples, tuples of entries, conditional
    expressions (`IfExp`), and starred expressions (`*var` or `*(...)`).
    Returns an empty list for unrecognized expressions so callers can fail closed.
    """
    if isinstance(expr, ast.Tuple):
        if (
            len(expr.elts) >= 2
            and isinstance(expr.elts[0], ast.Constant)
            and isinstance(expr.elts[0].value, str)
        ):
            return [expr.elts[0].value]
        keys: list[str] = []
        for sub in expr.elts:
            keys.extend(_extract_keys_from_expr(sub, var_defs, _seen_vars))
        return _dedupe_preserve_order(keys)

    if isinstance(expr, ast.IfExp):
        body_keys = _extract_keys_from_expr(expr.body, var_defs, _seen_vars)
        else_keys = _extract_keys_from_expr(expr.orelse, var_defs, _seen_vars)
        return _dedupe_preserve_order(body_keys + else_keys)

    if isinstance(expr, ast.Starred):
        if isinstance(expr.value, ast.Name):
            name = expr.value.id
            seen = set() if _seen_vars is None else set(_seen_vars)
            if name in seen or name not in var_defs:
                return []
            seen.add(name)
            keys = []
            for value_expr in var_defs[name]:
                keys.extend(_extract_keys_from_expr(value_expr, var_defs, seen))
            return _dedupe_preserve_order(keys)
        return _extract_keys_from_expr(expr.value, var_defs, _seen_vars)

    return []


def _ensure_trailing_comma(line: str) -> str:
    """Append a trailing comma before any inline comment if missing."""
    stripped = line.rstrip()
    if stripped.endswith(","):
        return stripped
    in_quote = None
    escaped = False
    comment_idx = None
    for idx, ch in enumerate(stripped):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "#":
            comment_idx = idx
            break
    if comment_idx is None:
        return stripped + ","
    code = stripped[:comment_idx].rstrip()
    if code.endswith(","):
        return stripped
    gap = stripped[len(code) : comment_idx]
    return code + "," + gap + stripped[comment_idx:]


def sort_full_config(file_path: Path, fix: bool = False, dry_run: bool = False) -> bool:
    """Sort _FULL_CONFIG tuple in __init__.py by key (casefold).

    Args:
        file_path: Path to __init__.py
        fix: If True, modify the file; if False, just check
        dry_run: If True, print what would be done but don't write

    Returns:
        True if sorted or was fixed, False if unsorted and not fixed
    """
    if not file_path.exists():
        return True

    content = file_path.read_text()
    tree = ast.parse(content)

    # Find the `_FULL_CONFIG = (...)` assignment that defines the main tuple
    # literal. `ast.walk` also finds later conditional augmentations like
    # `_FULL_CONFIG = _FULL_CONFIG + (("empty.memory_format", empty),)`
    # (e.g. under an `if vendor_name == "amd":` guard), whose value is a
    # BinOp, not a Tuple. Only the Tuple-valued assignment is the one we can
    # sort, so pick that one specifically instead of "whichever node the walk
    # visits last" (which depends on traversal order and silently skipped
    # sorting entirely when it landed on the BinOp).
    config_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "_FULL_CONFIG"
                    and isinstance(node.value, ast.Tuple)
                ):
                    config_node = node
                    break

    if config_node is None:
        return True  # No _FULL_CONFIG tuple

    var_defs = _collect_module_config_vars(tree, config_node.lineno)

    # Extract entries with full source text (including multi-line tuples,
    # parenthesized conditional expressions, and starred config unpacks).
    entries = []
    lines = content.splitlines()
    # Track how far back the previous entry's source reached so a comment
    # block or wrapping parenthesis doesn't get claimed by two entries at once.
    prev_end_line = config_node.lineno - 1  # 0-indexed line of "_FULL_CONFIG = ("
    config_end_idx = config_node.end_lineno - 1  # 0-indexed line of closing ")"

    for elt in config_node.value.elts:
        elt_keys = _extract_keys_from_expr(elt, var_defs)
        if not elt_keys:
            print(
                f"❌ {file_path}: unrecognized _FULL_CONFIG entry at line "
                f"{elt.lineno}; refusing to sort to avoid dropping entries",
                file=sys.stderr,
            )
            return False

        key = elt_keys[0]
        start_line = elt.lineno - 1  # 0-indexed
        end_line = elt.end_lineno - 1  # 0-indexed

        # In Python's AST, a parenthesized `ast.IfExp` spans inside its outer
        # `(` and `),` lines. Expand outward across any wrapping paren lines
        # belonging to this element so they stay attached during sorting.
        while (
            start_line - 1 > prev_end_line
            and lines[start_line - 1].strip() == "("
            and end_line + 1 < config_end_idx
            and lines[end_line + 1].strip() in (")", "),")
        ):
            start_line -= 1
            end_line += 1

        # Walk backward over contiguous comment-only lines immediately above
        # the entry so explanatory comments move with it when reordered.
        comment_start = start_line
        while comment_start - 1 > prev_end_line and lines[
            comment_start - 1
        ].strip().startswith("#"):
            comment_start -= 1
        start_line = comment_start

        source_lines = [lines[i].rstrip() for i in range(start_line, end_line + 1)]
        source_lines[-1] = _ensure_trailing_comma(source_lines[-1])
        source_text = "\n".join(source_lines)

        entries.append((key, source_text))
        prev_end_line = end_line

    if not entries:
        return True

    # Check if sorted
    keys = [e[0] for e in entries]
    sorted_keys = sorted(keys, key=str.casefold)

    if keys == sorted_keys:
        return True  # Already sorted

    if not fix:
        print(f"❌ {file_path}: _FULL_CONFIG is not sorted by key.casefold()")
        for i, (actual, expected) in enumerate(zip(keys, sorted_keys)):
            if actual != expected:
                print(f"   Position {i}: got '{actual}', expected '{expected}'")
                break
        return False

    if dry_run:
        print(f"Would sort {file_path}: _FULL_CONFIG with {len(entries)} entries")
        return False

    # Sort entries by key
    sorted_entries = sorted(entries, key=lambda e: e[0].casefold())

    # Find the _FULL_CONFIG block boundaries
    start_line = config_node.lineno - 1  # Line with "_FULL_CONFIG = ("
    end_line = config_node.end_lineno - 1  # Line with closing ")"

    # Reconstruct
    new_lines = lines[:start_line]
    new_lines.append("_FULL_CONFIG = (")
    for entry in sorted_entries:
        source_text = entry[1]
        if "\n" in source_text:
            new_lines.extend(source_text.split("\n"))
        else:
            new_lines.append(source_text)
    new_lines.append(")")
    new_lines.extend(lines[end_line + 1 :])

    new_content = "\n".join(new_lines) + "\n"

    # Verify the rewritten file parses cleanly and keeps every entry.
    try:
        new_tree = ast.parse(new_content)
    except SyntaxError as exc:
        print(
            f"❌ {file_path}: sorted _FULL_CONFIG failed to parse ({exc}); "
            f"refusing to write",
            file=sys.stderr,
        )
        return False

    new_config_node = _find_full_config_node(new_tree)
    if new_config_node is None or len(new_config_node.value.elts) != len(
        config_node.value.elts
    ):
        new_count = (
            len(new_config_node.value.elts) if new_config_node is not None else 0
        )
        print(
            f"❌ {file_path}: _FULL_CONFIG element count mismatch after sorting "
            f"({len(config_node.value.elts)} -> {new_count}); refusing to write",
            file=sys.stderr,
        )
        return False

    file_path.write_text(new_content)
    print(f"✅ {file_path}: sorted _FULL_CONFIG")
    return True


def discover_init_files() -> list[Path]:
    """Discover all __init__.py files that should be checked.

    Same logic as check_init_exports.py for consistency.
    """
    root = Path("src/flag_gems")
    if not root.exists():
        return []

    files = []

    # 1. Main package init (contains _FULL_CONFIG)
    main_init = root / "__init__.py"
    if main_init.exists():
        files.append(main_init)

    # 2. Generic ops init (exports every device-agnostic operator; this is the
    # file new operators are added to, so it must be kept sorted).
    ops_init = root / "ops" / "__init__.py"
    if ops_init.exists():
        files.append(ops_init)

    # 3. All backend ops __init__.py files
    backend_root = root / "runtime" / "backend"
    if backend_root.exists():
        for vendor_dir in backend_root.iterdir():
            if not vendor_dir.is_dir() or not vendor_dir.name.startswith("_"):
                continue

            # Check vendor-level ops/
            vendor_ops_init = vendor_dir / "ops" / "__init__.py"
            if vendor_ops_init.exists():
                files.append(vendor_ops_init)

            # Check architecture-level ops/
            for arch_dir in vendor_dir.iterdir():
                if not arch_dir.is_dir():
                    continue
                arch_ops_init = arch_dir / "ops" / "__init__.py"
                if arch_ops_init.exists():
                    files.append(arch_ops_init)

    return sorted(files)


def main():
    parser = argparse.ArgumentParser(
        description="Sort __all__ exports and operators.yaml by casefold"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check if files are sorted (don't modify)",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Fix sorting issues by modifying files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be changed without modifying files",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        help="Specific files to process (default: all __init__.py files and both operator inventories)",
    )

    args = parser.parse_args()

    if not args.check and not args.fix:
        parser.error("Must specify either --check or --fix")

    if args.check and args.fix:
        parser.error("Cannot use both --check and --fix")

    # Determine files to process
    if args.files:
        files_to_check = [Path(f) for f in args.files]
    else:
        # Auto-discover all __init__.py files + operators.yaml
        files_to_check = discover_init_files()
        files_to_check.extend(
            [Path("conf/operators.yaml"), Path("conf/deprecated_operators.yaml")]
        )

    print(f"Processing {len(files_to_check)} file(s)...\n")

    all_sorted = True
    failed = False

    for file_path in files_to_check:
        if file_path.name in ("operators.yaml", "deprecated_operators.yaml"):
            sorted_ok = sort_operators_yaml(
                file_path, fix=args.fix, dry_run=args.dry_run
            )
        else:
            # Sort __all__
            sorted_ok = sort_python_all(file_path, fix=args.fix, dry_run=args.dry_run)
            # Also sort _FULL_CONFIG if this is the main __init__.py
            if str(file_path) == "src/flag_gems/__init__.py":
                config_sorted = sort_full_config(
                    file_path, fix=args.fix, dry_run=args.dry_run
                )
                if args.fix and not args.dry_run and not config_sorted:
                    failed = True
                sorted_ok = sorted_ok and config_sorted

        all_sorted = all_sorted and sorted_ok

    if failed:
        sys.exit(1)

    if not all_sorted:
        if args.check:
            print("\n❌ Some files are not sorted. Run this to fix:")
            print("    python tools/ci_checks/sort_exports.py --fix")
            sys.exit(1)
        elif args.dry_run:
            print("\nRun without --dry-run to apply changes:")
            print("    python tools/ci_checks/sort_exports.py --fix")
            sys.exit(0)
        else:
            print("\n✅ All files have been sorted")
            sys.exit(0)
    else:
        if args.check:
            print("✅ All files are correctly sorted")
        sys.exit(0)


if __name__ == "__main__":
    main()
