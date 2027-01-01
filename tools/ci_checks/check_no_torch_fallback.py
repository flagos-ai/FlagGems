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

"""Static check for NO_TORCH_COMPUTE_FALLBACK in production operator code.

Flags calls to torch compute APIs (torch.<op>, torch.nn.functional.*,
torch._refs.*, torch.ops.aten.*) under src/flag_gems/{ops,fused,experimental_ops}
and the vendor ops/fused/fla directories. Memory/creation/metadata and view
helpers are allowed, as is concatenation as a layout-copy exception. A line may
opt out with a trailing '# allow-torch-compute' comment, except for any call
under torch._refs.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ALLOWED_TORCH_CALLS = {
    "empty",
    "empty_like",
    "empty_strided",
    "zeros",
    "zeros_like",
    "as_strided",
    "device",
    "Size",
    "finfo",
    "iinfo",
    "get_default_dtype",
    "is_tensor",
    "is_floating_point",
    "no_grad",
    "inference_mode",
    # creation / metadata only, no device compute
    "tensor",
    "full",
    "full_like",
    "ones",
    "ones_like",
    "arange",
    "from_numpy",
    # Sparse tensor construction from indices and values.
    "sparse_coo_tensor",
    "sparse_csr_tensor",
    "sparse_csc_tensor",
    "result_type",
    "promote_types",
    "is_grad_enabled",
    "set_grad_enabled",
    # view ops: return aliases of the input storage, no kernel launch
    "adjoint",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "broadcast_tensors",
    "broadcast_to",
    "chunk",
    "detach",
    "diagonal",
    "dsplit",
    "hsplit",
    "vsplit",
    "imag",
    "real",
    "moveaxis",
    "movedim",
    "narrow",
    "permute",
    "select",
    "split",
    "split_with_sizes",
    "squeeze",
    "swapaxes",
    "swapdims",
    "t",
    "tensor_split",
    "transpose",
    "unbind",
    "unflatten",
    "unsqueeze",
    "view_as_complex",
    "view_as_real",
    # Layout operations may launch copy kernels without doing tensor arithmetic.
    "cat",
    "concat",
    "concatenate",
    "reshape",
    "flatten",
    "ravel",
    "conj",
    # memory management / allocation, no compute
    "empty_permuted",
    "empty_quantized",
    "as_tensor",
    "asarray",
    "scalar_tensor",
    "manual_seed",
    "get_rng_state",
    "set_rng_state",
    "Generator",
    # metadata / type queries, no kernel
    "numel",
    "is_complex",
    "is_conj",
    "is_inference",
    "is_signed",
    "is_same_size",
    "is_storage",
    "can_cast",
    "broadcast_shapes",
    "get_default_device",
    "set_default_dtype",
    "set_default_device",
    "typename",
}
# torch sub-namespaces that are runtime/infra rather than tensor compute.
ALLOWED_TORCH_NAMESPACES = {
    "cuda",
    "version",
    "library",
    "distributed",
    "utils",
    "jit",
    "compiler",
    "_C",
    "testing",
    "amp",
    # vendor device runtimes (stream/event/graph/device management)
    "npu",
    "musa",
    "mlu",
    "xpu",
    "mps",
    "gcu",
    "ixuca",
}
# ATen-only metadata queries and view operations (no device compute).
ALLOWED_ATEN_CALLS = {
    "torch.ops.aten._conj",
    "torch.ops.aten._neg_view",
    "torch.ops.aten._reshape_alias",
    "torch.ops.aten.alias",
    "torch.ops.aten.expand",
    "torch.ops.aten.expand_as",
    "torch.ops.aten.is_non_overlapping_and_dense",
    "torch.ops.aten.slice",
    "torch.ops.aten.unfold",
    "torch.ops.aten.view",
    "torch.ops.aten.view_as",
}
ALLOWED_QUALIFIED_TORCH_CALLS = {
    "torch.nested.nested_tensor_from_jagged",
    # Bumps the autograd version counter after a direct device-kernel mutation;
    # it does not perform tensor computation.
    "torch.autograd.graph.increment_version",
}
TORCH_REFS_NAMESPACE = "torch._refs"
FORBIDDEN_TORCH_NAMESPACES = ("torch.nn.functional", TORCH_REFS_NAMESPACE)
PRAGMA = "allow-torch-compute"
CORE_DIRS = ("ops", "fused", "deprecated", "experimental_ops")
VENDOR_SUBDIRS = ("ops", "fused", "deprecated", "fla")

# Per-file exemptions for torch compute calls that dispatch to a vendor-native
# kernel rather than falling back to CPU/CUDA.  Key: path suffix (posix);
# value: set of fully-qualified call names that are allowed in that file.
FILE_ALLOWLIST: dict[str, set[str]] = {}


def dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def in_namespace(name: str, namespace: str) -> bool:
    return name == namespace or name.startswith(f"{namespace}.")


def is_forbidden_namespace(name: str) -> bool:
    return any(
        in_namespace(name, namespace) for namespace in FORBIDDEN_TORCH_NAMESPACES
    )


def compute_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.asname and (
                    item.name == "torch" or is_forbidden_namespace(item.name)
                ):
                    aliases[item.asname] = item.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for item in node.names:
                name = f"{node.module}.{item.name}"
                if item.name != "*" and is_forbidden_namespace(name):
                    aliases[item.asname or item.name] = name
    return aliases


def classify(name: str) -> bool:
    if is_forbidden_namespace(name):
        return True
    parts = name.split(".")
    if parts[0] != "torch" or len(parts) < 2:
        return False
    if name.startswith("torch.ops.aten."):
        # torch.ops.aten.<op>[.<overload>]: allowed if <op> is in
        # ALLOWED_TORCH_CALLS or is an explicit ATen-only entry.
        op = parts[3] if len(parts) > 3 else ""
        if op in ALLOWED_TORCH_CALLS or f"torch.ops.aten.{op}" in ALLOWED_ATEN_CALLS:
            return False
        return True
    if name in ALLOWED_QUALIFIED_TORCH_CALLS:
        return False
    if parts[1] in ALLOWED_TORCH_NAMESPACES or parts[1] in ALLOWED_TORCH_CALLS:
        return False
    # torch.ops.<custom> and torch.nn.* modules are not compute calls we can judge.
    if parts[1] in ("ops", "nn"):
        return False
    # Only lowercase names are functions; torch.Tensor / torch.dtype are types.
    return parts[1][:1].islower()


_RENAME_CACHE: dict[tuple[str, str | None], dict[str, str]] = {}


def _rename_map(base: str, head: str | None) -> dict[str, str]:
    key = (base, head)
    cached = _RENAME_CACHE.get(key)
    if cached is not None:
        return cached
    rev = f"{base}...{head}" if head else base
    out = subprocess.run(
        ["git", "diff", "--name-status", "-M", "-z", rev],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    tokens = out.split("\0")
    mapping: dict[str, str] = {}
    i = 0
    while i < len(tokens) and tokens[i]:
        status = tokens[i]
        if status.startswith(("R", "C")):
            if i + 2 < len(tokens):
                mapping[tokens[i + 2]] = tokens[i + 1]
            i += 3
        else:
            i += 2
    _RENAME_CACHE[key] = mapping
    return mapping


def added_lines(path: Path, base: str, head: str | None) -> set[int]:
    """Line numbers added relative to base; head=None compares with the working tree."""
    rev = f"{base}...{head}" if head else base
    posix = path.as_posix()
    old_path = _rename_map(base, head).get(posix)
    cmd = ["git", "diff", "-U0", "--no-color", "-M", rev, "--"]
    if old_path:
        cmd.extend([old_path, posix])
    else:
        cmd.append(posix)
    out = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, count = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def check_file(path: Path, only_lines: set[int] | None = None) -> list[str]:
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno}: cannot parse ({exc.msg})"]
    lines = source.splitlines()
    aliases = compute_aliases(tree)
    posix = path.as_posix()
    file_allowed = next(
        (v for k, v in FILE_ALLOWLIST.items() if posix.endswith(k)), set()
    )
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or (
            only_lines is not None and node.lineno not in only_lines
        ):
            continue
        name = dotted(node.func)
        if not name:
            continue
        root, separator, suffix = name.partition(".")
        qualified = aliases.get(root, root) + separator + suffix
        if not classify(qualified):
            continue
        if not in_namespace(qualified, TORCH_REFS_NAMESPACE) and (
            name in file_allowed or PRAGMA in lines[node.lineno - 1]
        ):
            continue
        found.append(f"{path}:{node.lineno}: forbidden torch compute call {name}()")
    return found


def default_files(root: Path) -> list[Path]:
    pkg = root / "src" / "flag_gems"
    files: set[Path] = set()
    for sub in CORE_DIRS:
        files.update((pkg / sub).rglob("*.py"))
    for vendor in (pkg / "runtime" / "backend").glob("_*"):
        for sub in VENDOR_SUBDIRS:
            files.update(vendor.rglob(f"{sub}/**/*.py"))
    return sorted(p for p in files if p.is_file())


def in_scope(path: Path) -> bool:
    posix = path.as_posix()
    if any(f"src/flag_gems/{sub}/" in posix for sub in CORE_DIRS):
        return True
    if "src/flag_gems/runtime/backend/_" in posix:
        return any(f"/{sub}/" in posix for sub in VENDOR_SUBDIRS)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files to check (default: all production operator files)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--base",
        help="only report calls on lines added between this git ref and --head",
    )
    parser.add_argument(
        "--head", help="head ref for --base (default: the working tree)"
    )
    parser.add_argument(
        "--warn-only", action="store_true", help="report violations but exit 0"
    )
    args = parser.parse_args()

    if args.paths:
        files = [
            p for p in args.paths if p.suffix == ".py" and p.is_file() and in_scope(p)
        ]
    else:
        files = default_files(args.root)

    problems: list[str] = []
    for path in files:
        only = added_lines(path, args.base, args.head) if args.base else None
        problems.extend(check_file(path, only))

    for line in problems:
        print(line)
    print(f"checked {len(files)} files, {len(problems)} violation(s)")
    if problems and not args.warn_only:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
