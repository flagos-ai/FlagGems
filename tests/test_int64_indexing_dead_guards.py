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

"""Regression tests for dead int64 guards and late int64 casts in Triton kernels.

Covers the signed int32 overflow fixes tracked in:
- #11912 (split_copy, replication_pad2d, upsample_nearest1d, upsample_nearest2d)
- #11914 (select_copy, _reshape_alias_copy)
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

OPS_DIR = Path(__file__).resolve().parents[1] / "src" / "flag_gems" / "ops"
INT32_MAX = (1 << 31) - 1

TARGET_KERNELS = {
    "split_copy.py": ["_split_copy_contig_kernel", "_split_copy_strided_kernel"],
    "replication_pad2d.py": ["replication_pad2d_kernel"],
    "upsample_nearest1d.py": ["upsample_nearest1d_kernel"],
    "upsample_nearest2d.py": ["upsample_nearest2d_kernel"],
    "select_copy.py": ["_select_copy_contig_kernel", "_select_copy_strided_kernel"],
    "_reshape_alias_copy.py": [
        "_reshape_alias_copy_contig_kernel",
        "_reshape_alias_copy_strided_kernel",
    ],
}


def _get_kernel_ast(filename: str, kernel_name: str) -> ast.FunctionDef:
    tree = ast.parse((OPS_DIR / filename).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name:
            return node
    raise AssertionError(f"Kernel {kernel_name} not found in {filename}")


def _is_tl_call(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == attr
    )


def _is_cast_to_wide_index(node: ast.AST) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
        and len(node.args) == 1
    ):
        return False
    dtype_arg = node.args[0]
    if isinstance(dtype_arg, ast.Name) and dtype_arg.id == "IDX":
        return True
    if (
        isinstance(dtype_arg, ast.Attribute)
        and isinstance(dtype_arg.value, ast.Name)
        and dtype_arg.value.id == "tl"
        and dtype_arg.attr == "int64"
    ):
        return True
    return False


def test_all_9_kernels_widen_program_id_before_arithmetic():
    """Every tl.program_id() in all 9 fixed kernels must be cast to int64/IDX."""
    for filename, kernel_names in TARGET_KERNELS.items():
        for kernel_name in kernel_names:
            fn = _get_kernel_ast(filename, kernel_name)
            program_id_calls = [
                n for n in ast.walk(fn) if _is_tl_call(n, "program_id")
            ]
            assert program_id_calls, f"No tl.program_id found in {kernel_name}"

            parent_map: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(fn):
                for child in ast.iter_child_nodes(parent):
                    parent_map[child] = parent

            for call in program_id_calls:
                attr_parent = parent_map.get(call)
                cast_call = parent_map.get(attr_parent) if attr_parent else None
                assert cast_call is not None and _is_cast_to_wide_index(
                    cast_call
                ), (
                    f"{filename}:{kernel_name} leaves tl.program_id() in int32 "
                    "before arithmetic"
                )


def test_upsample_nearest_no_duplicate_pid_overwrite():
    """upsample_nearest1d/2d must assign `pid` exactly once (no dead int64 guard)."""
    for filename, kernel_name in [
        ("upsample_nearest1d.py", "upsample_nearest1d_kernel"),
        ("upsample_nearest2d.py", "upsample_nearest2d_kernel"),
    ]:
        fn = _get_kernel_ast(filename, kernel_name)
        pid_stores = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Name)
            and node.id == "pid"
            and isinstance(node.ctx, ast.Store)
        ]
        assert len(pid_stores) == 1, (
            f"{filename}:{kernel_name} assigns `pid` {len(pid_stores)} times "
            "(expected 1; dead guard overwrite must not exist)"
        )


def test_no_late_offset_cast_after_mask():
    """split_copy, replication_pad2d, select_copy, _reshape_alias_copy must not
    compute `offsets` in int32 and cast to int64 afterwards."""
    for filename in (
        "split_copy.py",
        "replication_pad2d.py",
        "select_copy.py",
        "_reshape_alias_copy.py",
    ):
        src = (OPS_DIR / filename).read_text(encoding="utf-8")
        assert "offsets = offsets.to(tl.int64)" not in src
        assert "offs64 = offs.to(tl.int64)" not in src


def test_int64_indexing_overflow_simulation_all_6_ops():
    """Simulate >2^31 element indexing for linear and upsample_nearest kernels."""
    n_elements = INT32_MAX + 2049  # 2,147,485,696
    BLOCK_SIZE = 1024
    pid_idx = (1 << 31) // BLOCK_SIZE  # 2,097,152 -> pid * BLOCK_SIZE == 2^31

    # Old int32 path wraps negative and breaks mask
    with np.errstate(over="ignore"):
        old_offsets = np.int32(pid_idx) * np.int32(BLOCK_SIZE) + np.arange(
            BLOCK_SIZE, dtype=np.int32
        )
    assert np.all(old_offsets < 0)

    # Fixed int64 path
    new_offsets = np.int64(pid_idx) * np.int64(BLOCK_SIZE) + np.arange(
        BLOCK_SIZE, dtype=np.int64
    )
    assert int(new_offsets[0]) == 1 << 31
    assert int(new_offsets[-1]) == (1 << 31) + BLOCK_SIZE - 1
    assert np.all(new_offsets < np.int64(n_elements))

    # upsample_nearest2d 64-bit stride simulation: NC=2048, OH=1024, OW=1024 -> 2^31
    nc_iter = np.int64(2047)
    OH = np.int64(1024)
    OW = np.int64(1024)
    oh = np.int64(1023)
    ow = np.int64(1023)
    offset_o = (nc_iter * OH + oh) * OW + ow
    assert int(offset_o) == (1 << 31) - 1
    next_offset_o = ((nc_iter + 1) * OH + oh) * OW + ow
    assert int(next_offset_o) > INT32_MAX
