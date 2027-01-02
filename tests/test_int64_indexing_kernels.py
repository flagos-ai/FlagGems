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

"""Regression tests for 64-bit pointer-offset indexing in Triton kernels.

Covers the int32 program_id/offset overflow fixes tracked in:
- #11904 (cosine_similarity_kernel)
- #11905 (_roll_flat_kernel, _roll_single_dim_kernel, _roll_last_dim_kernel,
          _roll_multi_dim_kernel)
- #11913 (adaptive_avg_pool3d_vec_kernel, adaptive_avg_pool3d_tile_kernel)
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

OPS_DIR = Path(__file__).resolve().parents[1] / "src" / "flag_gems" / "ops"
INT32_MAX = (1 << 31) - 1

TARGET_KERNELS = {
    "cosine_similarity.py": ["cosine_similarity_kernel"],
    "roll.py": [
        "_roll_flat_kernel",
        "_roll_single_dim_kernel",
        "_roll_last_dim_kernel",
        "_roll_multi_dim_kernel",
    ],
    "_adaptive_avg_pool3d.py": [
        "adaptive_avg_pool3d_vec_kernel",
        "adaptive_avg_pool3d_tile_kernel",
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
    """Return True if ``node`` is ``<expr>.to(tl.int64)`` or ``<expr>.to(IDX)``."""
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


def test_all_target_kernels_widen_program_id_before_multiply():
    """Every tl.program_id() in the 7 fixed kernels must be cast before scaling."""
    for filename, kernel_names in TARGET_KERNELS.items():
        for kernel_name in kernel_names:
            fn = _get_kernel_ast(filename, kernel_name)
            program_id_calls = [n for n in ast.walk(fn) if _is_tl_call(n, "program_id")]
            assert program_id_calls, f"No tl.program_id found in {kernel_name}"

            parent_map: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(fn):
                for child in ast.iter_child_nodes(parent):
                    parent_map[child] = parent

            for call in program_id_calls:
                attr_parent = parent_map.get(call)
                cast_call = parent_map.get(attr_parent) if attr_parent else None
                assert cast_call is not None and _is_cast_to_wide_index(cast_call), (
                    f"{filename}:{kernel_name} does not widen tl.program_id() "
                    "to tl.int64/IDX before arithmetic"
                )


def test_adaptive_avg_pool3d_tile_kernel_masks_use_widened_out64():
    """adaptive_avg_pool3d_tile_kernel must not compare truncated int32 ``out``."""
    fn = _get_kernel_ast("_adaptive_avg_pool3d.py", "adaptive_avg_pool3d_tile_kernel")
    assigned_names = {
        node.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    assert (
        "out" not in assigned_names
    ), "Truncated int32 local variable `out` should be removed in favor of `out64`"
    assert "out64" in assigned_names


def test_cosine_similarity_int64_offset_no_overflow():
    """Simulate cosine_similarity_kernel addressing for N*D = 2^32 (> INT32_MAX)."""
    N = 1 << 23  # 8,388,608 rows
    D = 512
    BLOCK_M = 32
    BLOCK_D = 128
    pid_idx = (N // BLOCK_M) - 1  # last program

    # Old int32 path overflows pid * D
    pid32 = (
        np.int32(pid_idx) * np.int32(BLOCK_M)
        + np.arange(BLOCK_M, dtype=np.int32)[:, None]
    )
    cols32 = np.int32(D - BLOCK_D) + np.arange(BLOCK_D, dtype=np.int32)[None, :]
    with np.errstate(over="ignore"):
        old_offsets = pid32 * np.int32(D) + cols32
    assert np.any(old_offsets < 0), "Expected signed int32 wraparound on N*D = 2^32"

    # Fixed int64 path
    pid64 = (
        np.int64(pid_idx) * np.int64(BLOCK_M)
        + np.arange(BLOCK_M, dtype=np.int64)[:, None]
    )
    cols64 = np.arange(BLOCK_D, dtype=np.int64)[None, :] + np.int64(D - BLOCK_D)
    new_offsets = pid64 * np.int64(D) + cols64
    assert int(new_offsets[-1, -1]) == N * D - 1
    assert np.all(new_offsets >= 0)


def test_roll_int64_offset_and_mask_no_overflow():
    """Simulate roll kernels past 2^31 elements: int32 wraps and breaks mask."""
    numel = INT32_MAX + 4097  # 2,147,487,744
    BLOCK = 1024
    pid_idx = 2_097_152  # pid * BLOCK == 2^31

    with np.errstate(over="ignore"):
        old_offsets = np.int32(pid_idx) * np.int32(BLOCK) + np.arange(
            BLOCK, dtype=np.int32
        )
    assert np.all(old_offsets < 0), "Expected negative int32 wraparound at 2^31"
    # Mask check old_offsets < numel evaluates True for negative wrapped offsets!
    assert np.all(old_offsets.astype(np.int64) < numel)

    new_offsets = np.int64(pid_idx) * np.int64(BLOCK) + np.arange(BLOCK, dtype=np.int64)
    mask = new_offsets < np.int64(numel)
    assert int(new_offsets[0]) == 1 << 31
    assert int(new_offsets[-1]) == (1 << 31) + BLOCK - 1
    assert np.all(mask)

    # Tail program partially past numel
    tail_pid = numel // BLOCK
    tail_offsets = np.int64(tail_pid) * np.int64(BLOCK) + np.arange(
        BLOCK, dtype=np.int64
    )
    tail_mask = tail_offsets < np.int64(numel)
    assert int(np.sum(tail_mask)) == numel - tail_pid * BLOCK


def test_adaptive_avg_pool3d_int64_offset_and_unravel_no_overflow():
    """Simulate adaptive_avg_pool3d vec/tile kernels with TOTAL > INT32_MAX."""
    TOTAL = INT32_MAX + 257  # 2,147,483,904
    for BLOCK in (128, 64):
        pid_idx = (1 << 31) // BLOCK  # exact 2^31 boundary
        with np.errstate(over="ignore"):
            old_out = np.int32(pid_idx) * np.int32(BLOCK) + np.arange(
                BLOCK, dtype=np.int32
            )
        assert np.all(old_out < 0), "Expected int32 wraparound before .to(IDX)"

        out64 = np.int64(pid_idx) * np.int64(BLOCK) + np.arange(BLOCK, dtype=np.int64)
        mask = out64 < np.int64(TOTAL)
        assert int(out64[0]) == 1 << 31
        assert np.all(mask)

        # Tail program beyond TOTAL
        tail_pid = TOTAL // BLOCK
        tail_out64 = np.int64(tail_pid) * np.int64(BLOCK) + np.arange(
            BLOCK, dtype=np.int64
        )
        tail_mask = tail_out64 < np.int64(TOTAL)
        assert int(np.sum(tail_mask)) == TOTAL - tail_pid * BLOCK
