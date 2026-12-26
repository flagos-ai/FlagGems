"""Regression tests for int64 indexing in cat and hstack Triton kernels.

Covers FlagGems issue #11911:
- cat.py: _copy_kernel and cat_copy_func_kernel_4
- hstack.py: hstack_copy_func_kernel_4
- runtime/backend/_ascend/ops/cat.py: _cat_copy_flat_kernel
"""

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "flag_gems"


def _get_function_source(rel_path: str, func_name: str) -> str:
    source = (SRC_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return ast.get_source_segment(source, node) or ""
    raise AssertionError(f"Function {func_name} not found in {rel_path}")


def test_cat_copy_kernel_uses_int64_pid():
    src = _get_function_source("ops/cat.py", "_copy_kernel")
    assert "tl.program_id(0).to(tl.int64)" in src


def test_cat_copy_func_kernel_4_uses_int64_indexing():
    src = _get_function_source("ops/cat.py", "cat_copy_func_kernel_4")
    assert "pid_x = tl.program_id(0).to(tl.int64)" in src
    assert "dim_size_out = tl.cast(dim_size_out, tl.int64)" in src
    assert "dim_prod_post = tl.cast(dim_prod_post, tl.int64)" in src
    assert "tl.arange(0, BLOCK_X).to(tl.int64)" in src


def test_hstack_copy_func_kernel_4_uses_int64_indexing():
    src = _get_function_source("ops/hstack.py", "hstack_copy_func_kernel_4")
    assert "pid_x = tl.program_id(0).to(tl.int64)" in src
    assert "dim_size_in = tl.cast(dim_size_in_a, tl.int64)" in src
    assert "dim_offset = tl.cast(dim_offset_a, tl.int64)" in src
    assert "total_elements = tl.cast(total_elements_a, tl.int64)" in src
    assert "dim_size_out = tl.cast(dim_size_out, tl.int64)" in src
    assert "dim_prod_post = tl.cast(dim_prod_post, tl.int64)" in src
    assert "tl.arange(0, BLOCK_X).to(tl.int64)" in src


def test_ascend_cat_copy_flat_kernel_uses_int64_indexing():
    src = _get_function_source(
        "runtime/backend/_ascend/ops/cat.py", "_cat_copy_flat_kernel"
    )
    assert "tl.arange(0, BLOCK_SIZE).to(tl.int64)" in src
    assert "tl.cast(block, tl.int64)" in src


def test_large_int64_cat_and_hstack_offset_simulation():
    """Verify 64-bit index arithmetic beyond 2^31 - 1 elements without wrap."""
    block_x = 1024
    pid_x = (1 << 31) // block_x + 7  # > 2^31 elements
    offsets = [0, 512, 1023]
    total_elements = (1 << 31) + 16384
    dim_size_in = 4
    dim_size_out = 8
    dim_offset = 4
    dim_prod_post = 1 << 29  # 536,870,912

    for off in offsets:
        idx = pid_x * block_x + off
        assert idx > (1 << 31) - 1
        assert idx < total_elements
        pre_idx = idx // (dim_size_in * dim_prod_post)
        dim_idx = (idx // dim_prod_post) % dim_size_in
        post_idx = idx % dim_prod_post
        out_idx = (
            pre_idx * dim_size_out * dim_prod_post
            + (dim_idx + dim_offset) * dim_prod_post
            + post_idx
        )
        assert out_idx > (1 << 32)
        assert (out_idx % dim_prod_post) == post_idx
        assert ((out_idx // dim_prod_post) % dim_size_out) == dim_idx + dim_offset
