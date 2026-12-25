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

import inspect
import random

import numpy as np
import pytest
import torch
import triton

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE
from .gemm_utils import GEMM_DTYPES, accuracy_dtype_cases, accuracy_shapes

MNK_SHAPES = accuracy_shapes("mm", QUICK_MODE)


MK_SHAPES = (
    [(1, 32)]
    if QUICK_MODE
    else [
        (1, 32),
        (7, 33),
        (31, 65),
        (160, 1024),
        (257, 96),
        (1023, 255),
        (5333, 71),
    ]
)


def _mm_atol_base():
    """On MetaX C550, the hardware matmul unit has inherent precision limits in
    fp16/bf16 (confirmed by native torch.mm showing the same error vs fp64 ref).
    Use a larger atol base to accommodate hardware accumulation precision."""
    if flag_gems.vendor_name == "metax":
        return 3e-4
    return 1e-4


# Issue #2833: fails at (1, 1, 2)
@pytest.mark.mm
@pytest.mark.parametrize(
    "dtype, M, N, K, b_column_major", accuracy_dtype_cases("mm", QUICK_MODE)
)
def test_mm(M, N, K, dtype, b_column_major):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.mm(ref_mat1, ref_mat2)
    res_out = flag_gems.mm(mat1, mat2)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_mm_broadcast_stride_zero(dtype):
    """Regression test: broadcast tensors (stride=0) must not crash TMA path."""
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3794: not working ")
    torch.manual_seed(0)
    M, K, N = 128, 256, 256

    # Simulate the stride=(0,0) tensor that autograd produces from sum().backward():
    # scalar expand -> all strides are 0
    a = torch.randn((), dtype=dtype, device=flag_gems.device).expand(M, K)
    b = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    assert a.stride() == (0, 0)

    ref_a = utils.to_reference(a.contiguous(), True)
    ref_b = utils.to_reference(b, True)

    ref_out = torch.mm(ref_a, ref_b)
    res_out = flag_gems.mm(a, b)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm
def test_mm_out_vllm_tma_column_major_weight():
    """Regression test for vLLM Inductor mm_out with a column-major BF16 weight."""
    torch.manual_seed(0)
    M, K, N = 4096, 4096, 3328
    dtype = torch.bfloat16

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2_storage = torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    mat2 = mat2_storage.t()
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)

    assert mat2.shape == (K, N)
    assert mat2.stride() == (1, K)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_out = torch.empty((M, N), dtype=ref_mat1.dtype, device=ref_mat1.device)
    torch.mm(ref_mat1, ref_mat2, out=ref_out)

    flag_gems.mm_out(mat1, mat2, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm
@pytest.mark.skipif(
    not hasattr(
        getattr(getattr(triton, "tools", None), "tensor_descriptor", None),
        "TensorDescriptor",
    )
    or flag_gems.vendor_name != "nvidia"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9,
    reason="Host TMA TensorDescriptor and Hopper GPU are required for this regression test.",
)
def test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error():
    """Reproduce the vLLM TMA descriptor compile error for a column-major BF16 weight."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    from flag_gems.runtime.backend._nvidia.hopper.ops.mm import (
        mm_kernel_general_host_tma,
    )

    torch.manual_seed(0)
    M, K, N = 64, 4096, 3328
    dtype = torch.bfloat16

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2_storage = torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    mat2 = mat2_storage.t()
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)

    assert mat2.shape == (K, N)
    assert mat2.stride() == (1, K)

    dummy_block = [1, 1]
    a_desc = TensorDescriptor(mat1, mat1.shape, mat1.stride(), dummy_block)
    b_desc = TensorDescriptor(mat2, mat2.T.shape, mat2.T.stride(), dummy_block)
    c_desc = TensorDescriptor(out, out.shape, out.stride(), dummy_block)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    mm_kernel_general_host_tma.fn.fn[grid](
        a_desc,
        b_desc,
        c_desc,
        M,
        N,
        K,
        mat1.stride(0),
        mat1.stride(1),
        mat2.stride(0),
        mat2.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=64,
        BLOCK_N=128,
        BLOCK_K=64,
        GROUP_M=8,
        A_ROW_MAJOR=True,
        B_ROW_MAJOR=False,
        dtype="bfloat16",
        num_warps=4,
        num_stages=2,
    )


@pytest.mark.mm
@pytest.mark.mm_self_transpose
@pytest.mark.parametrize("M, K", MK_SHAPES)
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_mm_self_transpose(M, K, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip(
            "Issue #2834: Skipping fp32 mm self-transpose test on tsingmicro platform"
        )

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    random.seed(0)

    mat = torch.randn((K, M), dtype=dtype, device=flag_gems.device).t()
    ref_mat = utils.to_reference(mat, True)

    ref_out = torch.mm(ref_mat, ref_mat.t())
    res_out = flag_gems.mm(mat, mat.t())

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm_out
@pytest.mark.parametrize("M, K", MK_SHAPES)
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_mm_out_self_transpose(M, K, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip(
            "Issue #2834: Skipping fp32 mm.out self-transpose test on tsingmicro platform"
        )

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    random.seed(0)

    mat = torch.randn((K, M), dtype=dtype, device=flag_gems.device).t()
    out = torch.empty((M, M), dtype=dtype, device=flag_gems.device)
    ref_mat = utils.to_reference(mat, True)
    ref_out = utils.to_reference(out, True)

    torch.mm(ref_mat, ref_mat.t(), out=ref_out)
    flag_gems.mm_out(mat, mat.t(), out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K, atol=_mm_atol_base())


# Public mm and mm_out accuracy regressions on Ascend.
@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend mm accuracy regression"
)
@pytest.mark.parametrize(
    "M, N, K",
    [
        (4080, 8224, 32),
        (4096, 8192, 33),
        (4352, 10240, 64),
        (4096, 4096, 65),
    ],
)
def test_mm_ascend_large_shapes(M, N, K):
    """Check public mm on large outputs with short reductions."""
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch.float16, device=flag_gems.device)
    b = torch.randn((K, N), dtype=torch.float16, device=flag_gems.device)
    ref = torch.mm(utils.to_reference(a).float(), utils.to_reference(b).float())
    out = flag_gems.mm(a, b)
    utils.gems_assert_close(out, ref, a.dtype, reduce_dim=K)


@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend mm accuracy regression"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("K", [0, 33, 64, 71, 129])
def test_mm_ascend_transposed_inputs_and_k_tails(dtype, K):
    """Cover transposed inputs, irregular dimensions and an empty reduction."""
    torch.manual_seed(0)
    M, N = 145, 97
    a = torch.randn((K, M), dtype=dtype, device=flag_gems.device).t()
    b = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    ref = torch.mm(utils.to_reference(a).float(), utils.to_reference(b).float())
    out = flag_gems.mm(a, b)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=max(K, 1))


@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend mm accuracy regression"
)
@pytest.mark.parametrize("use_out", [False, True])
def test_mm_ascend_large_shape_entrypoints(use_out):
    """Check public mm and mm_out with a large output and transposed weight."""
    torch.manual_seed(0)
    M, N, K = 4352, 10240, 33
    a = torch.randn((M, K), dtype=torch.bfloat16, device=flag_gems.device)
    b = torch.randn((N, K), dtype=torch.bfloat16, device=flag_gems.device).t()
    ref = torch.mm(utils.to_reference(a).float(), utils.to_reference(b).float())
    if use_out:
        out = torch.empty((M, N), dtype=a.dtype, device=a.device)
        assert flag_gems.mm_out(a, b, out=out) is out
    else:
        out = flag_gems.mm(a, b)
    utils.gems_assert_close(out, ref, a.dtype, reduce_dim=K)


@pytest.mark.mm
@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize(
    "M,N,K", [(0, 32, 128), (16, 0, 128), (0, 16, 2048), (0, 0, 0)]
)
@pytest.mark.parametrize("use_out", [False, True])
def test_mm_ascend_review_empty(monkeypatch, M, N, K, use_out):
    ops = inspect.unwrap(flag_gems.mm).__globals__

    class NoLaunch:
        def __getitem__(self, grid):
            pytest.fail(f"empty mm launched grid {grid}")

    for name in list(ops):
        if name.endswith("_kernel"):
            monkeypatch.setitem(ops, name, NoLaunch())
    a = torch.empty((M, K), dtype=torch.bfloat16, device=flag_gems.device)
    b = torch.empty((K, N), dtype=a.dtype, device=a.device)
    if use_out:
        out = torch.empty(0, dtype=a.dtype, device=a.device)
        result = flag_gems.mm_out(a, b, out=out)
        assert result is out
    else:
        result = flag_gems.mm(a, b)
    torch.npu.synchronize()
    assert result.shape == (M, N) and result.numel() == 0


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize("layout", ["empty", "wrong_shape", "strided", "alias"])
def test_mm_ascend_review_out_resize(layout):
    a = torch.randn((33, 128), device=flag_gems.device)
    b = torch.randn((128, 17), device=a.device)
    expected = a.cpu() @ b.cpu()
    if layout == "strided":
        out = torch.empty((17, 33), device=a.device).t()
    elif layout == "alias":
        out = a
    else:
        out = torch.empty((0,) if layout == "empty" else (1, 3), device=a.device)
    old_stride = out.stride()
    assert flag_gems.mm_out(a, b, out=out) is out
    torch.npu.synchronize()
    if layout == "strided":
        assert out.stride() == old_stride
    utils.gems_assert_close(out, expected, torch.float32, reduce_dim=128)


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize(
    "M,N,K,dtype,kernel_name",
    [
        (37, 1, 129, torch.float16, "_mm_narrow_n_kernel"),
        (641, 33, 3, torch.float16, "_mm_rectangular_kernel"),
        (257, 16, 2048, torch.bfloat16, "_mm_packed_narrow_kernel"),
        (81, 4, 8704, torch.bfloat16, "_mm_packed_narrow_kernel"),
        (145, 97, 257, torch.float32, "mm_kernel"),
    ],
)
def test_mm_ascend_review_capped_routes(monkeypatch, M, N, K, dtype, kernel_name):
    ops = inspect.unwrap(flag_gems.mm).__globals__
    monkeypatch.setitem(ops, "_MAX_CORE_DIM", 2)
    kernel = ops[kernel_name]
    grids = []

    class CheckedKernel:
        def __getitem__(self, grid):
            def checked(meta):
                resolved = grid(meta) if callable(grid) else grid
                assert resolved == (2,)
                grids.append(resolved)
                return resolved

            return kernel[checked]

    monkeypatch.setitem(ops, kernel_name, CheckedKernel())
    a = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    b = torch.randn((K, N), dtype=dtype, device=a.device)
    expected = a.cpu().float() @ b.cpu().float()
    result = flag_gems.mm(a, b)
    torch.npu.synchronize()
    assert grids
    utils.gems_assert_close(result, expected, dtype, reduce_dim=K)


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
def test_mm_ascend_review_narrow_real_core_dim():
    M, K = 262144, 128
    a = torch.ones((M, K), dtype=torch.float16, device=flag_gems.device)
    b = torch.ones((K, 1), dtype=a.dtype, device=a.device)
    result = flag_gems.mm(a, b)
    torch.npu.synchronize()
    torch.testing.assert_close(
        result.cpu(), torch.full((M, 1), K, dtype=a.dtype), rtol=0, atol=0
    )


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize("N", [768, 769])
def test_mm_ascend_review_panel_loops(monkeypatch, N):
    ops = inspect.unwrap(flag_gems.mm).__globals__
    M, K = 145, 256
    a = torch.randn((M, K), dtype=torch.bfloat16, device=flag_gems.device)
    b = torch.randn((K, N), dtype=a.dtype, device=a.device)
    # Two panels per chunk, two programs per launch: cover both the chunk
    # boundary and grid strides in the pack and Cube kernels.
    monkeypatch.setitem(ops, "_PANEL_PACK_BUDGET", 2 * K * 256 * b.element_size())
    monkeypatch.setitem(ops, "_MAX_CORE_DIM", 2)
    result = ops["_mm_packed_panels"](a, b, 128, 128)
    torch.npu.synchronize()
    expected = a.cpu().float() @ b.cpu().float()
    utils.gems_assert_close(result, expected, a.dtype, reduce_dim=K)


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
def test_mm_ascend_review_broadcast_materialize(monkeypatch):
    ops = inspect.unwrap(flag_gems.mm).__globals__
    monkeypatch.setitem(ops, "_MAX_CORE_DIM", 2)
    x = torch.arange(129, dtype=torch.float32).to(torch.bfloat16).to(flag_gems.device)
    x = x.expand(73, 129)
    result = ops["_mm_materialize_broadcast"](x)
    torch.npu.synchronize()
    torch.testing.assert_close(result.cpu(), x.cpu(), rtol=0, atol=0)


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize(
    "M,N,K",
    [
        (262144, 1, 128),
        (8388608, 1, 1),
        (4194304, 16, 2048),
        (1048576, 4, 8704),
        (16, 1048576, 2048),
        (2048, 1048576, 2048),
    ],
)
def test_mm_ascend_review_specialized_launch_cap(monkeypatch, M, N, K):
    from contextlib import nullcontext

    ops = inspect.unwrap(flag_gems.mm).__globals__
    grids = []

    class Capture:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                assert not callable(grid)
                grids.append(grid)

            return launch

    for name in list(ops):
        if name.endswith("_kernel"):
            monkeypatch.setitem(ops, name, Capture())
    monkeypatch.setattr(ops["torch_device_fn"], "device", lambda *args: nullcontext())
    a = torch.empty((M, K), device="meta", dtype=torch.bfloat16)
    b = torch.empty((K, N), device="meta", dtype=a.dtype)
    result = flag_gems.mm(a, b)
    assert result.shape == (M, N)
    if N >= 131072:
        assert len(grids) > 2  # The packed buffer is reused across chunks.
    else:
        assert any(grid == (65535,) for grid in grids)
    assert all(0 < grid[0] <= 65535 for grid in grids)


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend mm")
@pytest.mark.parametrize("invalid", ["dtype", "device"])
def test_mm_ascend_review_out_validation(invalid):
    a = torch.ones((3, 128), device=flag_gems.device)
    b = torch.ones((128, 5), device=a.device)
    out = torch.empty(
        0,
        device="cpu" if invalid == "device" else a.device,
        dtype=torch.float16 if invalid == "dtype" else a.dtype,
    )
    with pytest.raises(RuntimeError, match=invalid):
        flag_gems.mm_out(a, b, out=out)
    assert out.shape == (0,)


@pytest.mark.mm
@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dense NT paths")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m, n, k", [(17, 128, 1025), (17, 512, 128)])
def test_mm_dense_nt_out(m, n, k, dtype):
    a = torch.randn((m, k), device=flag_gems.device, dtype=dtype)
    b = torch.randn((n, k), device=flag_gems.device, dtype=dtype).t()
    ref = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    actual = flag_gems.mm(a, b)
    utils.gems_assert_close(actual, ref, dtype, reduce_dim=k, atol=_mm_atol_base())

    # Check both the shared NT path and the existing stride-aware fallback.
    for out in (
        torch.empty_like(actual),
        torch.empty_like(actual.t()).contiguous().t(),
    ):
        assert flag_gems.mm_out(a, b, out=out) is out
        utils.gems_assert_close(out, ref, dtype, reduce_dim=k, atol=_mm_atol_base())


@pytest.mark.mm
@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dense NT paths")
def test_mm_ascend_nt_over_launch_cap(monkeypatch):
    ops = inspect.unwrap(flag_gems.mm).__globals__
    monkeypatch.setitem(ops, "_MAX_CORE_DIM", 2)

    class NoNTLaunch:
        def __getitem__(self, grid):
            pytest.fail(f"NT fast path launched over the cap: {grid}")

    monkeypatch.setitem(ops, "_mm_nt_kernel", NoNTLaunch())
    m, n, k = 17, 768, 128
    dtype = torch.float16
    a = torch.randn((m, k), device=flag_gems.device, dtype=dtype)
    b = torch.randn((n, k), device=a.device, dtype=dtype).t()
    ref = a.cpu().float() @ b.cpu().float()
    out = torch.empty(0, device=a.device, dtype=dtype)
    assert flag_gems.mm_out(a, b, out=out) is out
    for result in (flag_gems.mm(a, b), out):
        utils.gems_assert_close(result, ref, dtype, reduce_dim=k, atol=_mm_atol_base())


# Retain the original FP32 coverage even in quick mode.
_MM_CONTRACT_DTYPES = (
    *GEMM_DTYPES,
    *(dtype for dtype in utils.PRIMARY_FLOAT_DTYPES if dtype not in GEMM_DTYPES),
)


@pytest.mark.mm
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
def test_mm_empty_inner_dimension(dtype):
    a = torch.empty((3, 0), dtype=dtype, device=flag_gems.device)
    b = torch.empty((0, 5), dtype=dtype, device=a.device)
    expected = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    utils.gems_assert_equal(flag_gems.mm(a, b), expected.to(dtype))


@pytest.mark.mm_out
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
def test_mm_out_empty_inner_dimension(dtype):
    a = torch.empty((3, 0), dtype=dtype, device=flag_gems.device)
    b = torch.empty((0, 5), dtype=dtype, device=a.device)
    expected = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    out = torch.full((15,), 7, dtype=dtype, device=a.device)
    assert flag_gems.mm_out(a, b, out=out) is out
    assert out.shape == (3, 5)
    utils.gems_assert_equal(out, expected.to(dtype))


@pytest.mark.mm_out
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
@pytest.mark.parametrize("layout", ["resize", "strided", "alias", "alias_resize"])
def test_mm_out_preserves_selected_storage(dtype, layout):
    values = torch.arange(9, dtype=dtype, device="cpu").to(flag_gems.device)
    a = values.reshape(3, 3) / 8
    b = a.t() + 1
    if layout == "alias_resize":
        b = b[:, :2].contiguous()
    expected = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    if layout == "resize":
        out = torch.empty(0, dtype=dtype, device=a.device)
    elif layout in ("alias", "alias_resize"):
        out = a
    else:
        backing = torch.full((3, 7), 123, dtype=dtype, device=a.device)
        untouched = utils.to_reference(backing[:, ::2]).clone()
        out = backing[:, 1::2]
        strides = out.stride()
    assert flag_gems.mm_out(a, b, out=out) is out
    assert out.shape == expected.shape
    # The operands are dyadic: check the rounded result exactly, including FP32.
    utils.gems_assert_equal(out, expected.to(dtype))
    if layout == "strided":
        assert out.stride() == strides
        utils.gems_assert_equal(backing[:, ::2], untouched)


@pytest.mark.mm_out
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
def test_mm_out_empty_expanded_view(dtype):
    a = torch.empty((0, 3), dtype=dtype, device=flag_gems.device)
    b = torch.empty((3, 4), dtype=dtype, device=a.device)
    out = torch.empty((0, 1), dtype=dtype, device=a.device).expand(0, 4)
    expected = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    assert flag_gems.mm_out(a, b, out=out) is out
    utils.gems_assert_equal(out, expected.to(dtype))


@pytest.mark.mm_out
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
def test_mm_out_rejects_incompatible_dtype(dtype):
    a = torch.ones((2, 2), dtype=dtype, device=flag_gems.device)
    other = next(t for t in utils.PRIMARY_FLOAT_DTYPES if t != dtype)
    out = torch.full((2, 2), 9, dtype=other, device=a.device)
    expected = utils.to_reference(out).clone()
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.mm_out(a, a, out=out)
    utils.gems_assert_equal(out, expected)


@pytest.mark.mm_out
@pytest.mark.parametrize("invalid", ["device", "overlap"])
def test_mm_out_rejects_invalid_metadata_before_write(invalid):
    # Metadata only: the device guard must reject meta-to-host output before
    # resizing, and the overlap guard must reject a broadcast destination.
    dtype = utils.PRIMARY_FLOAT_DTYPES[0]
    if invalid == "device":
        a = torch.empty((2, 2), dtype=dtype, device="meta")
        out = torch.full((4,), 9, dtype=dtype)
    else:
        a = torch.ones((2, 2), dtype=dtype)
        out = torch.full((1, 2), 9, dtype=dtype).expand(2, 2)
    expected = utils.to_reference(out).clone()
    error = invalid
    if invalid == "overlap" and flag_gems.vendor_name == "evas":
        error = "overlap|single memory location"
    with pytest.raises(RuntimeError, match=error):
        flag_gems.mm_out(a, a, out=out)
    utils.gems_assert_equal(out, expected)


@pytest.mark.mm
@pytest.mark.parametrize("dtype", _MM_CONTRACT_DTYPES)
def test_mm_preserves_keyword_arguments(dtype):
    a = torch.arange(6, dtype=dtype, device="cpu").to(flag_gems.device).reshape(2, 3)
    b = torch.arange(3, dtype=dtype, device="cpu").to(a.device).reshape(3, 1)
    expected = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    operands = tuple(inspect.signature(flag_gems.mm).parameters)[:2]
    actual = flag_gems.mm(**dict(zip(operands, (a, b))))
    utils.gems_assert_equal(actual, expected.to(dtype))


@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.parametrize(
    "fp8",
    [
        pytest.param(False, marks=pytest.mark.mm),
        pytest.param(
            True,
            marks=[
                pytest.mark.per_token_group_quant_fp8,
                pytest.mark.w8a8_block_fp8_matmul,
            ],
        ),
    ],
)
def test_evas_small_batch_mm_graph_replay(fp8):
    if not hasattr(torch.lpu, "LPUGraph") or not torch.lpu.is_double_die_enabled():
        pytest.skip("requires dual-die LPUGraph capture")
    if fp8 and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("requires float8_e4m3fn")

    # A single M tile exercises the capture-specific placement of row shards.
    device = flag_gems.device
    x = torch.ops.lpu.empty_with_format(
        (8, 512), dtype=torch.bfloat16, device=device, split_dim=0
    )
    first = torch.randn(x.shape, dtype=x.dtype)
    second = torch.randn(x.shape, dtype=x.dtype)
    weight = torch.randn(512, 512, dtype=torch.bfloat16)
    if fp8:
        weight = weight.to(torch.float8_e4m3fn)
        scales = torch.ones(4, 4, device=device, dtype=torch.float32)
    ref_input = second.float()
    if fp8:
        groups = ref_input.reshape(8, 4, 128)
        scale = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) * (
            1.0 / torch.finfo(weight.dtype).max
        )
        quantized = (groups / scale).to(weight.dtype)
        ref_input = (quantized.float() * scale).reshape_as(second)
    reference = torch.mm(ref_input, weight.float().t()).to(x.dtype)
    weight = weight.to(device)

    def run():
        if not fp8:
            return flag_gems.mm(x, weight.t())
        q, qs = flag_gems.per_token_group_quant_fp8(x, 128, dtype=weight.dtype)
        assert q.split_dim() == (-1 if torch.lpu.is_current_stream_capturing() else 0)
        return flag_gems.w8a8_block_fp8_matmul(
            q, weight, qs, scales, [128, 128], output_dtype=x.dtype
        )

    x.copy_(second)
    expected = run().cpu()
    x.copy_(first)
    torch.lpu.synchronize()
    graph = torch.lpu.LPUGraph()
    with torch.lpu.graph(graph):
        actual = run()
    x.copy_(second)
    graph.replay()
    torch.lpu.synchronize()
    assert actual.split_dim() == 0
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_close(actual, reference, x.dtype, reduce_dim=x.shape[1])


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_evas_mm_out_shape_dtype_noncontig_overlap_and_alias(dtype):
    device = flag_gems.device
    torch.manual_seed(31)
    a_cpu = torch.randn(4, 6, dtype=dtype)
    b_cpu = torch.randn(6, 5, dtype=dtype)
    ref = torch.mm(a_cpu.float(), b_cpu.float()).to(dtype)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

    a = a_cpu.to(device)
    b = b_cpu.to(device)

    # Empty out.
    out_empty = torch.empty(0, dtype=dtype, device=device)
    assert flag_gems.mm_out(a, b, out=out_empty) is out_empty
    assert out_empty.shape == (4, 5)
    torch.testing.assert_close(out_empty.cpu(), ref, rtol=rtol, atol=atol)

    # Wrong-shaped (including broadcastable) out.
    for bad_shape in ((2, 2), (1, 5), (4, 1), (2, 4, 5)):
        out_wrong = torch.full(bad_shape, -3.0, dtype=dtype, device=device)
        assert flag_gems.mm_out(a, b, out=out_wrong) is out_wrong
        assert out_wrong.shape == (4, 5)
        torch.testing.assert_close(out_wrong.cpu(), ref, rtol=rtol, atol=atol)

    # Non-contiguous transposed out and strided slice out.
    out_t = torch.empty((5, 4), dtype=dtype, device=device).t()
    assert flag_gems.mm_out(a, b, out=out_t) is out_t
    assert out_t.stride() == (1, 4)
    torch.testing.assert_close(out_t.cpu(), ref, rtol=rtol, atol=atol)

    canvas = torch.full((8, 10), -9.0, dtype=dtype, device=device)
    out_slice = canvas[::2, ::2]
    assert flag_gems.mm_out(a, b, out=out_slice) is out_slice
    assert out_slice.stride() == (20, 2)
    torch.testing.assert_close(out_slice.cpu(), ref, rtol=rtol, atol=atol)
    assert torch.equal(canvas[1::2].cpu(), torch.full((4, 10), -9.0, dtype=dtype))

    # Wrong dtype and wrong device fail without resizing out.
    wrong_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    out_bad_dtype = torch.empty((2, 2), dtype=wrong_dtype, device=device)
    with pytest.raises(RuntimeError):
        flag_gems.mm_out(a, b, out=out_bad_dtype)
    assert out_bad_dtype.shape == (2, 2)

    out_cpu = torch.empty((2, 2), dtype=dtype)
    with pytest.raises(RuntimeError):
        flag_gems.mm_out(a, b, out=out_cpu)
    assert out_cpu.shape == (2, 2)

    # 0-stride expanded out rejected when shape matches.
    out_overlap = torch.zeros((1, 5), dtype=dtype, device=device).expand(4, 5)
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.mm_out(a, b, out=out_overlap)

    # Aliased out=a (resizing), out=b (resizing), and square out=a (same-shape).
    a_alias = a.clone()
    assert flag_gems.mm_out(a_alias, b, out=a_alias) is a_alias
    assert a_alias.shape == (4, 5)
    torch.testing.assert_close(a_alias.cpu(), ref, rtol=rtol, atol=atol)

    b_alias = b.clone()
    assert flag_gems.mm_out(a, b_alias, out=b_alias) is b_alias
    assert b_alias.shape == (4, 5)
    torch.testing.assert_close(b_alias.cpu(), ref, rtol=rtol, atol=atol)

    sq_cpu = torch.randn(4, 4, dtype=dtype)
    sq_ref = torch.mm(sq_cpu.float(), sq_cpu.float()).to(dtype)
    sq = sq_cpu.to(device)
    assert flag_gems.mm_out(sq, sq, out=sq) is sq
    torch.testing.assert_close(sq.cpu(), sq_ref, rtol=rtol, atol=atol)

    # Zero-dimension edge cases (K == 0 zeros output, M == 0 resizes empty).
    out_k0 = torch.full((4, 5), 7.0, dtype=dtype, device=device)
    a_k0 = torch.empty((4, 0), dtype=dtype, device=device)
    b_k0 = torch.empty((0, 5), dtype=dtype, device=device)
    assert flag_gems.mm_out(a_k0, b_k0, out=out_k0) is out_k0
    assert torch.equal(out_k0.cpu(), torch.zeros((4, 5), dtype=dtype))

    out_m0 = torch.empty((2, 2), dtype=dtype, device=device)
    a_m0 = torch.empty((0, 6), dtype=dtype, device=device)
    assert flag_gems.mm_out(a_m0, b, out=out_m0) is out_m0
    assert out_m0.shape == (0, 5)
