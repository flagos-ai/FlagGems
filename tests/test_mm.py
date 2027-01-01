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

import importlib
import inspect
import logging
import random

import numpy as np
import pytest
import torch
import triton

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE
from .gemm_utils import (
    GEMM_DTYPES,
    accuracy_dtype_cases,
    accuracy_shapes,
    check_gemm_replay,
)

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
@pytest.mark.op_timeout(7200)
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
@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon graph replay")
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize(
    "m,n,k,layout",
    [
        (32, 2048, 512, "NN"),
        (48, 1472, 2560, "NN"),
        (192, 1536, 896, "NN"),
        (160, 2176, 768, "NN"),
        (37, 105, 1027, "NN"),
        (65, 247, 2045, "NT"),
        (40, 6, 8192, "NT"),
        (103, 103, 517, "gram"),
        (128, 768, 512, "unaligned"),
        (93, 128, 160, "strided_out"),
    ],
)
def test_hygon_mm_out_replay(m, n, k, layout, dtype):
    def rand(*shape):
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)

    if layout == "gram":
        a = rand(k, m).t()
        b = a.t()
    else:
        a = rand(m * k + 1)[1:].view(m, k) if layout == "unaligned" else rand(m, k)
        b = rand(n, k).t() if layout == "NT" else rand(k, n)
    out = rand(n, m).t() if layout == "strided_out" else rand(m, n)

    def run():
        assert flag_gems.mm_out(a, b, out=out) is out
        return out

    check_gemm_replay(run, a, b, torch.mm)


@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax", reason="MetaX split-K tuning contract"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "k,split_k,allow_async", [(2047, 16, False), (2048, 16, True), (2047, 1, True)]
)
def test_metax_mm_masked_fp32_partial_pruning(
    monkeypatch, dtype, k, split_k, allow_async
):
    # This is a CPU/meta selector test, not a compile of a rejected pipeline.
    # Both half-input and fp32-input split K write the same fp32 workspace.
    from importlib import import_module
    from types import SimpleNamespace

    provider = import_module("flag_gems.runtime.backend._metax.ops.mm")
    monkeypatch.setattr(
        provider,
        "get_device_properties",
        lambda _index: SimpleNamespace(
            multi_processor_count=128, shared_memory_per_block=64 * 1024
        ),
    )
    m, n = 64, 256
    a = torch.empty((m, k), dtype=dtype, device="meta")
    b = torch.empty((k, n), dtype=dtype, device="meta")
    out = torch.empty(
        (m, n), dtype=torch.float32 if split_k > 1 else dtype, device="meta"
    )
    args = dict(
        A=a,
        B=b,
        C=out,
        M=m,
        N=n,
        K=k,
        SAM=k,
        SAK=1,
        SBK=n,
        SBN=1,
        SCM=n,
        SCN=1,
        SPLIT_K=split_k,
    )
    configs = [
        triton.Config(
            dict(
                BM=16,
                BN=32,
                BK=64,
                GROUP_M=1,
                TRANSPOSE=False,
                STATIC_K=False,
                pipeline=pipeline,
                scenario="",
            ),
            num_warps=4,
            num_stages=2,
        )
        for pipeline in ("basic", "cpasync")
    ]
    selected = provider._prune_gemm(configs, args)
    assert [cfg.kwargs["pipeline"] for cfg in selected] == (
        ["basic", "cpasync"] if allow_async else ["basic"]
    )
    assert len(configs) == 2  # Runtime pruning must not mutate the YAML candidate pool.


@pytest.mark.mm
@pytest.mark.mm_out
@pytest.mark.mm_streamk
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="NVIDIA Ampere Stream-K")
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize("m,n,k", [(16, 256, 2048), (65, 257, 2049)])
def test_mm_streamk_low_precision_partial_accumulation(dtype, m, n, k):
    # The exact same bounded CPU operands feed all calls and the FP64 oracle.
    gen = torch.Generator(device="cpu").manual_seed(908195)
    a_host = torch.randn((m, k), generator=gen, dtype=dtype)
    b_host = torch.randn((k, n), generator=gen, dtype=dtype)
    a, b = a_host.to(flag_gems.device), b_host.to(flag_gems.device)
    module = importlib.import_module("flag_gems.ops.mm")
    if not module.streamk_scenario(a, b, m, n, k):
        pytest.skip("This device does not select the cooperative Stream-K path")
    reference = torch.mm(
        utils.to_reference(a_host, True), utils.to_reference(b_host, True)
    )
    first = flag_gems.mm(a, b)
    utils.gems_assert_close(first, reference, dtype, reduce_dim=k, atol=_mm_atol_base())
    for _ in range(3):
        actual = flag_gems.mm(a, b)
        utils.gems_assert_equal(actual, first)
    # Also keep the non-contiguous, caller-owned mm_out storage contract.
    backing = torch.full((m, 2 * n), 123, dtype=dtype, device=a.device)
    out = backing[:, ::2]
    untouched = utils.to_reference(backing[:, 1::2]).clone()
    assert flag_gems.mm_out(a, b, out=out) is out
    utils.gems_assert_close(out, reference, dtype, reduce_dim=k, atol=_mm_atol_base())
    utils.gems_assert_equal(out, first)
    utils.gems_assert_equal(backing[:, 1::2], untouched)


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


# ---------------------------------------------------------------------------
# Backward coverage
# ---------------------------------------------------------------------------
# ``torch.mm`` has no independently registered ATen backward schema: autograd
# derives it from the forward (``mm_mat1_backward`` / ``mm_mat2_backward``,
# i.e. two GEMMs).  FlagGems exposes the same two products through
# the Hopper backend helper and attaches them to ``flag_gems.mm`` with an
# ``autograd.Function``.  The cases below follow ``BlasBenchmark``'s M/N/K
# inputs and cover non-square shapes, a column-major right operand, one-sided
# and two-sided gradients, and zero-length dimensions.

mm_backward = getattr(
    importlib.import_module(flag_gems.mm.__module__), "mm_backward", None
)
requires_hopper_mm_backward = pytest.mark.skipif(
    (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] != 9
        or mm_backward is None
    )
    and not (flag_gems.vendor_name == "enflame" and mm_backward is not None),
    reason="FlagGems mm backward requires an NVIDIA Hopper GPU",
)
BACKWARD_DTYPES = [torch.float32] if QUICK_MODE else utils.FLOAT_DTYPES

BACKWARD_MNK_SHAPES = (
    [(1, 1, 32)]
    if QUICK_MODE
    else [
        (1, 1, 32),
        (15, 160, 1024),
        (495, 5333, 71),
    ]
)

# A zero-length M, N or K changes which gradient is empty and which is an
# all-zero reduction over no terms; ATen returns them without a kernel launch.
BACKWARD_DEGENERATE_MNK_SHAPES = [
    (0, 8, 16),
    (8, 0, 16),
    (8, 16, 0),
]

GRAD_MODES = ["both", "mat1", "mat2"]


def _make_mm_backward_inputs(M, N, K, dtype, b_column_major, grad_mode):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2_storage = torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    else:
        mat2_storage = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    if grad_mode in ("both", "mat1"):
        mat1.requires_grad_(True)
    if grad_mode in ("both", "mat2"):
        mat2_storage.requires_grad_(True)
    mat2 = mat2_storage.t() if b_column_major else mat2_storage
    return mat1, mat2


def _grad_inputs(mat1, mat2, needs_input_grad):
    return tuple(
        x for x, need in zip((mat1, mat2), needs_input_grad, strict=True) if need
    )


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.parametrize("M, N, K", BACKWARD_MNK_SHAPES)
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
@pytest.mark.parametrize("b_column_major", [False, True])
@pytest.mark.parametrize("grad_mode", GRAD_MODES)
def test_mm_backward(M, N, K, dtype, b_column_major, grad_mode):
    """Full autograd chain: forward, then gradients of every needed input."""
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #2834: Skipping fp32 mm test on tsingmicro platform")

    mat1, mat2 = _make_mm_backward_inputs(M, N, K, dtype, b_column_major, grad_mode)
    needs_input_grad = (
        grad_mode in ("both", "mat1"),
        grad_mode in ("both", "mat2"),
    )
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.mm(ref_mat1, ref_mat2)
    res_out = flag_gems.mm(mat1, mat2)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    if any(needs_input_grad):
        # Prove the candidate really built its own backward node instead of
        # silently falling back to a detached forward.
        assert type(res_out.grad_fn).__name__ == "MmFunctionBackward"
        # Generic and Hopper entries both expose a Function-based node; a
        # plain "MmBackward0" would mean the ATen derivative did the work.
        assert type(res_out.grad_fn).__name__.endswith("MmFunctionBackward")

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_inputs = _grad_inputs(ref_mat1, ref_mat2, needs_input_grad)
    res_inputs = _grad_inputs(mat1, mat2, needs_input_grad)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, ref_grad)
    res_grads = torch.autograd.grad(res_out, res_inputs, out_grad)

    for res_grad, ref_grad_out in zip(res_grads, ref_grads, strict=True):
        assert res_grad.shape == ref_grad_out.shape
        assert res_grad.dtype == dtype
    if needs_input_grad[0]:
        utils.gems_assert_close(
            res_grads[0],
            ref_grads[0],
            dtype,
            reduce_dim=max(N, 1),
            atol=_mm_atol_base(),
        )
    if needs_input_grad[1]:
        utils.gems_assert_close(
            res_grads[-1],
            ref_grads[-1],
            dtype,
            reduce_dim=max(M, 1),
            atol=_mm_atol_base(),
        )


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.parametrize(
    "M, N, K",
    BACKWARD_MNK_SHAPES
    + BACKWARD_DEGENERATE_MNK_SHAPES
    + ([] if QUICK_MODE else [(129, 257, 513), (768, 1025, 384)]),
)
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
@pytest.mark.parametrize(
    "needs_input_grad", [(True, True), (True, False), (False, True)]
)
def test_mm_backward_entry(M, N, K, dtype, needs_input_grad):
    """The explicit ``mm_backward`` entry used by the KernelGen catalog."""
    torch.manual_seed(0)
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    grad_output = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_grad_output = utils.to_reference(grad_output, True)
    ref_grad_a = (
        torch.mm(ref_grad_output, ref_mat2.t()) if needs_input_grad[0] else None
    )
    ref_grad_b = (
        torch.mm(ref_mat1.t(), ref_grad_output) if needs_input_grad[1] else None
    )

    grad_a, grad_b = mm_backward(grad_output, mat1, mat2, needs_input_grad)

    if needs_input_grad[0]:
        assert grad_a.shape == (M, K) and grad_a.dtype == dtype
        assert grad_a.is_contiguous()
        utils.gems_assert_close(
            grad_a, ref_grad_a, dtype, reduce_dim=max(N, 1), atol=_mm_atol_base()
        )
    else:
        assert grad_a is None
    if needs_input_grad[1]:
        assert grad_b.shape == (K, N) and grad_b.dtype == dtype
        assert grad_b.is_contiguous()
        utils.gems_assert_close(
            grad_b, ref_grad_b, dtype, reduce_dim=max(M, 1), atol=_mm_atol_base()
        )
    else:
        assert grad_b is None


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
def test_mm_backward_autograd(dtype):
    """The direct FlagGems entry must build the Hopper backward node."""
    M, N, K = 128, 256, 192
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    # require grad before the reference copy so the fp64 reference keeps its
    # gradient history through the cast.
    mat1.requires_grad_(True)
    mat2.requires_grad_(True)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    out_grad = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    res_out = flag_gems.mm(mat1, mat2)
    res_grad_a, res_grad_b = torch.autograd.grad(res_out, (mat1, mat2), (out_grad,))

    ref_out = torch.mm(ref_mat1, ref_mat2)
    ref_grad_a, ref_grad_b = torch.autograd.grad(
        ref_out, (ref_mat1, ref_mat2), (ref_grad,)
    )

    assert type(res_out.grad_fn).__name__ == "MmFunctionBackward"
    utils.gems_assert_close(
        res_grad_a,
        ref_grad_a,
        dtype,
        reduce_dim=N,
        atol=_mm_atol_base(),
    )
    utils.gems_assert_close(
        res_grad_b,
        ref_grad_b,
        dtype,
        reduce_dim=M,
        atol=_mm_atol_base(),
    )


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.parametrize("M, N, K", BACKWARD_MNK_SHAPES)
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
@pytest.mark.parametrize("path", ["fused", "tuned"])
def test_mm_backward_selectable_path(monkeypatch, M, N, K, dtype, path):
    """Both launch strategies must produce the same gradients.

    ``mm_backward`` picks one of them from the problem size; the limit is
    monkeypatched here so the small CPU-reference cases cover both branches
    instead of only the host-bound one.
    """
    # Resolve the active Hopper module to exercise both backward launch paths.
    backward_module = importlib.import_module(flag_gems.mm.__module__)

    limit = 0 if path == "tuned" else float("inf")
    monkeypatch.setitem(backward_module._HOST_BOUND_LIMIT, dtype, limit)

    torch.manual_seed(0)
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    grad_output = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_grad_output = utils.to_reference(grad_output, True)
    ref_grad_a = torch.mm(ref_grad_output, ref_mat2.t())
    ref_grad_b = torch.mm(ref_mat1.t(), ref_grad_output)

    grad_a, grad_b = mm_backward(grad_output, mat1, mat2, (True, True))

    assert (M, K) == grad_a.shape and (K, N) == grad_b.shape
    utils.gems_assert_close(
        grad_a, ref_grad_a, dtype, reduce_dim=max(N, 1), atol=_mm_atol_base()
    )
    utils.gems_assert_close(
        grad_b, ref_grad_b, dtype, reduce_dim=max(M, 1), atol=_mm_atol_base()
    )


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_mm_backward_cached_geometry_uses_current_strides(dtype, needs):
    """The same cached shape must work for changed strides and pointer offsets."""
    module = importlib.import_module(flag_gems.mm.__module__)
    module._fused_backward_launch_config.cache_clear()
    m, n, k = 31, 29, 27
    for noncontiguous in (False, True):
        if noncontiguous:
            a = torch.randn((k, m + 1), dtype=dtype, device=flag_gems.device)[:, 1:].t()
            b = torch.randn((n, k + 1), dtype=dtype, device=flag_gems.device)[:, 1:].t()
            g = torch.randn((n, m + 1), dtype=dtype, device=flag_gems.device)[:, 1:].t()
        else:
            a = torch.randn((m, k), dtype=dtype, device=flag_gems.device)
            b = torch.randn((k, n), dtype=dtype, device=flag_gems.device)
            g = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
        ga, gb = mm_backward(g, a, b, needs)
        ref_a = utils.to_reference(a, True)
        ref_b = utils.to_reference(b, True)
        ref_g = utils.to_reference(g, True)
        if needs[0]:
            utils.gems_assert_close(
                ga, ref_g @ ref_b.t(), dtype, reduce_dim=n, atol=_mm_atol_base()
            )
        else:
            assert ga is None
        if needs[1]:
            utils.gems_assert_close(
                gb, ref_a.t() @ ref_g, dtype, reduce_dim=m, atol=_mm_atol_base()
            )
        else:
            assert gb is None
    assert module._fused_backward_launch_config.cache_info().hits >= 1


@pytest.mark.mm_backward
@requires_hopper_mm_backward
@pytest.mark.skipif(
    not torch.cuda.is_available() or flag_gems.device != "cuda",
    reason="CUDA profiler activity is required to attribute the backward kernels.",
)
def test_mm_backward_launches_flag_gems_kernels():
    """Attribute the timed kernels: the backward must run FlagGems Triton code."""
    from torch.profiler import ProfilerActivity, profile

    M, N, K = 64, 96, 80
    dtype = torch.float32
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    out_grad = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

    mat1.requires_grad_(True)
    mat2.requires_grad_(True)
    out = flag_gems.mm(mat1, mat2)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, (mat1, mat2), (out_grad,))
    kernels = {
        event.key: event.count
        for event in prof.key_averages()
        if event.self_device_time_total > 0
    }
    # The backward is either the fused single-launch kernel or the tuned
    # forward kernels of the GPU-bound path; both are FlagGems Triton code.
    backward_kernels = {
        name: count
        for name, count in kernels.items()
        if "_mm_backward_kernel" in name or "mm_kernel" in name
    }
    assert backward_kernels, kernels
    assert all(count > 0 for count in backward_kernels.values()), backward_kernels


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
_MM_CONTRACT_DTYPES = tuple(
    dict.fromkeys([*utils.PRIMARY_FLOAT_DTYPES, *utils.FLOAT_DTYPES])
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
@pytest.mark.parametrize(
    "layout", ["resize", "strided", "transposed_strided", "alias", "alias_resize"]
)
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
        if layout == "transposed_strided":
            out = out.t()
            assert out.stride(0) < out.stride(1)
        strides = out.stride()
    assert flag_gems.mm_out(a, b, out=out) is out
    assert out.shape == expected.shape
    # The operands are dyadic: check the rounded result exactly, including FP32.
    utils.gems_assert_equal(out, expected.to(dtype))
    if layout in ("strided", "transposed_strided"):
        assert out.stride() == strides
        utils.gems_assert_equal(backing[:, ::2], untouched)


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
    with pytest.raises(RuntimeError, match=invalid):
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


@pytest.mark.mm
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads TLE mm runtime shape"
)
def test_mm_mthreads_wide_tle_runtime_m():
    """The wide TLE kernel must not specialize on the changing token count."""
    ops = inspect.unwrap(flag_gems.mm).__globals__
    params = {param.name: param for param in ops["mm_wide_tle_kernel"].fn.params}
    assert not params["M"].is_constexpr
    assert params["M"].do_not_specialize


@pytest.mark.mm
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads mm")
def test_mm_mthreads_small_m_vendor_delegation(monkeypatch, use_out, caplog):
    """Tiny-M prefill (M <= 1024) delegates to the captured vendor kernel."""
    caplog.set_level(logging.DEBUG)
    ops = inspect.unwrap(flag_gems.mm).__globals__
    calls = []

    class NativeCapture:
        def call_boxed(self, keyset, a, b, out=None):
            calls.append((keyset, a.shape, b.shape, out))
            return (
                out
                if out is not None
                else torch.empty(
                    (a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype
                )
            )

    native = NativeCapture()
    monkeypatch.setitem(ops, "_NATIVE_MM", native)
    monkeypatch.setitem(ops, "_NATIVE_MM_OUT", native)
    a = torch.empty((1024, 4096), device="meta", dtype=torch.bfloat16)
    b = torch.empty((4096, 4096), device="meta", dtype=torch.bfloat16)
    out = (
        torch.empty((1024, 4096), device="meta", dtype=torch.bfloat16)
        if use_out
        else None
    )

    result = flag_gems.mm_out(a, b, out=out) if use_out else flag_gems.mm(a, b)

    assert len(calls) == 1
    assert "GEMS_MTHREADS MM" not in caplog.text
    assert "GEMS_MTHREADS MM_OUT" not in caplog.text
    assert calls[0][1] == a.shape
    assert calls[0][2] == b.shape
    if use_out:
        assert result is out
        assert calls[0][3] is out
    else:
        assert result.shape == (1024, 4096)
        assert calls[0][3] is None


@pytest.mark.mm
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads mm")
def test_mm_mthreads_tiny_m_vendor_delegation_numerical(use_out):
    """The real tiny-M vendor delegation path matches an FP32 reference."""
    dtype = torch.bfloat16
    M, K, N = 128, 512, 512
    ops = inspect.unwrap(flag_gems.mm).__globals__
    assert ops["_NATIVE_MM"] is not None
    assert ops["_NATIVE_MM_OUT"] is not None

    a = torch.randn((M, K), dtype=dtype, device=flag_gems.device) * 0.1
    b = (torch.randn((N, K), dtype=dtype, device=flag_gems.device) * 0.1).t()
    ref = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device) if use_out else None

    result = flag_gems.mm_out(a, b, out=out) if use_out else flag_gems.mm(a, b)

    utils.gems_assert_close(result, ref, dtype, reduce_dim=K, atol=_mm_atol_base())
    if use_out:
        assert result is out


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads mm")
def test_mm_mthreads_logs_flag_gems_execution(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    ops = inspect.unwrap(flag_gems.mm).__globals__

    def fake_gemv_mm(a, b, c, M, K):
        return c

    monkeypatch.setitem(ops, "gemv_mm", fake_gemv_mm)
    a = torch.empty((4, 4), device="meta", dtype=torch.bfloat16)
    b = torch.empty((4, 1), device="meta", dtype=torch.bfloat16)

    result = flag_gems.mm(a, b)

    assert result.shape == (4, 1)
    assert "GEMS_MTHREADS MM" in caplog.text


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads mm")
def test_mm_mthreads_vendor_delegation_rejects_overlapping_out(monkeypatch):
    """The MUSA implementation must reject aliased out before vendor delegation.

    The public mm_out wrapper handles input aliasing by computing into a
    temporary tensor; exercise the unwrapped implementation directly to cover
    the backend's defensive guard for direct callers.
    """
    ops = inspect.unwrap(flag_gems.mm).__globals__
    calls = []

    class NativeMustNotRun:
        def call_boxed(self, *args, **kwargs):
            raise AssertionError("vendor delegation must not run with aliased out")

    def fake_mm_fma(a, b, out=None):
        calls.append((a.shape, b.shape, torch._C._overlaps(out, a)))
        return out

    monkeypatch.setitem(ops, "_NATIVE_MM", NativeMustNotRun())
    monkeypatch.setitem(ops, "_NATIVE_MM_OUT", NativeMustNotRun())
    monkeypatch.setitem(ops, "TLE_MM_ON", False)
    monkeypatch.setitem(ops, "is_tle_ws_compatible", lambda *args: False)
    monkeypatch.setitem(ops, "is_sqmma_compatible", lambda *args: False)
    monkeypatch.setitem(ops, "mm_fma", fake_mm_fma)

    base = torch.empty((2048, 4096), device="meta", dtype=torch.bfloat16)
    a = base[:1024]
    b = torch.empty((4096, 4096), device="meta", dtype=torch.bfloat16)
    out = base[512:1536]
    assert torch._C._overlaps(out, a)

    result = inspect.unwrap(flag_gems.mm_out)(a, b, out=out)

    assert result is out
    assert calls == [((1024, 4096), (4096, 4096), True)]


@pytest.mark.mm
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads mm")
def test_mm_mthreads_above_tiny_m_uses_flaggems(monkeypatch, use_out):
    """M > 1024 stays on the FlagGems TLE path instead of delegating to vendor."""
    ops = inspect.unwrap(flag_gems.mm).__globals__
    calls = []

    class NativeMustNotRun:
        def call_boxed(self, *args, **kwargs):
            raise AssertionError("tiny-M vendor delegation must not run for M > 1024")

    def fake_mm_large_half(a, b, M, N, K, trans_b, c=None):
        calls.append((M, N, K, trans_b))
        return (
            c if c is not None else torch.empty((M, N), device=a.device, dtype=a.dtype)
        )

    monkeypatch.setitem(ops, "_NATIVE_MM", NativeMustNotRun())
    monkeypatch.setitem(ops, "_NATIVE_MM_OUT", NativeMustNotRun())
    monkeypatch.setitem(ops, "mm_large_half", fake_mm_large_half)
    a = torch.empty((1097, 4096), device="meta", dtype=torch.bfloat16)
    b = torch.empty((4096, 4096), device="meta", dtype=torch.bfloat16).t()
    out = (
        torch.empty((1097, 4096), device="meta", dtype=torch.bfloat16)
        if use_out
        else None
    )

    result = flag_gems.mm_out(a, b, out=out) if use_out else flag_gems.mm(a, b)

    assert calls == [(1097, 4096, 4096, True)]
    assert result.shape == (1097, 4096)
    if use_out:
        assert result is out


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads TLE mm")
@pytest.mark.parametrize("M", [2194, 4388])
def test_mm_mthreads_wide_tle_varying_m(M):
    dtype = torch.bfloat16
    K = N = 4096
    a = torch.randn((M, K), dtype=dtype, device=flag_gems.device) * 0.1
    b = (torch.randn((N, K), dtype=dtype, device=flag_gems.device) * 0.1).t()
    ref = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    out = flag_gems.mm(a, b)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads TLE mm")
def test_mm_mthreads_sqmma_ws_runtime_m():
    """The warp-specialized TLE path accepts runtime M without shape loss."""
    dtype = torch.bfloat16
    M, K, N = 8192, 4096, 6144
    a = torch.randn((M, K), dtype=dtype, device=flag_gems.device) * 0.1
    b = torch.randn((K, N), dtype=dtype, device=flag_gems.device) * 0.1
    ref = torch.mm(utils.to_reference(a, True), utils.to_reference(b, True))
    out = flag_gems.mm(a, b)
    utils.gems_assert_close(out, ref, dtype, reduce_dim=K, atol=_mm_atol_base())


@pytest.mark.mm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MThreads TLE mm")
def test_mm_mthreads_wide_tle_graph_aba():
    """Capture and replay the runtime-M wide kernel with changed A/B data."""
    from flag_gems.runtime import torch_device_fn

    M, K, N = 2194, 1024, 1024
    dtype = torch.bfloat16
    a = torch.randn((M, K), dtype=dtype, device=flag_gems.device) * 0.1
    w = torch.randn((N, K), dtype=dtype, device=flag_gems.device) * 0.1
    b = w.t()
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    flag_gems.mm_out(a, b, out=out)
    torch_device_fn.synchronize()

    graph = torch_device_fn.MUSAGraph()
    with torch_device_fn.graph(graph):
        flag_gems.mm_out(a, b, out=out)

    a1, w1 = a.clone(), w.clone()
    a2 = torch.randn_like(a) * 0.1
    w2 = torch.randn_like(w) * 0.1
    for label, a_src, w_src in (
        ("A", a1, w1),
        ("B", a2, w2),
        ("A-again", a1, w1),
    ):
        a.copy_(a_src)
        w.copy_(w_src)
        out.fill_(float("nan"))
        graph.replay()
        torch_device_fn.synchronize()
        ref = (a.cpu().float() @ b.cpu().float()).to(dtype)
        torch.testing.assert_close(out.cpu(), ref, atol=2e-2, rtol=1e-2, msg=label)
