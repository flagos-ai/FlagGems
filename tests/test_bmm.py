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
import itertools
import os
import random

import numpy as np
import pytest
import torch
import triton

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .gemm_utils import GEMM_DTYPES, accuracy_dtype_cases, accuracy_shapes

BMNK_SHAPES = accuracy_shapes("bmm", cfg.QUICK_MODE)
MNK_SHAPES = list(dict.fromkeys(shape[1:] for shape in BMNK_SHAPES))


@pytest.mark.bmm
@pytest.mark.op_timeout(7200)
@pytest.mark.parametrize(
    "dtype, batch, M, N, K, b_column_major", accuracy_dtype_cases("bmm", cfg.QUICK_MODE)
)
def test_bmm(batch, M, N, K, b_column_major, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    mat1 = torch.randn((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = (
        torch.randn((batch, N, K), dtype=dtype, device=flag_gems.device).transpose(1, 2)
        if b_column_major
        else torch.randn((batch, K, N), dtype=dtype, device=flag_gems.device)
    )
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.bmm(ref_mat1, ref_mat2)
    res_out = flag_gems.bmm(mat1, mat2)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


@pytest.mark.bmm_out
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
def test_bmm_out(M, N, K, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    batch = 4
    mat1 = torch.randn((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((batch, K, N), dtype=dtype, device=flag_gems.device)
    out = torch.empty((batch, M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.bmm(ref_mat1, ref_mat2)
    flag_gems.bmm_out(mat1, mat2, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
FP8_W8A8_BLOCK_SCALE_BMM_SHAPES = [
    (2, 16, 32, 64),
    (4, 64, 64, 128),
    (2, 128, 128, 256),
    (2, 4, 64, 512),
    (2, 136, 128, 512),
    (2, 272, 256, 512),
]


def _is_fp8e4nv_supported():
    if flag_gems.bmm_w8a8_fp8.__module__.endswith("_mthreads.ops.bmm_w8a8_fp8"):
        return True
    if FP8_DTYPE is None:
        return False
    if flag_gems.vendor_name == "enflame":
        # GCU has no CUDA capability query; probe whether the backend can
        # allocate an fp8e4nv tensor instead.
        try:
            torch.zeros(1, dtype=FP8_DTYPE, device=flag_gems.device)
        except Exception:
            return False
        return True
    if flag_gems.device != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability()
    return major + minor / 10 >= 8.9


def _quantize_a_fp8_per_mk_block(A, block_m=128, block_k=128):
    fp8_info = torch.finfo(FP8_DTYPE)
    batch, M, K = A.shape
    num_m_blocks = (M + block_m - 1) // block_m
    num_k_blocks = (K + block_k - 1) // block_k
    padded_m = num_m_blocks * block_m
    padded_k = num_k_blocks * block_k
    A_for_scale = A
    if padded_m != M:
        A_for_scale = torch.cat(
            [
                A_for_scale,
                torch.zeros((batch, padded_m - M, K), dtype=A.dtype, device=A.device),
            ],
            dim=1,
        )
    if padded_k != K:
        A_for_scale = torch.cat(
            [
                A_for_scale,
                torch.zeros(
                    (batch, padded_m, padded_k - K),
                    dtype=A.dtype,
                    device=A.device,
                ),
            ],
            dim=2,
        )
    A_blocked = A_for_scale.reshape(
        batch, num_m_blocks, block_m, num_k_blocks, block_k
    ).float()
    scale = (A_blocked.abs().amax(dim=(2, 4)) / fp8_info.max).clamp(min=1e-8)
    A_fp8 = (
        (A_blocked / scale[:, :, None, :, None])
        .clamp(fp8_info.min, fp8_info.max)
        .to(FP8_DTYPE)
    )
    A_fp8 = A_fp8.reshape(batch, padded_m, padded_k)[:, :M, :K].contiguous()
    return A_fp8, scale.float().contiguous()


def _dequant_a_fp8_per_mk_block(A_fp8, A_scale, block_m=128, block_k=128):
    M = A_fp8.shape[1]
    K = A_fp8.shape[2]
    m_ids = torch.arange(M, device=A_fp8.device) // block_m
    k_ids = torch.arange(K, device=A_fp8.device) // block_k
    scale = A_scale.index_select(1, m_ids).index_select(2, k_ids)
    return A_fp8.float() * scale.float()


def _quantize_b_fp8_per_nk_block(B, block_n=128, block_k=128):
    fp8_info = torch.finfo(FP8_DTYPE)
    batch, K, N = B.shape
    num_k_blocks = (K + block_k - 1) // block_k
    num_n_blocks = (N + block_n - 1) // block_n
    padded_k = num_k_blocks * block_k
    padded_n = num_n_blocks * block_n
    B_for_scale = B
    if padded_k != K:
        B_for_scale = torch.cat(
            [
                B_for_scale,
                torch.zeros((batch, padded_k - K, N), dtype=B.dtype, device=B.device),
            ],
            dim=1,
        )
    if padded_n != N:
        B_for_scale = torch.cat(
            [
                B_for_scale,
                torch.zeros(
                    (batch, padded_k, padded_n - N),
                    dtype=B.dtype,
                    device=B.device,
                ),
            ],
            dim=2,
        )
    B_blocked = B_for_scale.reshape(
        batch, num_k_blocks, block_k, num_n_blocks, block_n
    ).float()
    scale = (B_blocked.abs().amax(dim=(2, 4)) / fp8_info.max).clamp(min=1e-8)
    B_fp8 = (
        (B_blocked / scale[:, :, None, :, None])
        .clamp(fp8_info.min, fp8_info.max)
        .to(FP8_DTYPE)
    )
    B_fp8 = B_fp8.reshape(batch, padded_k, padded_n)[:, :K, :N].contiguous()
    return B_fp8, scale.float().contiguous()


def _dequant_b_fp8_per_nk_block(B_fp8, B_scale, block_n=128, block_k=128):
    K = B_fp8.shape[1]
    N = B_fp8.shape[2]
    k_ids = torch.arange(K, device=B_fp8.device) // block_k
    n_ids = torch.arange(N, device=B_fp8.device) // block_n
    scale = B_scale.index_select(1, k_ids).index_select(2, n_ids)
    return B_fp8.float() * scale.float()


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    not _is_fp8e4nv_supported(),
    reason="FP8 BMM W8A8 block-scale requires CUDA fp8e4nv support",
)
@pytest.mark.parametrize("batch, M, N, K", FP8_W8A8_BLOCK_SCALE_BMM_SHAPES)
@pytest.mark.parametrize(
    "channel_wise",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not flag_gems.bmm_w8a8_fp8.__module__.endswith(
                    "_mthreads.ops.bmm_w8a8_fp8"
                ),
                reason="channel-wise FP8 BMM requires a registered implementation",
            ),
        ),
    ],
)
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize("column_major", [False, True])
def test_bmm_w8a8_fp8(batch, M, N, K, channel_wise, use_out, column_major):
    if flag_gems.vendor_name == "enflame" and cfg.TO_CPU:
        pytest.skip(
            "enflame GCU with --ref cpu: the reference leg stays on device "
            "while gems_assert_close moves only the result to CPU"
        )
    torch.manual_seed(0)
    A = torch.randn((batch, M, K), dtype=torch.bfloat16, device=flag_gems.device)
    B = torch.randn((batch, K, N), dtype=torch.bfloat16, device=flag_gems.device)
    block_m, block_n, block_k = (1, 1, K) if channel_wise else (128, 128, 128)
    A_fp8, A_scale = _quantize_a_fp8_per_mk_block(A, block_m, block_k)
    B_fp8, B_scale = _quantize_b_fp8_per_nk_block(B, block_n, block_k)
    if column_major:
        B_fp8 = B_fp8.transpose(1, 2).contiguous().transpose(1, 2)
    A_dequant = _dequant_a_fp8_per_mk_block(A_fp8, A_scale, block_m, block_k)
    B_dequant = _dequant_b_fp8_per_nk_block(B_fp8, B_scale, block_n, block_k)

    ref_A = utils.to_reference(A_dequant)
    ref_B = utils.to_reference(B_dequant)
    ref_out = torch.bmm(ref_A, ref_B).to(torch.bfloat16)
    out = torch.empty_like(ref_out, device=A_fp8.device) if use_out else None
    res_out = flag_gems.bmm_w8a8_fp8(
        A_fp8,
        B_fp8,
        A_scale,
        B_scale,
        block_size=(block_m, block_n, block_k),
        out=out,
    )

    utils.gems_assert_close(res_out, ref_out, torch.bfloat16, reduce_dim=K)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA FP8 panel GEMV")
@pytest.mark.parametrize("column_major, n", [(True, 772), (False, 772), (True, 4096)])
def test_bmm_w8a8_fp8_channel_panel_cancellation(column_major, n):
    backend = inspect.getmodule(flag_gems.bmm_w8a8_fp8)
    if not getattr(
        backend, "_MP31_FAST_PATHS", False
    ) or torch.musa.get_device_capability(flag_gems.device) != (3, 1):
        pytest.skip("Requires the MP31 panel kernel")

    # The first panel loses two small products when the large terms cancel.
    # The second panel keeps the final dot nonzero, masking that cancellation.
    k = 4096
    a = torch.zeros((2, 1, k))
    b = torch.zeros((2, n, k))
    a[:, :, :4] = torch.tensor([448.0, 0.0625, 448.0, 0.0625])
    b[:, :, :4] = torch.tensor([448.0, 0.0625, -448.0, 0.0625])
    a[0, 0, 256] = 0.25
    b[0, :, 256] = 0.25
    b[:, 1::4, 256] = 0
    # Larger opposing panels also leave a nonzero residual. In the second
    # pair of inputs this gives (1/128 + 2.03125 - 2) * 4 = 0.15625.
    a[1, 0, 256] = 1.25
    a[1, 0, 512] = 1
    b[1, 0::4, 256] = 1.625
    b[1, 0::4, 512] = -2
    a[1, 0, 768] = a[1, 0, 1024] = 1
    b[1, 1::4, 768] = 128
    b[1, 1::4, 1024] = -128
    b[:, 2::4] = 0
    b[:, 3::4, 0] = float("nan")
    a = a.to(torch.float8_e4m3fn).to(flag_gems.device)
    b = b.to(torch.float8_e4m3fn).to(flag_gems.device).transpose(1, 2)
    if not column_major:
        b = b.contiguous()
    sa = torch.full((1, 1, 1), 2.0, device=a.device)
    sb = torch.full((1, 1, n), 2.0, device=a.device)

    # Change each input address separately without changing shape or layout.
    for i, j in ((0, 0), (0, 1), (1, 1), (0, 0)):
        x, w = a[i : i + 1], b[j : j + 1]
        actual = flag_gems.bmm_w8a8_fp8(x, w, sa, sb, block_size=(1, 1, k))
        expected = (torch.bmm(x.cpu().double(), w.cpu().double()) * 4).bfloat16()
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads",
    reason="MUSA channel-wise FP8 Graph regression",
)
@pytest.mark.parametrize(
    "batch, M, N, K",
    [
        (2, 16, 32, 64),
        (2, 128, 128, 256),
        (2, 4, 1024, 4096),
        (1, 8, 1024, 4096),
        (1, 16, 1024, 4096),
        (3, 64, 1024, 4096),
        (1, 1, 768, 4096),
        (1, 1, 1024, 4096),
        (1, 1, 1536, 4096),
        (1, 1, 1792, 4096),
        (1, 1, 4096, 4096),
        (1, 128, 1024, 4096),
        (2, 128, 1024, 4096),
        (1, 512, 1024, 2048),
        (4, 512, 1024, 2048),
        (8, 512, 512, 1024),
        (1, 200, 1024, 4096),
        (1, 64, 1024, 8192),
        (1, 384, 1024, 4096),
        (2, 496, 1024, 2048),
        (2, 8193, 4096, 512),
        (2, 448, 4097, 256),
    ],
)
def test_bmm_w8a8_fp8_channel_graph(batch, M, N, K):
    torch.manual_seed(0)

    def inputs():
        a = torch.randn((batch, M, K), dtype=torch.bfloat16, device=flag_gems.device)
        b = torch.randn((batch, K, N), dtype=torch.bfloat16, device=flag_gems.device)
        qa, sa = _quantize_a_fp8_per_mk_block(a, 1, K)
        qb, sb = _quantize_b_fp8_per_nk_block(b, 1, K)
        return qa, qb.transpose(1, 2).contiguous().transpose(1, 2), sa, sb

    a, b, sa, sb = inputs()
    out = torch.empty((batch, M, N), dtype=torch.bfloat16, device=a.device)

    def call():
        return flag_gems.bmm_w8a8_fp8(a, b, sa, sb, block_size=(1, 1, K), out=out)

    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        call()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            for _ in range(32):
                result = call()
    torch.musa.current_stream().wait_stream(stream)
    assert result is out
    for _ in range(3):
        for target, updated in zip((a, b, sa, sb), inputs()):
            target.copy_(updated)
        out.fill_(float("nan"))
        for _ in range(20):
            graph.replay()
        torch.musa.synchronize()
        expected = (
            torch.bmm(a.cpu().float(), b.cpu().float()) * sa.cpu() * sb.cpu()
        ).to(torch.bfloat16)
        utils.gems_assert_close(out.cpu(), expected, torch.bfloat16, reduce_dim=K)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MUSA channel-wise FP8 layouts"
)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("k", [128, 4097])
@pytest.mark.parametrize("padded_inputs", [False, True])
@pytest.mark.parametrize("strided_out", [False, True])
def test_bmm_w8a8_fp8_channel_layouts(batch, k, padded_inputs, strided_out):
    torch.manual_seed(23)
    m, n = 33, 80
    pitch = k + 16 if padded_inputs else k
    a = torch.randn((batch, m, pitch), device=flag_gems.device).to(FP8_DTYPE)
    b = torch.randn((batch, n, pitch), device=flag_gems.device).to(FP8_DTYPE)
    a = a[:, :, :k]
    b = b[:, :, :k].transpose(1, 2)
    sa = torch.rand((batch, m * 2, 1), device=a.device)[:, ::2, :]
    sb = torch.rand((batch, 1, n * 3), device=a.device)[:, :, ::3]
    width = n * 2 if strided_out else n
    storage = torch.empty((batch, m, width), dtype=torch.bfloat16, device=a.device)
    out = storage[:, :, ::2] if strided_out else storage
    expected = (torch.bmm(a.cpu().float(), b.cpu().float()) * sa.cpu() * sb.cpu()).to(
        out.dtype
    )
    actual = flag_gems.bmm_w8a8_fp8(a, b, sa, sb, block_size=(1, 1, k), out=out)
    assert actual is out
    utils.gems_assert_close(actual.cpu(), expected, out.dtype, reduce_dim=k)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA FP8 layouts")
@pytest.mark.parametrize(
    "operand,m,out_dtype",
    [
        (name, 17, dtype)
        for name in ("a", "b", "sa", "sb", "out")
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
    ]
    + [("sb", 1, torch.bfloat16), ("out", 1, torch.bfloat16)],
)
def test_bmm_w8a8_fp8_large_stride(operand, m, out_dtype):
    # Small logical tensors reach element offset 2**31 without a huge GEMM.
    n, k = 33, 32
    device = flag_gems.device
    shapes = {
        "a": (1, m, k),
        "b": (1, k, n),
        "sa": (1, m, 1),
        "sb": (1, 1, n),
        "out": (1, m, n),
    }
    strides = {
        "a": (0, 1 << 27, 1),
        "b": (0, 1, 1 << 26),
        "sa": (0, 1 << 27, 1),
        "sb": (0, 1, 1 << 26),
        "out": (0, 1, 1 << 26),
    }
    tensors = {}
    for name, shape in shapes.items():
        dtype = (
            FP8_DTYPE
            if name in ("a", "b")
            else (out_dtype if name == "out" else torch.float32)
        )
        if name == operand:
            tensors[name] = torch.empty_strided(
                shape, strides[name], dtype=dtype, device=device
            )
        else:
            tensors[name] = torch.empty(shape, dtype=dtype, device=device)
        if name != "out":
            value = 0.5 if name == "sa" else 1.0
            tensors[name].copy_(torch.full(shape, value, device=device).to(dtype))
    actual = flag_gems.bmm_w8a8_fp8(
        tensors["a"],
        tensors["b"],
        tensors["sa"],
        tensors["sb"],
        block_size=(1, 1, k),
        out_dtype=out_dtype,
        out=tensors["out"],
    )
    assert actual is tensors["out"]
    torch.testing.assert_close(
        actual.cpu().float(), torch.full((1, m, n), 16.0), rtol=0, atol=0
    )


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA FP8 Graph paths")
@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize(
    "input_dtype,out_dtype,m,n,k",
    [
        (i, o, 17, 33, 128)
        for i in (torch.float8_e4m3fn, torch.float8_e5m2)
        for o in (torch.bfloat16, torch.float16, torch.float32)
    ]
    + [
        (FP8_DTYPE, torch.float8_e4m3fn, 17, 33, 128),
        (FP8_DTYPE, torch.float8_e5m2, 17, 33, 128),
        (FP8_DTYPE, torch.bfloat16, 1, 32, 32),
        (FP8_DTYPE, torch.bfloat16, 2, 32, 32),
        (FP8_DTYPE, torch.bfloat16, 2048, 256, 1024),
        (FP8_DTYPE, torch.bfloat16, 256, 4096, 256),
        (FP8_DTYPE, torch.bfloat16, 384, 1024, 4096),
        (FP8_DTYPE, torch.bfloat16, 15, 32, 32),
        (FP8_DTYPE, torch.bfloat16, 16, 31, 32),
        (FP8_DTYPE, torch.bfloat16, 16, 32, 31),
    ],
)
def test_bmm_w8a8_fp8_dispatch_graph(
    input_dtype, out_dtype, m, n, k, portable, monkeypatch
):
    import importlib

    module = importlib.import_module(
        "flag_gems.runtime.backend._mthreads.ops.bmm_w8a8_fp8"
    )
    if portable:
        monkeypatch.setattr(module, "_VALIDATED_TME_COMPILER", False)
    torch.manual_seed(31)
    a = torch.randn((2, m, k), device=flag_gems.device).to(input_dtype)
    b = torch.randn((2, n, k), device=a.device).to(input_dtype).transpose(1, 2)
    sa = torch.full((2, m, 1), 0.5, device=a.device)
    sb = torch.full((2, 1, n), 0.75, device=a.device)
    out = torch.empty((2, m, n), dtype=out_dtype, device=a.device)

    def call():
        return flag_gems.bmm_w8a8_fp8(
            a, b, sa, sb, block_size=(1, 1, k), out_dtype=out_dtype, out=out
        )

    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(stream):
        call()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            result = call()
    torch.musa.current_stream().wait_stream(stream)
    assert result is out
    for _ in range(2):
        a.copy_(torch.randn(a.shape, device=a.device).to(input_dtype))
        sa.mul_(0.5)
        out.fill_(float("nan"))
        for _ in range(5):
            graph.replay()
        torch.musa.synchronize()
        expected = (
            torch.bmm(a.cpu().float(), b.cpu().float()) * sa.cpu() * sb.cpu()
        ).to(out_dtype)
        utils.gems_assert_close(out.cpu(), expected, out_dtype, reduce_dim=k)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA FP8 empty inputs")
@pytest.mark.parametrize(
    "batch,m,n,k", [(0, 17, 33, 32), (2, 0, 33, 32), (2, 17, 0, 32), (2, 17, 33, 0)]
)
def test_bmm_w8a8_fp8_empty_channel(batch, m, n, k):
    a = torch.empty((batch, m, k), dtype=FP8_DTYPE, device=flag_gems.device)
    b = torch.empty((batch, k, n), dtype=FP8_DTYPE, device=a.device)
    sa = torch.ones((batch, m, 1), device=a.device)
    sb = torch.ones((batch, 1, n), device=a.device)
    out = flag_gems.bmm_w8a8_fp8(a, b, sa, sb, block_size=(1, 1, k))
    torch.testing.assert_close(
        out.cpu(), torch.zeros((batch, m, n), dtype=torch.bfloat16), rtol=0, atol=0
    )


EMPTY_BMM_SHAPES = [
    shape for shape in itertools.product((0, 2), (0, 3), (0, 5), (0, 4)) if 0 in shape
]


@pytest.mark.bmm
@pytest.mark.parametrize("batch, M, N, K", EMPTY_BMM_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_bmm_empty_dimensions(batch, M, N, K, dtype):
    mat1 = torch.empty((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.empty((batch, K, N), dtype=dtype, device=flag_gems.device)
    expected = torch.bmm(mat1.cpu(), mat2.cpu())

    result = flag_gems.bmm(mat1, mat2)

    assert result.shape == expected.shape
    assert result.dtype == dtype
    assert result.device == mat1.device
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.bmm_out
@pytest.mark.parametrize("batch, M, N, K", EMPTY_BMM_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_bmm_out_empty_dimensions(batch, M, N, K, dtype, strided):
    mat1 = torch.empty((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.empty((batch, K, N), dtype=dtype, device=flag_gems.device)
    expected = torch.bmm(mat1.cpu(), mat2.cpu())
    shape = (batch, M, 2 * N + 1) if strided else (batch, M, N)
    storage = torch.full(shape, float("nan"), dtype=dtype, device=flag_gems.device)
    out = storage[..., 1::2] if strided else storage
    expected_storage = torch.full(shape, float("nan"), dtype=dtype)
    expected_out = expected_storage[..., 1::2] if strided else expected_storage
    expected_out.copy_(expected)
    strides, offset = out.stride(), out.storage_offset()

    result = flag_gems.bmm_out(mat1, mat2, out=out)

    assert result is out
    assert out.shape == expected.shape
    assert out.dtype == dtype
    assert out.device == mat1.device
    assert out.stride() == strides
    assert out.storage_offset() == offset
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        storage.cpu(), expected_storage, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.bmm
@pytest.mark.bmm_out
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        ((0, 0, 4), (2, 4, 5)),
        ((2, 0, 4), (2, 3, 5)),
    ],
)
def test_bmm_empty_dimensions_reject_mismatch(a_shape, b_shape, use_out):
    mat1 = torch.empty(a_shape, device=flag_gems.device)
    mat2 = torch.empty(b_shape, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="incompatible matrix dimensions"):
        if use_out:
            out = torch.empty(
                (a_shape[0], a_shape[1], b_shape[2]), device=flag_gems.device
            )
            flag_gems.bmm_out(mat1, mat2, out=out)
        else:
            flag_gems.bmm(mat1, mat2)


@pytest.mark.bmm
def test_bmm_empty_inner_dimension():
    a = torch.empty((2, 3, 0), device=flag_gems.device)
    b = torch.empty((2, 0, 5), device=flag_gems.device)
    actual = flag_gems.bmm(a, b)
    utils.gems_assert_equal(actual.cpu(), torch.bmm(a.cpu(), b.cpu()))


@pytest.mark.bmm_out
@pytest.mark.parametrize("layout", ["resize", "strided", "alias"])
def test_bmm_out_preserves_selected_storage(layout):
    values = torch.arange(18, device=flag_gems.device, dtype=torch.float32)
    a = values.reshape(2, 3, 3) / 8
    b = a.transpose(-1, -2) + 1
    expected = torch.bmm(a.cpu(), b.cpu())
    if layout == "resize":
        out = torch.empty(0, device=flag_gems.device)
    elif layout == "alias":
        out = a
    else:
        backing = torch.full((2, 3, 7), 123.0, device=flag_gems.device)
        out = backing[..., 1::2]
    actual = flag_gems.bmm_out(a, b, out=out)
    assert actual is out
    utils.gems_assert_equal(out.cpu(), expected)
    if layout == "strided":
        assert torch.all(backing[..., ::2].cpu() == 123)


@pytest.mark.bmm_out
def test_bmm_rejects_out_of_incompatible_dtype():
    a = torch.ones((2, 2, 2), device=flag_gems.device)
    out = torch.full((2, 2, 2), 9.0, dtype=torch.float16, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.bmm_out(a, a, out=out)
    utils.gems_assert_equal(out.cpu(), torch.full(out.shape, 9.0, dtype=out.dtype))


@pytest.mark.bmm
@pytest.mark.parametrize("batch", [65535, 65536, 65537])
def test_bmm_launch_grid_above_z_limit(batch):
    a = torch.full((batch, 1, 1), 2.0, device=flag_gems.device)
    b = torch.full((batch, 1, 1), 3.0, device=flag_gems.device)
    expected = torch.bmm(a.cpu(), b.cpu())
    utils.gems_assert_equal(flag_gems.bmm(a, b).cpu(), expected)


@pytest.mark.bmm
@pytest.mark.bmm_out
@pytest.mark.parametrize("with_out", [False, True])
def test_bmm_preserves_backend_keyword_arguments(with_out):
    a = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    b = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    expected = torch.bmm(a, b)
    function = flag_gems.bmm_out if with_out else flag_gems.bmm
    operands = tuple(inspect.signature(function).parameters)[:2]
    arguments = dict(zip(operands, (a.to(flag_gems.device), b.to(flag_gems.device))))
    if with_out:
        out = torch.empty_like(expected, device=flag_gems.device)
        arguments["out"] = out
    actual = function(**arguments)
    if with_out:
        assert actual is out
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.bmm
@pytest.mark.bmm_out
@pytest.mark.parametrize("with_out", [False, True])
def test_mthreads_bmm_large_batch_routes_to_flattened_fma(monkeypatch, with_out):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("Moore Threads SQMMA grid limits are specific to this backend")

    import importlib

    entry = flag_gems.bmm_out if with_out else flag_gems.bmm
    backend = importlib.import_module(inspect.unwrap(entry).__module__)
    assert backend.__name__.endswith("_mthreads.ops.bmm")
    batch, m, n, k = 65_537, 128, 16, 16
    a = torch.ones((batch, m, k), dtype=torch.float16, device=flag_gems.device)
    b = torch.ones((batch, k, n), dtype=a.dtype, device=a.device)
    assert backend.is_sqmma_compatible(a[:65_535], b[:65_535], n, k)
    assert not backend.is_sqmma_compatible(a, b, n, k)

    calls = []
    original = backend.bmm_fma

    def record_fma(*args, **kwargs):
        calls.append("fma")
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "bmm_fma", record_fma)
    if with_out:
        out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
        result = flag_gems.bmm_out(a, b, out=out)
        assert result is out
    else:
        result = flag_gems.bmm(a, b)
    assert calls == ["fma"]
    assert torch.all(result == k).item()


@pytest.mark.bmm_out
@pytest.mark.parametrize("shape", [(0, 3, 5), (2, 0, 5), (2, 3, 0)])
def test_bmm_empty_expanded_output(shape):
    batch, m, n = shape
    a = torch.empty((batch, m, 4), device=flag_gems.device)
    b = torch.empty((batch, 4, n), device=flag_gems.device)
    out = torch.empty((batch, 1 if m else 0, n), device=a.device).expand(shape)
    before = (out.shape, out.stride(), out.storage_offset())
    result = flag_gems.bmm_out(a, b, out=out)
    assert result is out
    assert (out.shape, out.stride(), out.storage_offset()) == before
    utils.gems_assert_equal(out, torch.bmm(a.cpu(), b.cpu()))


@pytest.fixture
def hopper_tf32(monkeypatch):
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.major != 9
        or props.multi_processor_count != 132
        or triton.__version__ not in ("3.2.0", "3.6.0", "3.7.1")
    ):
        pytest.skip("requires validated H100 stack")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)


def _attention_reference(x):
    ref = utils.to_reference(x)
    if not cfg.TO_CPU:
        return ref
    # CPU bmm has no TF32 mode. Round the finite test inputs to 11 significant
    # bits independently of the kernel, then accumulate in double precision.
    mantissa, exponent = torch.frexp(ref.double())
    return torch.ldexp(torch.round(mantissa * 2048), exponent - 11)


@pytest.mark.bmm
def test_hopper_attention_product(caplog, hopper_tf32):
    from flag_gems.runtime.backend._nvidia.hopper.ops.bmm import (
        try_attention_product as fn,
    )

    d = flag_gems.device
    q = torch.randn(8, 1025, 64, device=d)
    k = torch.randn_like(q).transpose(1, 2)
    assert fn(q, k) is not None
    assert fn(q[:, :1024], k[:, :, :1024]) is None
    s = flag_gems.bmm(q, k)
    ref_s = torch.bmm(_attention_reference(q), _attention_reference(k))
    utils.gems_assert_close(s, ref_s, torch.float32, reduce_dim=64)
    v = q.clone()
    ref_av = torch.bmm(_attention_reference(s), _attention_reference(v))
    utils.gems_assert_close(flag_gems.bmm(s, v), ref_av, torch.float32, reduce_dim=1025)
    output = torch.full_like(v, float("nan"))
    ver = output._version
    assert fn(s, v, out=output) is output
    assert output._version == ver + 1
    utils.gems_assert_close(output, ref_av, torch.float32, reduce_dim=1025)
    output.fill_(float("nan"))
    ver = output._version
    caplog.clear()
    with caplog.at_level("DEBUG"):
        assert torch.bmm(s, v, out=output) is output
    if os.getenv("FLAGGEMS_REPRO_MODE") == "flag_gems_dispatch":
        assert "GEMS_NVIDIA_HOPPER BMM_OUT" in caplog.messages
    assert output._version == ver + 1
    utils.gems_assert_close(output, ref_av, torch.float32, reduce_dim=1025)
    snapshot = v.clone()
    assert fn(s, v, out=v) is None and torch.equal(v, snapshot)
    assert fn(s, v, out=output[:, :-1]) is None
    assert fn(s, v, out=output.detach().requires_grad_()) is None
    assert fn(s, v.detach().requires_grad_()) is None
    torch.backends.cuda.matmul.allow_tf32 = False
    assert fn(q, k) is None


@pytest.mark.bmm
def test_hopper_shared_projection(hopper_tf32):
    from flag_gems.runtime.backend._nvidia.hopper.ops.bmm import (
        try_shared_projection as fn,
    )

    d = flag_gems.device
    x = torch.randn(8, 128, 1024, device=d).transpose(0, 1)
    w = torch.randn(3072, 1024, device=d).T.expand(128, -1, -1)
    assert fn(x, w) is not None
    assert fn(x, w.detach().requires_grad_()) is None
    ref_w = utils.to_reference(w[0]).expand_as(w)
    for u in [x, x.contiguous()]:
        u = u.detach().requires_grad_()
        y = flag_gems.bmm(u, w)
        ref_u = utils.to_reference(u)
        ref = torch.bmm(ref_u, ref_w)
        utils.gems_assert_close(y, ref, torch.float32, reduce_dim=1024)
        g = torch.randn_like(y)
        utils.gems_assert_close(
            torch.autograd.grad(y, u, g)[0],
            torch.autograd.grad(ref, ref_u, utils.to_reference(g))[0],
            torch.float32,
            reduce_dim=3072,
        )


@pytest.mark.bmm
@pytest.mark.skipif(
    os.getenv("FLAGGEMS_TEST_LARGE_BMM") != "1",
    reason="opt in on an idle GPU with at least 11 GiB free",
)
def test_bmm_large_batch_stride():
    # A constant input makes the reduced weight gradient exact across the boundary.
    batch = 704
    device = flag_gems.device
    w = torch.ones((3072, 1024), device=device, requires_grad=True)
    a = torch.ones((14, batch, 1024), device=device).transpose(0, 1).requires_grad_()
    y = flag_gems.bmm(a, w.T.expand(batch, -1, -1))
    dx, dw = torch.autograd.grad(y, (a, w), torch.ones_like(y))
    assert torch.all(dx == 3072)
    assert torch.all(dw == batch * 14)


@pytest.mark.bmm
@pytest.mark.bmm_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon complex bmm support"
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_hygon_bmm_complex_forward_backward_and_conj_out(dtype):
    if dtype == torch.complex128 and torch.float64 not in utils.ALL_FLOAT_DTYPES:
        pytest.skip("FP64 not supported on this backend")
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64

    # 1x1 Wirtinger backward contract: A=1+2j, B=3+4j, grad=1 -> dA=3-4j, dB=1-2j.
    a1_cpu = torch.tensor([[[1.0 + 2.0j]]], dtype=dtype, requires_grad=True)
    b1_cpu = torch.tensor([[[3.0 + 4.0j]]], dtype=dtype, requires_grad=True)
    g1_cpu = torch.tensor([[[1.0 + 0.0j]]], dtype=dtype)
    ref_c1 = torch.bmm(a1_cpu, b1_cpu)
    ref_da1, ref_db1 = torch.autograd.grad(ref_c1, (a1_cpu, b1_cpu), g1_cpu)

    a1 = a1_cpu.detach().to(flag_gems.device).requires_grad_(True)
    b1 = b1_cpu.detach().to(flag_gems.device).requires_grad_(True)
    g1 = g1_cpu.to(flag_gems.device)
    res_c1 = flag_gems.bmm(a1, b1)
    res_da1, res_db1 = torch.autograd.grad(res_c1, (a1, b1), g1)
    torch.testing.assert_close(res_c1.cpu(), ref_c1.detach())
    torch.testing.assert_close(res_da1.cpu(), ref_da1)
    torch.testing.assert_close(res_db1.cpu(), ref_db1)

    # Multi-batch contiguous + non-contiguous forward/backward.
    torch.manual_seed(0)
    a_base = torch.complex(
        torch.randn((2, 6, 4), dtype=real_dtype),
        torch.randn((2, 6, 4), dtype=real_dtype),
    )
    b_base = torch.complex(
        torch.randn((2, 6, 5), dtype=real_dtype),
        torch.randn((2, 6, 5), dtype=real_dtype),
    )
    for noncontig in (False, True):
        a_ref_in = (
            (a_base.transpose(1, 2) if noncontig else a_base[:, :4, :].contiguous())
            .detach()
            .requires_grad_(True)
        )
        b_ref_in = (
            (b_base if noncontig else b_base[:, :4, :].contiguous())
            .detach()
            .requires_grad_(True)
        )
        ref_out = torch.bmm(a_ref_in, b_ref_in)
        g_cpu = torch.complex(
            torch.randn(ref_out.shape, dtype=real_dtype),
            torch.randn(ref_out.shape, dtype=real_dtype),
        )
        ref_da, ref_db = torch.autograd.grad(ref_out, (a_ref_in, b_ref_in), g_cpu)

        a_dev_base = a_base.to(flag_gems.device)
        b_dev_base = b_base.to(flag_gems.device)
        a_dev = (
            (
                a_dev_base.transpose(1, 2)
                if noncontig
                else a_dev_base[:, :4, :].contiguous()
            )
            .detach()
            .requires_grad_(True)
        )
        b_dev = (
            (b_dev_base if noncontig else b_dev_base[:, :4, :].contiguous())
            .detach()
            .requires_grad_(True)
        )
        res_out = flag_gems.bmm(a_dev, b_dev)
        res_da, res_db = torch.autograd.grad(
            res_out, (a_dev, b_dev), g_cpu.to(flag_gems.device)
        )
        tol = 1e-3 if dtype == torch.complex64 else 1e-10
        torch.testing.assert_close(res_out.cpu(), ref_out.detach(), rtol=tol, atol=tol)
        torch.testing.assert_close(res_da.cpu(), ref_da, rtol=tol, atol=tol)
        torch.testing.assert_close(res_db.cpu(), ref_db, rtol=tol, atol=tol)

    # Conjugated output buffer alias preservation: out=buffer.conj().
    tol = 1e-3 if dtype == torch.complex64 else 1e-10
    buf_cpu = torch.zeros((2, 4, 5), dtype=dtype)
    ref_conj_out = buf_cpu.conj()
    a_nc = a_base.transpose(1, 2).detach()
    b_nc = b_base.detach()
    torch.bmm(a_nc, b_nc, out=ref_conj_out)

    buf_dev = torch.zeros((2, 4, 5), dtype=dtype, device=flag_gems.device)
    conj_out = buf_dev.conj()
    ret = flag_gems.bmm_out(
        a_nc.to(flag_gems.device), b_nc.to(flag_gems.device), out=conj_out
    )
    assert ret is conj_out
    assert conj_out.data_ptr() == buf_dev.data_ptr()
    torch.testing.assert_close(conj_out.cpu(), ref_conj_out, rtol=tol, atol=tol)
    torch.testing.assert_close(buf_dev.cpu(), buf_cpu, rtol=tol, atol=tol)
