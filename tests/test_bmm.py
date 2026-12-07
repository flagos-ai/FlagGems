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

import itertools
import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .gemm_utils import GEMM_DTYPES, accuracy_dtype_cases, accuracy_shapes

BMNK_SHAPES = accuracy_shapes("bmm", cfg.QUICK_MODE)
MNK_SHAPES = list(dict.fromkeys(shape[1:] for shape in BMNK_SHAPES))


@pytest.mark.bmm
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
]


def _is_fp8e4nv_supported():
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
def test_bmm_w8a8_fp8(batch, M, N, K):
    torch.manual_seed(0)
    A = torch.randn((batch, M, K), dtype=torch.bfloat16, device=flag_gems.device)
    B = torch.randn((batch, K, N), dtype=torch.bfloat16, device=flag_gems.device)
    A_fp8, A_scale = _quantize_a_fp8_per_mk_block(A)
    B_fp8, B_scale = _quantize_b_fp8_per_nk_block(B)
    A_dequant = _dequant_a_fp8_per_mk_block(A_fp8, A_scale)
    B_dequant = _dequant_b_fp8_per_nk_block(B_fp8, B_scale)

    ref_out = torch.bmm(A_dequant, B_dequant).to(torch.bfloat16)
    res_out = flag_gems.bmm_w8a8_fp8(A_fp8, B_fp8, A_scale, B_scale)

    utils.gems_assert_close(
        res_out, utils.to_reference(ref_out), torch.bfloat16, reduce_dim=K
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
    "a_shape, b_shape, message",
    [
        ((0, 0, 4), (2, 4, 5), "Batch dim mismatch"),
        ((2, 0, 4), (2, 3, 5), "K dim mismatch"),
    ],
)
def test_bmm_empty_dimensions_reject_mismatch(a_shape, b_shape, message, use_out):
    mat1 = torch.empty(a_shape, device=flag_gems.device)
    mat2 = torch.empty(b_shape, device=flag_gems.device)
    with pytest.raises(AssertionError, match=message):
        if use_out:
            out = torch.empty(
                (a_shape[0], a_shape[1], b_shape[2]), device=flag_gems.device
            )
            flag_gems.bmm_out(mat1, mat2, out=out)
        else:
            flag_gems.bmm(mat1, mat2)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia"
    or not flag_gems.bmm_w8a8_fp8.__module__.endswith("hopper.ops.bmm_w8a8_fp8"),
    reason="requires registered Hopper channel-wise FP8 BMM backend",
)
@pytest.mark.parametrize(
    "batch,m,n,k",
    [
        (1, 1, 64, 4096),
        (2, 33, 65, 129),
        (4, 128, 128, 1280),
        (1, 448, 1024, 256),
        (1, 1025, 144, 256),
        (2, 3, 16, 0),
        (0, 3, 16, 32),
    ],
)
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "act_dtype,weight_dtype",
    [
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.float8_e5m2),
        (torch.float8_e5m2, torch.float8_e5m2),
    ],
)
def test_bmm_w8a8_fp8_channel(batch, m, n, k, use_out, act_dtype, weight_dtype):
    torch.manual_seed(0)
    device = flag_gems.device
    activation = torch.randn(batch, m, k, device=device).to(act_dtype)
    weight = torch.randn(batch, n, k, device=device).to(weight_dtype).transpose(1, 2)
    # Exercise column/row-major weights and strided channel scales.
    if use_out:
        weight = weight.contiguous()
    row_scale = torch.rand(batch, 2 * m, 1, device=device)[:, ::2]
    col_scale = torch.rand(batch, 1, 2 * n, device=device)[:, :, ::2]
    out_dtype = torch.float16 if act_dtype == torch.float8_e5m2 else torch.bfloat16
    out = (
        torch.empty(batch, n, m, device=device, dtype=out_dtype).transpose(1, 2)
        if use_out
        else None
    )
    actual = flag_gems.bmm_w8a8_fp8(
        activation,
        weight,
        row_scale,
        col_scale,
        block_size=(1, 1, k),
        out_dtype=out_dtype,
        out=out,
    )
    ref = (
        torch.bmm(activation.cpu().float(), weight.cpu().float())
        * row_scale.cpu()
        * col_scale.cpu()
    ).to(out_dtype)
    if use_out:
        assert actual is out
    utils.gems_assert_close(actual.cpu(), ref, out_dtype, reduce_dim=k)


@pytest.mark.bmm_w8a8_fp8
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia"
    or not flag_gems.bmm_w8a8_fp8.__module__.endswith("hopper.ops.bmm_w8a8_fp8"),
    reason="requires registered Hopper channel-wise FP8 BMM backend",
)
@pytest.mark.parametrize(
    "batch,m,n,k",
    [
        (1, 1024, 1024, 1024),
        (1, 1028, 1024, 1024),
        (1, 2048, 1024, 1024),
        (1, 3076, 1024, 1024),
        (2, 1025, 1024, 1024),
        (2, 1028, 1024, 1024),
        (1, 2048, 2112, 512),
        (2, 2049, 2112, 512),
    ],
)
def test_bmm_w8a8_fp8_channel_cooperative(batch, m, n, k):
    torch.manual_seed(0)
    device = flag_gems.device
    activation = torch.randn(batch, m, k, device=device).to(torch.float8_e4m3fn)
    weight = (
        torch.randn(batch, n, k, device=device).to(torch.float8_e4m3fn).transpose(1, 2)
    )
    row_scale = torch.rand(batch, m, 1, device=device)
    col_scale = torch.rand(batch, 1, n, device=device)
    actual = flag_gems.bmm_w8a8_fp8(
        activation,
        weight,
        row_scale,
        col_scale,
        block_size=(1, 1, k),
        out_dtype=torch.bfloat16,
    )
    # Clone scale slices to preserve 16-byte alignment for cuBLASLt when M % 4 != 0.
    ref = torch.stack(
        [
            torch._scaled_mm(
                activation[idx],
                weight[idx],
                row_scale[idx].clone(),
                col_scale[idx].clone(),
                out_dtype=torch.bfloat16,
            )
            for idx in range(batch)
        ]
    )
    utils.gems_assert_close(
        actual, utils.to_reference(ref), torch.bfloat16, reduce_dim=k
    )
