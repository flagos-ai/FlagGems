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

    utils.gems_assert_close(res_out, ref_out, torch.bfloat16, reduce_dim=K)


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


@pytest.mark.bmm_out
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_evas_bmm_out_shape_dtype_noncontig_overlap_and_alias(dtype):
    device = flag_gems.device
    torch.manual_seed(37)
    B, M, K, N = 4, 3, 6, 5
    a_cpu = torch.randn((B, M, K), dtype=dtype)
    b_cpu = torch.randn((B, K, N), dtype=dtype)
    ref = torch.bmm(a_cpu.float(), b_cpu.float()).to(dtype)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

    a = a_cpu.to(device)
    b = b_cpu.to(device)

    # Empty out.
    out_empty = torch.empty(0, dtype=dtype, device=device)
    assert flag_gems.bmm_out(a, b, out=out_empty) is out_empty
    assert out_empty.shape == (B, M, N)
    torch.testing.assert_close(out_empty.cpu(), ref, rtol=rtol, atol=atol)

    # Wrong-shaped (including broadcastable) out.
    for bad_shape in ((1, M, N), (B, 1, N), (2, 2)):
        out_wrong = torch.full(bad_shape, -2.0, dtype=dtype, device=device)
        assert flag_gems.bmm_out(a, b, out=out_wrong) is out_wrong
        assert out_wrong.shape == (B, M, N)
        torch.testing.assert_close(out_wrong.cpu(), ref, rtol=rtol, atol=atol)

    # Non-contiguous transposed out (MLA transpose(0, 1) and transpose(1, 2)).
    out_mla = torch.empty((M, B, N), dtype=dtype, device=device).transpose(0, 1)
    assert flag_gems.bmm_out(a, b, out=out_mla) is out_mla
    assert out_mla.stride() == (N, B * N, 1)
    torch.testing.assert_close(out_mla.cpu(), ref, rtol=rtol, atol=atol)

    out_t12 = torch.empty((B, N, M), dtype=dtype, device=device).transpose(1, 2)
    assert flag_gems.bmm_out(a, b, out=out_t12) is out_t12
    assert out_t12.stride() == (N * M, 1, M)
    torch.testing.assert_close(out_t12.cpu(), ref, rtol=rtol, atol=atol)

    # Non-contiguous strided slice out preserves untouched elements.
    canvas = torch.full((B * 2, M * 2, N * 2), -5.0, dtype=dtype, device=device)
    out_slice = canvas[::2, ::2, ::2]
    assert flag_gems.bmm_out(a, b, out=out_slice) is out_slice
    torch.testing.assert_close(out_slice.cpu(), ref, rtol=rtol, atol=atol)
    assert torch.equal(
        canvas[1::2].cpu(), torch.full((B, M * 2, N * 2), -5.0, dtype=dtype)
    )

    # Wrong dtype, wrong device, and 0-stride overlap rejection.
    wrong_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    out_bad_dtype = torch.empty((1, 2, 2), dtype=wrong_dtype, device=device)
    with pytest.raises(RuntimeError):
        flag_gems.bmm_out(a, b, out=out_bad_dtype)
    assert out_bad_dtype.shape == (1, 2, 2)

    out_cpu = torch.empty((1, 2, 2), dtype=dtype)
    with pytest.raises(RuntimeError):
        flag_gems.bmm_out(a, b, out=out_cpu)
    assert out_cpu.shape == (1, 2, 2)

    out_overlap = torch.zeros((1, M, N), dtype=dtype, device=device).expand(B, M, N)
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.bmm_out(a, b, out=out_overlap)

    # Aliased out=a (resizing), out=b (resizing), and square out=a (same-shape).
    a_alias = a.clone()
    assert flag_gems.bmm_out(a_alias, b, out=a_alias) is a_alias
    assert a_alias.shape == (B, M, N)
    torch.testing.assert_close(a_alias.cpu(), ref, rtol=rtol, atol=atol)

    b_alias = b.clone()
    assert flag_gems.bmm_out(a, b_alias, out=b_alias) is b_alias
    assert b_alias.shape == (B, M, N)
    torch.testing.assert_close(b_alias.cpu(), ref, rtol=rtol, atol=atol)

    sq_cpu = torch.randn((B, 4, 4), dtype=dtype)
    sq_ref = torch.bmm(sq_cpu.float(), sq_cpu.float()).to(dtype)
    sq = sq_cpu.to(device)
    assert flag_gems.bmm_out(sq, sq, out=sq) is sq
    torch.testing.assert_close(sq.cpu(), sq_ref, rtol=rtol, atol=atol)

    # Zero-dimension edge cases (K == 0 zeros output, B == 0 resizes empty).
    out_k0 = torch.full((B, M, N), 7.0, dtype=dtype, device=device)
    a_k0 = torch.empty((B, M, 0), dtype=dtype, device=device)
    b_k0 = torch.empty((B, 0, N), dtype=dtype, device=device)
    assert flag_gems.bmm_out(a_k0, b_k0, out=out_k0) is out_k0
    assert torch.equal(out_k0.cpu(), torch.zeros((B, M, N), dtype=dtype))

    out_b0 = torch.empty((2, 2, 2), dtype=dtype, device=device)
    a_b0 = torch.empty((0, M, K), dtype=dtype, device=device)
    b_b0 = torch.empty((0, K, N), dtype=dtype, device=device)
    assert flag_gems.bmm_out(a_b0, b_b0, out=out_b0) is out_b0
    assert out_b0.shape == (0, M, N)
