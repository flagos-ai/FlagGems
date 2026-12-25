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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# Shapes copied from the worktree shared BLAS tests for matmul-style coverage.
MNK_SHAPES = [
    (1, 1, 32),
    (15, 160, 1024),
    (495, 5333, 71),
]


def make_out(M, N, dtype, is_contiguous):
    if is_contiguous:
        return torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    return torch.empty((N, M), dtype=dtype, device=flag_gems.device).t()


@pytest.mark.matmuladd
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmuladd(M, N, K, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip(
            "Issue #3794: Skipping fp32 matmuladd test on TsingMicro because "
            "TX81 does not support fp32 dot."
        )

    # Test case 1: 1D bias
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)

    # Reference: matmul + bias
    ref_out = torch.matmul(ref_mat1, ref_mat2) + ref_bias
    res_out = flag_gems.matmuladd(mat1, mat2, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)

    # Test case 2: 2D bias (broadcasted)
    bias_2d = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_bias_2d = utils.to_reference(bias_2d, True)

    ref_out_2d = torch.matmul(ref_mat1, ref_mat2) + ref_bias_2d
    res_out_2d = flag_gems.matmuladd(mat1, mat2, bias_2d)

    utils.gems_assert_close(res_out_2d, ref_out_2d, dtype, reduce_dim=K)


STRIDED_OTHER_KINDS = ["transposed", "step2", "unit_axis"]


def make_strided_other(kind, K, N, dtype):
    if kind == "transposed":
        return torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    if kind == "step2":
        return torch.randn((K, 2 * N), dtype=dtype, device=flag_gems.device)[:, ::2]
    return torch.randn((K, 2), dtype=dtype, device=flag_gems.device)[:, ::2]


@pytest.mark.matmuladd
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="kunlunxin backend path")
@pytest.mark.parametrize("kind", STRIDED_OTHER_KINDS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmuladd_strided_other(kind, dtype):
    M, K = 64, 64
    N = 1 if kind == "unit_axis" else 64
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = make_strided_other(kind, K, N, dtype)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2) + ref_bias
    res_out = flag_gems.matmuladd(mat1, mat2, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


STRIDED_INPUT_KINDS = ["transposed", "step2"]


def make_strided_input(kind, M, K, dtype):
    if kind == "transposed":
        return torch.randn((K, M), dtype=dtype, device=flag_gems.device).t()
    return torch.randn((M, 2 * K), dtype=dtype, device=flag_gems.device)[:, ::2]


@pytest.mark.matmuladd
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="kunlunxin backend path")
@pytest.mark.parametrize("kind", STRIDED_INPUT_KINDS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmuladd_strided_input(kind, dtype):
    M, K, N = 64, 64, 64
    mat1 = make_strided_input(kind, M, K, dtype)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2) + ref_bias
    res_out = flag_gems.matmuladd(mat1, mat2, bias)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dynamic shapes")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,bias_kind,layout",
    [
        ((5, 5321, 43), "vector", "contiguous"),
        ((3, 13, 27), "vector", "contiguous"),
        ((2, 15, 51), "row", "contiguous"),
        ((128, 192, 127), "vector", "transposed"),
        ((128, 192, 127), "vector", "left-transposed"),
        ((129, 193, 127), "vector", "right-transposed"),
        ((131, 256, 111), "row", "left-padded-transposed"),
        ((65, 73, 88), "row", "right-padded-transposed"),
        ((37, 81, 257), "column", "left-padded-transposed"),
        ((73, 91, 513), "vector", "right-padded-transposed"),
        ((107, 123, 385), "vector", "left-transposed"),
        ((71, 83, 319), "vector", "right-transposed"),
        ((192, 256, 113), "row", "padded-transposed"),
        ((161, 256, 123), "vector", "transposed"),
        ((129, 193, 127), "vector", "transposed"),
        ((141, 161, 103), "row", "transposed"),
        ((193, 1024, 128), "vector", "padded-contiguous"),
        ((161, 384, 64), "vector", "contiguous"),
        ((131, 320, 64), "row", "contiguous"),
        ((195, 1027, 127), "vector", "contiguous"),
        ((193, 1025, 128), "vector", "contiguous"),
        ((147, 309, 63), "vector", "contiguous"),
        ((125, 639, 125), "row", "contiguous"),
        ((125, 641, 125), "row", "contiguous"),
        ((1024, 1088, 64), "vector", "contiguous"),
        ((1536, 1728, 128), "row", "contiguous"),
        ((33, 128, 1), "vector", "contiguous"),
        ((43, 129, 1), "row", "contiguous"),
        ((512, 512, 1), "row", "contiguous"),
        ((401, 3073, 1), "vector", "contiguous"),
        ((385, 1027, 101), "row", "transposed"),
        ((197, 1025, 129), "vector", "contiguous"),
        ((193, 1025, 128), "row", "contiguous"),
        ((241, 1739, 81), "vector", "contiguous"),
        ((256, 320, 64), "row", "contiguous"),
        ((192, 1024, 128), "vector", "contiguous"),
        ((1024, 1024, 64), "vector", "contiguous"),
        ((1, 17, 33), "vector", "contiguous"),
        ((379, 1057, 1), "vector", "contiguous"),
        ((381, 1024, 1), "row", "contiguous"),
        ((389, 1101, 1), "vector", "contiguous"),
        ((405, 1257, 1), "row", "contiguous"),
        ((399, 1523, 1), "vector", "contiguous"),
        ((391, 3072, 1), "vector", "contiguous"),
        ((257, 2049, 1), "vector", "contiguous"),
        ((259, 4224, 1), "row", "contiguous"),
        ((263, 2177, 1), "vector", "contiguous"),
        ((1, 17, 31), "scalar", "contiguous"),
        ((2, 5, 63), "column", "transposed"),
        ((15, 63, 65), "singleton", "gapped"),
        ((17, 65, 33), "column", "transposed"),
        ((1, 128, 1024), "vector", "transposed"),
        ((1, 128, 512), "vector", "contiguous"),
        ((16, 192, 1536), "row", "contiguous"),
        ((15, 160, 1152), "vector", "contiguous"),
        ((16, 192, 832), "vector", "contiguous"),
        ((7, 336, 768), "vector", "contiguous"),
        ((9, 176, 640), "row", "contiguous"),
        ((63, 129, 127), "expanded", "gapped"),
        ((39, 69, 91), "vector", "interleaved"),
        ((33, 67, 95), "vector", "right-gapped"),
        ((47, 91, 87), "vector", "right-step-three"),
        ((66, 129, 135), "row", "right-gapped"),
        ((193, 1023, 97), "vector", "contiguous"),
        ((193, 1025, 97), "vector", "contiguous"),
        ((257, 1549, 97), "matrix", "transposed"),
        ((383, 1025, 97), "matrix", "transposed"),
        ((384, 384, 384), "strided-row", "contiguous"),
        ((1024, 1024, 1024), "vector", "contiguous"),
        ((768, 1536, 1024), "vector", "contiguous"),
        ((1024, 1024, 1024), "vector", "right-transposed"),
        ((768, 1536, 1024), "row", "transposed"),
        ((1024, 768, 1536), "row", "left-transposed"),
        ((1024, 1024, 1024), "vector", "padded-transposed"),
        ((768, 1536, 1024), "row", "padded-contiguous"),
        ((384, 2048, 256), "matrix", "contiguous"),
        ((193, 1025, 97), "strided-row", "contiguous"),
        ((64, 128, 64), "transposed", "contiguous"),
        ((65, 127, 129), "row", "transposed"),
        ((0, 17, 3), "vector", "contiguous"),
        ((17, 0, 3), "column", "contiguous"),
        ((17, 19, 0), "scalar", "contiguous"),
        ((19, 17, 0), "transposed", "contiguous"),
    ],
)
def test_matmuladd_dynamic_shape(shape, bias_kind, layout, dtype, caplog):
    """Exercise public dispatch, bias broadcasting and read-only strided views."""
    m, n, k = shape

    def randn(*dims):
        return torch.randn(dims, dtype=dtype, device=flag_gems.device)

    def matrix(rows, cols, rhs=False):
        if (
            layout == "padded-transposed"
            or (rhs and layout == "right-padded-transposed")
            or (not rhs and layout == "left-padded-transposed")
        ):
            return randn(cols, rows + 8)[:, :rows].t()
        if layout == "padded-contiguous":
            return randn(rows, cols + 16)[:, :cols]
        if (
            layout == "transposed"
            or (rhs and layout == "right-transposed")
            or (not rhs and layout == "left-transposed")
        ):
            return randn(cols, rows).t()
        if rhs and layout == "interleaved":
            # The last selected element is also the last element in storage.
            return randn(rows, 2 * cols)[:, 1::2]
        if layout == "gapped" or (rhs and layout == "right-gapped"):
            return randn(rows + 1, 2 * cols + 1)[1:, 1::2]
        if rhs and layout == "right-step-three":
            return randn(rows + 1, 3 * cols + 2)[1:, 2::3]
        return randn(rows, cols)

    mat1, mat2 = matrix(m, k), matrix(k, n, rhs=True)
    if bias_kind == "scalar":
        bias = randn()
    elif bias_kind == "singleton":
        bias = randn(1)
    elif bias_kind == "column":
        bias = randn(m, 1)
    elif bias_kind == "row":
        bias = randn(1, n)
    elif bias_kind == "strided-row":
        bias = randn(1, 2 * n + 1)[:, 1::2]
    elif bias_kind == "matrix":
        bias = randn(m, n)
    elif bias_kind == "transposed":
        bias = randn(n, m).t()
    elif bias_kind == "expanded":
        bias = randn(n).expand(m, n)
    else:
        bias = randn(n)

    inputs = (mat1, mat2, bias)
    snapshots = tuple(utils.to_reference(tensor).clone() for tensor in inputs)
    ref_a, ref_b, ref_bias = (utils.to_reference(tensor, True) for tensor in inputs)
    expected = ref_a @ ref_b + ref_bias
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.matmuladd)):
        actual = flag_gems.matmuladd(*inputs)
    assert f"{utils.gems_log_prefix(flag_gems.matmuladd)} MATMULADD" in caplog.text
    assert actual.dtype == dtype and actual.shape == (m, n) and actual.is_contiguous()
    if actual.numel():
        assert all(actual.data_ptr() != tensor.data_ptr() for tensor in inputs)
    utils.gems_assert_close(actual, expected, dtype, reduce_dim=max(1, k))
    for tensor, snapshot in zip(inputs, snapshots):
        utils.gems_assert_equal(tensor, snapshot)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend fused rounding")
def test_matmuladd_bias_before_rounding():
    """Distinguish a fused result from an intermediate half store."""
    device = flag_gems.device
    a = torch.tensor([[1 + 2**-10]], dtype=torch.float16, device=device)
    bias = torch.tensor([-1 - 2**-9], dtype=torch.float16, device=device)
    expected = utils.to_reference(
        torch.tensor([[2**-20]], dtype=torch.float16, device=device)
    )
    utils.gems_assert_equal(flag_gems.matmuladd(a, a, bias), expected)


@pytest.mark.matmuladd
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend transposed product"
)
def test_matmuladd_transposed_product_exact_bias():
    """Check exact transposed accumulation and nonfinite bias values."""
    device = flag_gems.device
    dtype = torch.float16
    a = torch.zeros((97, 17), dtype=dtype, device=device).t()
    b = torch.zeros((65, 97), dtype=dtype, device=device).t()
    bias = torch.zeros((17, 65), dtype=dtype, device=device)
    a[0, 0] = 1 + 2**-10
    b[0, 0] = 1 + 2**-10
    bias[0, 0] = -(1 + 2**-9)
    bias[0, 1] = float("inf")
    bias[0, 2] = -float("inf")
    bias[0, 3] = float("nan")
    ref_a = utils.to_reference(a, True)
    ref_b = utils.to_reference(b, True)
    ref_bias = utils.to_reference(bias, True)
    ref = (ref_a @ ref_b + ref_bias).to(dtype)
    utils.gems_assert_equal(flag_gems.matmuladd(a, b, bias), ref, equal_nan=True)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend fused rounding")
@pytest.mark.parametrize(
    "m,n,k,transposed",
    [
        (128, 192, 127, True),
        (129, 193, 127, True),
        (161, 256, 123, True),
        (193, 1024, 128, False),
        (193, 1025, 128, False),
        (103, 483, 120, False),
        (1024, 1088, 64, False),
        (513, 2049, 1, False),
    ],
)
def test_matmuladd_panel_rounding(m, n, k, transposed):
    """Exercise the last valid row and column without rounding the product."""
    dtype = torch.float16
    device = flag_gems.device
    a = torch.zeros((k, m) if transposed else (m, k), device=device, dtype=dtype)
    b = torch.zeros((n, k) if transposed else (k, n), device=device, dtype=dtype)
    if transposed:
        a, b = a.t(), b.t()
    a[-1, -1] = 1 + 2**-10
    b[-1, -1] = 1 + 2**-10
    bias = torch.zeros(n, device=device, dtype=dtype)
    bias[-1] = -(1 + 2**-9)
    bias[0] = float("inf")
    bias[1] = -float("inf")
    bias[2] = float("nan")
    expected = utils.to_reference(bias).expand(m, n).clone()
    expected[-1, -1] = 2**-20
    utils.gems_assert_equal(flag_gems.matmuladd(a, b, bias), expected, equal_nan=True)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend fused rounding")
@pytest.mark.parametrize(
    "size,dtype,transposed",
    [(1024, dtype, False) for dtype in utils.FLOAT_DTYPES]
    + [
        (384, torch.float32, False),
        (1024, torch.float16, True),
        (1024, torch.bfloat16, True),
        (1024, torch.float32, True),
    ],
)
def test_matmuladd_bias_after_cross_panel_cancellation(size, dtype, transposed):
    """Add bias after products from distant panels cancel."""
    device = flag_gems.device
    a = torch.zeros((size, size), dtype=dtype, device=device)
    b = torch.zeros_like(a)
    if transposed:
        a, b = a.t(), b.t()
    bias = torch.zeros((size,), dtype=dtype, device=device)
    # The two products are in different K panels. Their exact FP32 sum
    # is zero and adding the bias before accumulation would lose the unit.
    a[0, 0] = a[0, -1] = 32768
    b[0, 0], b[-1, 0] = -32768, 32768
    b[0, 1], b[-1, 1] = 32768, -32768
    bias[:2] = 1
    expected = utils.to_reference(bias)[None, :].expand(size, size)
    utils.gems_assert_equal(flag_gems.matmuladd(a, b, bias), expected)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend empty K")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmuladd_empty_k_bias_zero_sign(dtype):
    """Zero-length reductions add positive zero to the bias."""
    device = flag_gems.device
    mat1 = torch.empty((17, 0), dtype=dtype, device=device)
    mat2 = torch.empty((0, 3), dtype=dtype, device=device)
    bias = torch.tensor([-0.0, 0.0, 1.0], dtype=dtype, device=device)
    actual = flag_gems.matmuladd(mat1, mat2, bias)
    expected = utils.to_reference(
        torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device).expand(17, 3)
    )
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("m,n,k", [(1, 29, 53), (16, 96, 768), (128, 256, 512)])
def test_matmuladd_shared_storage(m, n, k, dtype):
    """All three inputs may overlap. The result must own fresh storage."""
    storage = torch.randn(max(m * k, k * n), dtype=dtype, device=flag_gems.device)
    snapshot = utils.to_reference(storage).clone()
    a = storage[: m * k].view(m, k)
    b = storage[: k * n].view(k, n)
    bias = storage[:n]
    x, y, z = (utils.to_reference(t, True) for t in (a, b, bias))
    actual = flag_gems.matmuladd(a, b, bias)
    assert actual.untyped_storage().data_ptr() != storage.untyped_storage().data_ptr()
    utils.gems_assert_close(actual, x @ y + z, dtype, reduce_dim=k)
    utils.gems_assert_equal(storage, snapshot)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
def test_matmuladd_large_grid_stride():
    """Cover the last tile past 2**24 outputs with exactly representable values."""
    m, n = 8193, 2049
    a = (torch.arange(m, device=flag_gems.device) % 7).to(torch.float16)[:, None]
    b = torch.ones((1, n), device=a.device, dtype=a.dtype)
    bias = (torch.arange(n, device=a.device) % 5).to(a.dtype)
    expected = utils.to_reference(a) + utils.to_reference(bias)
    utils.gems_assert_equal(flag_gems.matmuladd(a, b, bias), expected)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 4)])
def test_matmuladd_invalid_shapes(shape):
    """Reject incompatible reduction dimensions and nonmatrix inputs."""
    a = torch.empty(shape, device=flag_gems.device)
    b = torch.empty((5, 6), device=a.device)
    bias = torch.empty((6,), device=a.device)
    with pytest.raises(AssertionError, match="Incompatible dimensions"):
        flag_gems.matmuladd(a, b, bias)
    with pytest.raises(AssertionError, match="Incompatible input shape"):
        flag_gems.matmuladd(b, b.t(), bias)


@pytest.mark.matmuladd
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend negative views")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mask", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize(
    "m,n,k,layout",
    [
        (3, 7, 9, "scalar"),
        (128, 192, 127, "transposed"),
        (17, 25, 27, "strided"),
        (23, 33, 0, "expanded"),
    ],
)
def test_matmuladd_negative_views(dtype, mask, m, n, k, layout):
    """Test logical signs independently of storage, including empty products."""

    def values(*shape):
        return torch.randint(-3, 4, shape, dtype=dtype, device=flag_gems.device)

    if layout == "transposed":
        a, b, bias = values(k, m).t(), values(n, k).t(), values(n)
    elif layout == "strided":
        a, b, bias = values(m, k), values(k, 2 * n + 1)[:, 1::2], values(m, 1)
    elif layout == "expanded":
        a, b, bias = values(m, k), values(k, n), values(n).expand(m, n)
    else:
        a, b, bias = values(m, k), values(k, n), values().fill_(2)
    base = (a, b, bias)
    snapshots = [utils.to_reference(t).clone() for t in base]
    args = [torch._neg_view(t) if mask & (1 << i) else t for i, t in enumerate(base)]
    refs = [utils.to_reference(t, True) for t in base]
    x, y, z = [-t if mask & (1 << i) else t for i, t in enumerate(refs)]
    expected = (x @ y + z).to(dtype)
    actual = flag_gems.matmuladd(*args)
    assert actual.device == a.device and actual.is_contiguous() and not actual.is_neg()
    utils.gems_assert_equal(actual, expected)
    for i, (arg, original, saved) in enumerate(zip(args, base, snapshots)):
        assert arg.is_neg() == bool(mask & (1 << i))
        assert (
            actual.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
        )
        utils.gems_assert_equal(original, saved)
