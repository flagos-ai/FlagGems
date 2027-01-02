# Copyright 2026, The FlagOS Contributors.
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

"""Accuracy tests for ``aten::matmul`` and ``aten::matmul.out``.

``matmul`` is a rank-polymorphic entry point, so the cases are grouped by what
the host-side shape handling has to get right:

- the dense 2-D and batched products (the GEMM path and its tile boundaries),
- every rank combination ``torch.matmul`` accepts (1-D folding, batch
  broadcasting, rank mismatch between the two operands),
- degenerate inputs (empty batch, empty operand, empty contraction),
- the ``out`` overload, including buffer resizing and non-contiguous buffers.

The product itself reduces over K, so the tolerance is scaled by that extent
through ``reduce_dim`` exactly like the ``mm`` / ``bmm`` tests.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# 2-D (M, N, K) cases cover tile boundaries, skinny outputs, and long or
# non-aligned contraction dimensions in the existing BLAS operators.
MATMUL_MNK_SHAPES = [
    (1, 1, 1),
    (2, 2, 2),
    (7, 11, 13),
    (33, 65, 129),
    (64, 64, 64),
    (65, 63, 65),
    (128, 256, 64),
    (256, 128, 512),
    (1024, 1024, 1024),
    (495, 5333, 71),
    (1, 1024, 4096),
    (1024, 1, 4096),
]

# (mat1 shape, mat2 shape) for every rank combination torch.matmul documents,
# plus the batch broadcasts that share one Triton launch over the flattened
# batch (strided / stride-0 expanded operands).
MATMUL_RANK_CASES = [
    ((2, 2), (2, 2)),  # 2-D @ 2-D
    ((4, 5), (5,)),  # 2-D @ 1-D -> (M,)
    ((5,), (5, 6)),  # 1-D @ 2-D -> (N,)
    ((5,), (5,)),  # 1-D @ 1-D -> scalar
    ((3, 4, 5), (3, 5, 6)),  # 3-D @ 3-D
    ((3, 4, 5), (5, 6)),  # 3-D @ 2-D
    ((4, 5), (3, 5, 6)),  # 2-D @ 3-D
    ((3, 4, 5), (5,)),  # 3-D @ 1-D
    ((5,), (3, 5, 6)),  # 1-D @ 3-D
    ((1, 4, 5), (7, 5, 6)),  # broadcast batch on mat1
    ((7, 4, 5), (1, 5, 6)),  # broadcast batch on mat2
    ((2, 1, 4, 5), (3, 5, 6)),  # multi-dim batch broadcast
    ((1, 2, 3, 4, 5), (7, 1, 1, 5, 6)),  # higher-rank broadcast
    ((4, 5), (1, 5, 6)),  # 2-D @ broadcast 3-D
    ((3, 1, 33, 65), (1, 4, 65, 7)),  # multi-dim broadcast, non-tile boundary
]

# Zero-sized inputs: an empty batch, an empty operand dimension, or an empty
# contraction. Nothing can be launched for these, so only the shape (and the
# zero fill of an empty contraction) is checked.
MATMUL_EMPTY_CASES = [
    ((0, 5), (5, 6)),  # empty M
    ((5, 0), (0, 6)),  # empty K -> zeros
    ((5,), (0, 5, 6)),  # 1-D @ empty batch
    ((0, 4, 5), (5,)),  # empty batch @ 1-D
    ((0, 2, 5), (0, 5, 6)),  # both operands have an empty batch
    ((2, 5), (0, 5, 6)),  # broadcast into an empty batch
    ((3, 4, 0), (3, 0, 6)),  # batched empty K -> zeros
]


def _matmul_atol_base():
    """Backend-specific atol floor for GEMM results.

    MetaX's matmul unit has an inherent fp16/bf16 accumulation error (its own
    ``torch.mm`` shows the same error against an fp64 reference), so the
    comparison needs the same larger floor the ``mm`` tests use.
    """
    if flag_gems.vendor_name == "metax":
        return 3e-4
    return 1e-4


def _reference_matmul(mat1, mat2):
    return torch.matmul(mat1, mat2)


def _matmul_out(a, b, out):
    """Call ``aten::matmul.out`` through the FlagGems registration.

    ``torch.matmul`` never dispatches to the ``out`` overload, so it has to be
    reached through ``torch.ops.aten``; enabling just this operator keeps the
    call on the implementation under test without a process-wide switch.
    """
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["matmul_out"])
        return torch.ops.aten.matmul.out(a, b, out=out)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.matmul
@pytest.mark.parametrize("M, N, K", MATMUL_MNK_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_2d(M, N, K, dtype):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize("batch", [1, 3, 4])
@pytest.mark.parametrize("M, N, K", [(1, 1, 1), (7, 11, 13), (64, 128, 64)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_3d(batch, M, N, K, dtype):
    mat1 = torch.randn((batch, M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((batch, K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize("shape1, shape2", MATMUL_RANK_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_rank_cases(shape1, shape2, dtype):
    mat1 = torch.randn(shape1, dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn(shape2, dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    assert res_out.shape == ref_out.shape
    # the contraction is the last axis of mat1 (the 1-D left operand is the
    # whole vector), matching how torch.matmul picks it
    reduce_dim = shape1[-1]
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=reduce_dim, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize("shape1, shape2", MATMUL_EMPTY_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_empty(shape1, shape2, dtype):
    mat1 = torch.randn(shape1, dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn(shape2, dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    assert res_out.shape == ref_out.shape
    # the reference is upcast for precision, so compare against the input dtype
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype, atol=_matmul_atol_base())


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_noncontiguous(dtype):
    """Operands that are transposed / strided views still multiply correctly."""
    base1 = torch.randn((96, 64), dtype=dtype, device=flag_gems.device)
    base2 = torch.randn((96, 64), dtype=dtype, device=flag_gems.device)
    # (64, 96) column-major @ (96, 64) row-major
    mat1 = base1.t()
    mat2 = base2
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=96, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_large_k(dtype):
    """A long reduction exposes accumulation error; keep it inside tolerance."""
    M, N, K = 64, 64, 8192
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    res_out = flag_gems.matmul(mat1, mat2)

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_mismatched_dtype(dtype):
    other = torch.float64 if dtype != torch.float64 else torch.float32
    mat1 = torch.randn((4, 5), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((5, 6), dtype=other, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="same dtype"):
        flag_gems.matmul(mat1, mat2)


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_incompatible_shapes(dtype):
    mat1 = torch.randn((4, 5), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((6, 7), dtype=dtype, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.matmul(mat1, mat2)


@pytest.mark.matmul
def test_matmul_scalar_operand():
    mat1 = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    mat2 = torch.randn((5,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="at least 1D"):
        flag_gems.matmul(mat1, mat2)


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_matmul_integral_input(dtype):
    """Integral operands are rejected, matching ATen, instead of failing inside
    the Triton dot."""
    mat1 = torch.zeros((4, 5), dtype=dtype, device=flag_gems.device)
    mat2 = torch.zeros((5, 6), dtype=dtype, device=flag_gems.device)

    with pytest.raises(NotImplementedError):
        flag_gems.matmul(mat1, mat2)


@pytest.mark.matmul
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_registered_dispatch(dtype):
    """``torch.matmul`` under the ATen override reaches the Triton kernel and
    keeps a working autograd node (ATen owns the backward formula)."""
    M, N, K = 33, 65, 17
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["matmul", "matmul_backward"])
        res_out = torch.matmul(mat1, mat2)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul
@pytest.mark.parametrize(
    "shape1, shape2", [((16, 32), (32, 8)), ((3, 16, 32), (3, 32, 8))]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_grad(shape1, shape2, dtype):
    """ATen's MatmulBackward uses flag_gems.matmul_backward for the VJPs."""
    mat1 = torch.randn(shape1, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat2 = torch.randn(shape2, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_mat1 = utils.to_reference(mat1.detach(), True).requires_grad_()
    ref_mat2 = utils.to_reference(mat2.detach(), True).requires_grad_()

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    # Both paths must consume the same upstream gradient: ATen casts it to the
    # output dtype before handing it to matmul_backward, so the reference gets
    # the same cast (vice versa would compare fp16-rounded input against fp64).
    out_grad = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["matmul", "matmul_backward"])
        res_out = torch.matmul(mat1, mat2)
        assert type(res_out.grad_fn).__name__ == "MatmulBackward0"
        res_grads = torch.autograd.grad(res_out, (mat1, mat2), out_grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    ref_grads = torch.autograd.grad(ref_out, (ref_mat1, ref_mat2), ref_grad)
    # grad_mat1 contracts over N, grad_mat2 over M
    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype, reduce_dim=shape2[-1])
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype, reduce_dim=shape1[-2])


@pytest.mark.matmul_out
@pytest.mark.parametrize("M, N, K", [(1, 1, 1), (7, 11, 13), (65, 63, 129)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_out(M, N, K, dtype):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)

    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    res_out = _matmul_out(mat1, mat2, out)

    assert res_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_out_resizes_buffer(dtype):
    """A wrongly shaped out buffer is resized in place, as ATen does."""
    M, N, K = 16, 24, 8
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_out = torch.matmul(
        utils.to_reference(mat1, True), utils.to_reference(mat2, True)
    )

    out = torch.empty((N, M), dtype=dtype, device=flag_gems.device)
    res_out = _matmul_out(mat1, mat2, out)

    assert res_out.data_ptr() == out.data_ptr()
    assert res_out.shape == (M, N) and out.shape == (M, N)
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul_out
@pytest.mark.parametrize("shape1, shape2", MATMUL_RANK_CASES[4:10])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_out_rank_cases(shape1, shape2, dtype):
    mat1 = torch.randn(shape1, dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn(shape2, dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.matmul(ref_mat1, ref_mat2)
    out = torch.empty(ref_out.shape, dtype=dtype, device=flag_gems.device)
    res_out = _matmul_out(mat1, mat2, out)

    assert res_out.data_ptr() == out.data_ptr()
    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=shape1[-1], atol=_matmul_atol_base()
    )


@pytest.mark.matmul_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_out_noncontiguous(dtype):
    """A strided out buffer is written completely through the temporary."""
    M, N, K = 32, 48, 16
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    ref_out = torch.matmul(
        utils.to_reference(mat1, True), utils.to_reference(mat2, True)
    )

    storage = torch.empty((N, M), dtype=dtype, device=flag_gems.device)
    out = storage.t()
    assert out.shape == (M, N) and not out.is_contiguous()
    res_out = _matmul_out(mat1, mat2, out)

    assert res_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=K, atol=_matmul_atol_base()
    )


@pytest.mark.matmul_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_matmul_out_wrong_dtype(dtype):
    other = torch.float64 if dtype != torch.float64 else torch.float32
    mat1 = torch.randn((4, 5), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((5, 6), dtype=dtype, device=flag_gems.device)
    out = torch.empty((4, 6), dtype=other, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        _matmul_out(mat1, mat2, out)
