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
"""Accuracy tests for the Triton backward of ``linalg_lu_factor_ex``.

ATen registers no ``linalg_lu_factor_ex_backward`` schema: native autograd
uses the engine-generated ``LinalgLuFactorExBackward0`` node, which unpacks
``(LU, pivots)`` into ``(P, L, U)`` and applies
``FunctionsManual::linalg_lu_backward`` to the incoming gradient.  The FlagGems
module wraps the existing Triton forward in a ``torch.autograd.Function`` whose
backward launches Triton kernels, so these tests differentiate the ``LU``
output with respect to the input matrix and compare against native autograd.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

DEVICE = flag_gems.device
VENDOR = flag_gems.vendor_name

if VENDOR == "nvidia":
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    _TEST_DTYPES = [torch.float32, torch.float64]
else:
    # Native linear algebra requires float32/float64; other backends may lack fp64.
    _TEST_DTYPES = [torch.float32]

# pivot=False is only supported on CUDA by the FlagGems forward.
if utils.TO_CPU:
    _PIVOT_VALUES = [True]
elif DEVICE == "cuda":
    _PIVOT_VALUES = [True, False]
else:
    _PIVOT_VALUES = [True]

# The forward factorization is not bit-identical between the Triton kernels and
# the native solver.  The backward is well conditioned for the constructed
# inputs, but the absolute differences still grow with the matrix order; this
# bound is above the largest observed element-wise difference while remaining
# far below the gradient scale.
_BWD_ATOL = {
    torch.float32: 5e-4,
    torch.float64: 5e-4,
}
_BWD_REL = 1e-4


def _make_well_conditioned_input(shape, dtype):
    """A matrix whose LU factorization is stable in both implementations.

    Random triangular factors with large entries make the map from ``A`` to
    ``(L, U)`` extremely ill-conditioned: two forward implementations that
    differ only in the last bit can produce visibly different factors even
    though both reproduce ``A``.  Keeping the off-diagonal entries small
    bounds that sensitivity, so the two forwards agree to floating-point
    rounding and the comparison isolates the backward kernels.
    """
    *batch, m, n = shape
    k = min(m, n)
    scale = 0.05
    lower = (torch.randn(*batch, m, k, dtype=dtype, device=DEVICE) * scale).tril()
    lower.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    upper = (torch.randn(*batch, k, n, dtype=dtype, device=DEVICE) * scale).triu()
    upper.diagonal(dim1=-2, dim2=-1).add_(1.0)
    return lower @ upper


def _make_input(shape, dtype, pivot):
    del pivot  # both pivot modes use the same stable construction
    return _make_well_conditioned_input(shape, dtype)


def _native_grad(a, grad_lu, pivot):
    """Native autograd on an independent reference input."""
    ref_a = utils.to_reference(a.detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(grad_lu.detach(), False)
    ref_lu, ref_pivots, _ = torch.linalg.lu_factor_ex(ref_a, pivot=pivot)
    (grad_a,) = torch.autograd.grad(ref_lu, ref_a, ref_grad)
    return grad_a


def _gems_grad(a, grad_lu, pivot):
    """Gradient through the FlagGems forward's custom autograd node."""
    gems_a = a.detach().clone().requires_grad_(True)
    res = flag_gems.linalg_lu_factor_ex(gems_a, pivot=pivot)
    assert not res.pivots.requires_grad
    assert not res.info.requires_grad
    (grad_a,) = torch.autograd.grad(res.LU, gems_a, grad_lu.detach())
    return res, grad_a


def _assert_bwd_close(grad_a, ref_grad, dtype):
    utils.gems_assert_close(grad_a, ref_grad, dtype, atol=_BWD_ATOL[dtype])
    got = utils.to_reference(grad_a, True)
    exp = utils.to_reference(ref_grad, True)
    rel = float((got - exp).norm() / exp.norm())
    assert rel < _BWD_REL, f"relative error {rel:.3e} exceeds {_BWD_REL:.0e}"


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("shape", [(4, 4), (16, 16), (32, 32), (16, 32), (32, 16)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward_random_input(shape, dtype):
    """Generic random matrices exercise partial pivoting and row swaps.

    Large random matrices are excluded on purpose: without pivoting growth
    control their LU can be arbitrarily ill-conditioned, and then the two
    forwards legitimately disagree in the factors themselves.
    """
    torch.manual_seed(20261208)
    a = torch.randn(shape, dtype=dtype, device=DEVICE)
    grad_lu = torch.randn(shape, dtype=dtype, device=DEVICE)

    ref_grad = _native_grad(a, grad_lu, pivot=True)
    _, grad_a = _gems_grad(a, grad_lu, pivot=True)

    assert grad_a.shape == a.shape
    assert torch.isfinite(grad_a).all()
    _assert_bwd_close(grad_a, ref_grad, dtype)


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("shape", [(4, 4), (16, 16), (32, 32), (64, 64), (128, 128)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward(shape, dtype):
    a = _make_input(shape, dtype, pivot=True)
    grad_lu = torch.randn(shape, dtype=dtype, device=DEVICE)

    ref_grad = _native_grad(a, grad_lu, pivot=True)
    res, grad_a = _gems_grad(a, grad_lu, pivot=True)

    assert type(res.LU.grad_fn).__name__ == "_LinalgLUFactorExBackwardBackward"
    assert grad_a.shape == a.shape
    assert grad_a.dtype == dtype
    assert torch.isfinite(grad_a).all()
    _assert_bwd_close(grad_a, ref_grad, dtype)


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize(
    "shape",
    [(16, 32), (64, 32), (32, 64), (128, 64), (64, 128), (4, 8, 8), (8, 16, 32)],
)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward_rectangular_batched(shape, dtype):
    a = _make_input(shape, dtype, pivot=True)
    grad_lu = torch.randn(shape, dtype=dtype, device=DEVICE)

    ref_grad = _native_grad(a, grad_lu, pivot=True)
    _, grad_a = _gems_grad(a, grad_lu, pivot=True)

    assert grad_a.shape == a.shape
    assert torch.isfinite(grad_a).all()
    _assert_bwd_close(grad_a, ref_grad, dtype)


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize(
    "shape",
    [(8, 8), (32, 32), (64, 64), (16, 32), (32, 16), (64, 32), (32, 64)],
)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("pivot", _PIVOT_VALUES)
def test_linalg_lu_factor_ex_backward_pivot_modes(shape, dtype, pivot):
    a = _make_input(shape, dtype, pivot)
    grad_lu = torch.randn(shape, dtype=dtype, device=DEVICE)

    ref_grad = _native_grad(a, grad_lu, pivot)
    _, grad_a = _gems_grad(a, grad_lu, pivot)

    assert grad_a.shape == a.shape
    assert torch.isfinite(grad_a).all()
    _assert_bwd_close(grad_a, ref_grad, dtype)


def _reference_from_factors(grad_lu, LU, pivots, pivot):
    """ATen's rule evaluated in float64 from the candidate's own factors.

    This isolates the backward kernels from the forward factorization's own
    rounding: both sides differentiate the same ``(LU, pivots)`` pair.
    """
    LU64 = utils.to_reference(LU.detach(), True)
    grad64 = utils.to_reference(grad_lu.detach(), True)
    pivots_ref = utils.to_reference(pivots.detach(), False)
    _, lower, upper = torch.lu_unpack(
        LU64, pivots_ref, unpack_data=True, unpack_pivots=pivot
    )
    m, n = LU64.shape[-2], LU64.shape[-1]
    k = min(m, n)
    grad_l = grad64[..., :, :k]
    grad_u = grad64[..., :k, :]
    if m == n:
        a_grad = (lower.mH @ grad_l).tril(-1) + (grad_u @ upper.mH).triu()
        a_grad = torch.linalg.solve_triangular(
            upper.mH, a_grad, upper=False, left=False
        )
        a_grad = torch.linalg.solve_triangular(
            lower.mH, a_grad, upper=True, left=True, unitriangular=True
        )
    elif m < n:
        upper1 = upper[..., :, :k]
        a_grad = lower.mH @ grad_l - grad_u.triu() @ upper.mH
        a_grad = torch.linalg.solve_triangular(
            upper1.mH, a_grad.tril(-1), upper=False, left=False
        )
        a_grad = torch.cat(
            [a_grad + grad_u[..., :, :k].triu(), grad_u[..., :, k:]], dim=-1
        )
        a_grad = torch.linalg.solve_triangular(
            lower.mH, a_grad, upper=True, left=True, unitriangular=True
        )
    else:
        lower1 = lower[..., :k, :]
        a_grad = grad_u @ upper.mH - lower.mH @ grad_l.tril(-1)
        a_grad = torch.linalg.solve_triangular(
            lower1.mH, a_grad.triu(), upper=True, left=True, unitriangular=True
        )
        a_grad = torch.cat(
            [a_grad + grad_l[..., :k, :].tril(-1), grad_l[..., k:, :]], dim=-2
        )
        a_grad = torch.linalg.solve_triangular(
            upper.mH, a_grad, upper=False, left=False
        )
    if pivot:
        permutation = torch.lu_unpack(
            LU64, pivots_ref, unpack_data=False, unpack_pivots=True
        )[0]
        a_grad = permutation @ a_grad
    return a_grad.to(LU.dtype)


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("shape", [(8, 8), (32, 32), (64, 32), (32, 64), (16, 16, 16)])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("pivot", _PIVOT_VALUES)
def test_linalg_lu_factor_ex_backward_matches_rule(shape, dtype, pivot):
    """Compare against ATen's derivative rule on the candidate's own factors."""
    a = _make_input(shape, dtype, pivot)
    grad_lu = torch.randn(shape, dtype=dtype, device=DEVICE)

    res, grad_a = _gems_grad(a, grad_lu, pivot)
    expected = _reference_from_factors(grad_lu, res.LU, res.pivots, pivot)

    assert torch.isfinite(grad_a).all()
    utils.gems_assert_close(grad_a, expected, dtype, atol=_BWD_ATOL[dtype])
    rel = float((utils.to_reference(grad_a, True) - expected).norm() / expected.norm())
    assert rel < 5e-5, f"relative error {rel:.3e} exceeds 5e-5"


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward_noncontiguous(dtype):
    base = torch.randn(8, 6, dtype=dtype, device=DEVICE)
    a = base.t()
    assert not a.is_contiguous()
    grad_lu = torch.randn(6, 8, dtype=dtype, device=DEVICE)

    ref_grad = _native_grad(a, grad_lu, pivot=True)

    gems_a = base.detach().clone().t()
    gems_a.requires_grad_(True)
    res = flag_gems.linalg_lu_factor_ex(gems_a, pivot=True)
    (grad_a,) = torch.autograd.grad(res.LU, gems_a, grad_lu.detach())

    assert grad_a.shape == gems_a.shape
    assert torch.isfinite(grad_a).all()
    _assert_bwd_close(grad_a, ref_grad, dtype)


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward_forward_unchanged(dtype):
    """The autograd path must not change the forward values or no-grad path."""
    a = _make_input((16, 16), dtype, pivot=True)
    plain = flag_gems.linalg_lu_factor_ex(a, pivot=True)

    grad_a = a.detach().clone().requires_grad_(True)
    with_grad = flag_gems.linalg_lu_factor_ex(grad_a, pivot=True)

    utils.gems_assert_close(
        with_grad.LU.detach(), utils.to_reference(plain.LU.detach()), dtype
    )
    utils.gems_assert_equal(
        with_grad.pivots.detach(), utils.to_reference(plain.pivots.detach())
    )
    utils.gems_assert_equal(
        with_grad.info.detach(), utils.to_reference(plain.info.detach())
    )
    assert with_grad.LU.requires_grad
    assert not with_grad.pivots.requires_grad
    assert not with_grad.info.requires_grad

    # The differentiable path must still produce the correct input gradient.
    grad_lu = torch.randn(16, 16, dtype=dtype, device=DEVICE)
    (grad_a,) = torch.autograd.grad(with_grad.LU, grad_a, grad_lu)
    ref_a = utils.to_reference(a.detach(), False).requires_grad_(True)
    ref_lu, _, _ = torch.linalg.lu_factor_ex(ref_a, pivot=True)
    (ref_grad,) = torch.autograd.grad(
        ref_lu, ref_a, utils.to_reference(grad_lu.detach(), False)
    )
    utils.gems_assert_close(grad_a, ref_grad, dtype, atol=_BWD_ATOL[dtype])


@pytest.mark.linalg_lu_factor_ex_backward
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_factor_ex_backward_check_errors(dtype):
    """check_errors must still run for a differentiable input."""
    a = _make_input((8, 8), dtype, pivot=True)
    grad_a = a.detach().clone().requires_grad_(True)
    grad_lu = torch.randn(8, 8, dtype=dtype, device=DEVICE)

    res = flag_gems.linalg_lu_factor_ex(grad_a, pivot=True, check_errors=True)
    assert torch.all(res.info == 0)
    (grad,) = torch.autograd.grad(res.LU, grad_a, grad_lu)
    assert torch.isfinite(grad).all()

    ref_grad = _native_grad(a, grad_lu, pivot=True)
    _assert_bwd_close(grad, ref_grad, dtype)
