"""Accuracy tests for the Triton gradient rule of ``aten::linalg_lu``.

ATen registers no ``linalg_lu_backward`` schema: ``torch.linalg.lu`` is
differentiated by the engine-generated ``LinalgLuBackward0`` node, which
applies the hand-written ``torch::autograd::linalg_lu_backward`` rule of
``FunctionsManual.cpp`` to the saved factors.  ``flag_gems.linalg_lu`` wraps
the same forward in ``_LinalgLuBackward``, whose backward launches the Triton
kernels of ``linalg_lu_backward.py``.

The tests differentiate ``L`` and ``U`` with respect to the input matrix and
compare the resulting input gradients against the native rule evaluated in
float64 from the candidate's *own* factors.  Sharing the factors isolates the
backward kernel from the forward factorization's rounding, which is the only
difference between the two implementations in this comparison.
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

# pivot=False is only supported on CUDA
if utils.TO_CPU:
    _PIVOT_VALUES = [True]
elif DEVICE == "cuda":
    _PIVOT_VALUES = [True, False]
else:
    _PIVOT_VALUES = [True]

# Square, both rectangular orientations, batched, and edge sizes. The fused
# Triton coefficient kernel pads to 32x32 tiles, so the small cases below also
# exercise the masked path.
_LU_BWD_SHAPES = [
    (2, 2),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (3, 5),
    (5, 3),
    (16, 32),
    (32, 16),
    (64, 128),
    (128, 64),
    (2, 8, 8),
    (4, 16, 16),
    (2, 16, 32),
    (2, 32, 16),
]


def _grad_atol(expected, dtype):
    """Absolute tolerance of the input-gradient comparison.

    Gradient entries span several orders of magnitude for the
    ``pivot=False`` matrices, whose factors are close to singular.  Scaling
    the absolute window with the largest component checks every entry to the
    same relative precision, which a fixed window cannot do: a small entry
    next to a huge one would otherwise be judged against its own magnitude
    only.  ``assert_close`` still applies the dtype's per-element ``rtol`` on
    top of this window.
    """
    scale = float(expected.abs().max()) if expected.numel() else 0.0
    rel = 1e-3 if dtype == torch.float32 else 1e-8
    return rel * max(scale, 1.0)


def _make_input(shape, pivot, device, dtype):
    """Generate a test matrix suitable for the given pivot mode.

    Same construction as ``tests/test_linalg_lu.py``: for ``pivot=False`` the
    matrix is built as ``L @ U`` with a diagonally dominant ``U`` so that a
    pivoting-free factorization exists and is well conditioned.
    """
    if pivot:
        return torch.randn(shape, dtype=dtype, device=device)

    *batch, m, n = shape
    k = min(m, n)
    scaling = k**-0.5
    L = (torch.randn(*batch, m, k, dtype=dtype, device=device) * scaling).tril()
    L.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    U = torch.randn(*batch, k, n, dtype=dtype, device=device).triu()
    U.diagonal(dim1=-2, dim2=-1).abs_().add_(1.0)
    return L @ U


def _lu_backward_reference(L_grad, U_grad, P, L, U, pivot):
    """Native ``linalg_lu_backward`` rule, evaluated in float64."""
    lf = utils.to_reference(L, True)
    uf = utils.to_reference(U, True)
    gl = utils.to_reference(L_grad, True)
    gu = utils.to_reference(U_grad, True)
    p = utils.to_reference(P, True) if pivot else None

    m, n = lf.shape[-2], uf.shape[-1]
    k = min(m, n)
    if m == n:
        # dA = P L^{-H} [ (L^H dL) o 1_L + (dU U^H) o 1_U ] U^{-H}
        a = (lf.mH @ gl).tril(-1) + (gu @ uf.mH).triu()
        a = torch.linalg.solve_triangular(uf.mH, a, upper=False, left=False)
        a = torch.linalg.solve_triangular(
            lf.mH, a, upper=True, left=True, unitriangular=True
        )
    elif m < n:
        # Wide: the last n - k columns of U only receive dU.
        a = lf.mH @ gl - gu.triu() @ uf.mH
        a = torch.linalg.solve_triangular(
            uf[..., :, :k].mH, a.tril(-1), upper=False, left=False
        )
        a = torch.cat([a + gu[..., :, :k].triu(), gu[..., :, k:]], dim=-1)
        a = torch.linalg.solve_triangular(
            lf.mH, a, upper=True, left=True, unitriangular=True
        )
    else:
        # Tall: the last m - k rows of L only receive dL.
        a = gu @ uf.mH - lf.mH @ gl.tril(-1)
        a = torch.linalg.solve_triangular(
            lf[..., :k, :].mH, a.triu(), upper=True, left=True, unitriangular=True
        )
        a = torch.cat([a + gl[..., :k, :].tril(-1), gl[..., k:, :]], dim=-2)
        a = torch.linalg.solve_triangular(uf.mH, a, upper=False, left=False)
    return p @ a if pivot else a


@pytest.mark.linalg_lu_backward
@pytest.mark.parametrize("shape", _LU_BWD_SHAPES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
@pytest.mark.parametrize("pivot", _PIVOT_VALUES)
def test_linalg_lu_backward(shape, dtype, pivot):
    torch.manual_seed(20261208)
    inp = _make_input(shape, pivot, DEVICE, dtype)

    gems_inp = inp.detach().clone().requires_grad_(True)
    P, L, U = flag_gems.linalg_lu(gems_inp, pivot=pivot)
    grad_L = torch.randn_like(L)
    grad_U = torch.randn_like(U)

    # The reference uses the candidate's own factors, so any difference is the
    # backward rule itself rather than the factorization's rounding.
    expected = _lu_backward_reference(
        grad_L, grad_U, P.detach(), L.detach(), U.detach(), pivot
    )

    # The custom autograd node must be the one propagating the gradient, and P
    # must stay non-differentiable like the native permutation output.
    grad_fn = type(L.grad_fn).__name__ if L.grad_fn is not None else ""
    assert "LinalgLuBackward" in grad_fn, grad_fn
    assert L.requires_grad and U.requires_grad
    assert not P.requires_grad

    (res_grad,) = torch.autograd.grad((L, U), (gems_inp,), (grad_L, grad_U))

    assert res_grad.shape == inp.shape
    assert res_grad.dtype == dtype
    assert torch.isfinite(res_grad).all(), "backward produced non-finite values"
    utils.gems_assert_close(res_grad, expected, dtype, atol=_grad_atol(expected, dtype))


@pytest.mark.linalg_lu_backward
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_backward_matches_native(dtype):
    """Cross-check against native autograd on the same input matrix.

    Both sides differentiate the same functional, so the only difference is
    the rounding of the forward factorization and of the backward kernels.
    """
    torch.manual_seed(20261209)
    # A small square factorization isolates the native autograd comparison.
    shape = (16, 16)
    inp = _make_input(shape, True, DEVICE, dtype)

    gems_inp = inp.detach().clone().requires_grad_(True)
    P, L, U = flag_gems.linalg_lu(gems_inp)
    grad_L = torch.randn_like(L)
    grad_U = torch.randn_like(U)
    (res_grad,) = torch.autograd.grad((L, U), (gems_inp,), (grad_L, grad_U))

    # Native autograd on the reference device; the upstream gradients move
    # with it because a CPU reference cannot accept CUDA tensors.
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_(True)
    ref_P, ref_L, ref_U = torch.linalg.lu(ref_inp)
    (ref_grad,) = torch.autograd.grad(
        (ref_L, ref_U),
        (ref_inp,),
        (utils.to_reference(grad_L, False), utils.to_reference(grad_U, False)),
    )

    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=_grad_atol(ref_grad, dtype))


@pytest.mark.linalg_lu_backward
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_lu_backward_single_factor(dtype):
    """Only ``U`` carries an upstream gradient; ``L_grad`` must act as zeros."""
    torch.manual_seed(20261210)
    # Batched tall matrices exercise gradients from only the U factor.
    shape = (4, 8, 6)
    inp = _make_input(shape, True, DEVICE, dtype)

    gems_inp = inp.detach().clone().requires_grad_(True)
    P, L, U = flag_gems.linalg_lu(gems_inp)
    grad_U = torch.randn_like(U)
    (res_grad,) = torch.autograd.grad((U,), (gems_inp,), (grad_U,))

    expected = _lu_backward_reference(
        torch.zeros_like(L).detach(),
        grad_U,
        P.detach(),
        L.detach(),
        U.detach(),
        True,
    )
    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(res_grad, expected, dtype, atol=_grad_atol(expected, dtype))


@pytest.mark.linalg_lu_backward
def test_linalg_lu_backward_noncontiguous():
    """A transposed (non-contiguous) input must produce a correct gradient."""
    torch.manual_seed(20261211)
    base = torch.randn(6, 8, dtype=torch.float32, device=DEVICE)
    inp = base.t()
    assert not inp.is_contiguous()

    gems_inp = inp.detach().clone().requires_grad_(True)
    P, L, U = flag_gems.linalg_lu(gems_inp)
    grad_L = torch.randn_like(L)
    grad_U = torch.randn_like(U)
    (res_grad,) = torch.autograd.grad((L, U), (gems_inp,), (grad_L, grad_U))

    expected = _lu_backward_reference(
        grad_L, grad_U, P.detach(), L.detach(), U.detach(), True
    )
    assert res_grad.shape == inp.shape
    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(
        res_grad, expected, torch.float32, atol=_grad_atol(expected, torch.float32)
    )


@pytest.mark.linalg_lu_backward
def test_linalg_lu_backward_forward_unchanged():
    """The gradient path must not change the forward values or the no-grad path."""
    torch.manual_seed(20261212)
    inp = torch.randn(16, 16, dtype=torch.float32, device=DEVICE)
    plain = flag_gems.linalg_lu(inp)
    grad_inp = inp.detach().clone().requires_grad_(True)
    tracked = flag_gems.linalg_lu(grad_inp)
    for got, expected in (
        (tracked.P, plain.P),
        (tracked.L, plain.L),
        (tracked.U, plain.U),
    ):
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        utils.gems_assert_close(
            got.detach(), utils.to_reference(expected.detach()), inp.dtype
        )

    # The gradient must still flow through the unchanged forward.
    grad_L = torch.randn_like(tracked.L)
    grad_U = torch.randn_like(tracked.U)
    (res_grad,) = torch.autograd.grad(
        (tracked.L, tracked.U), (grad_inp,), (grad_L, grad_U)
    )
    expected_grad = _lu_backward_reference(
        grad_L.detach(),
        grad_U.detach(),
        tracked.P.detach(),
        tracked.L.detach(),
        tracked.U.detach(),
        True,
    )
    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(
        res_grad,
        utils.to_reference(expected_grad),
        inp.dtype,
        atol=_grad_atol(expected_grad, inp.dtype),
    )
