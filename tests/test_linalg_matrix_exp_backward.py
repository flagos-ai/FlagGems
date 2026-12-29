import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

# ``linalg_matrix_exp`` has no standalone ATen backward operator: PyTorch's
# autograd formula is the C++ ``linalg_matrix_exp_differential`` helper, i.e.
# the Frechet derivative of the matrix exponential. The backward is therefore
# exercised through the autograd of the forward operator, and the inputs are
# batches of square matrices instead of the generic pointwise shapes.
MATRIX_EXP_BACKWARD_SHAPES = (
    [(2, 2), (16, 16), (3, 8, 8)]
    if QUICK_MODE
    else [
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 5),
        (8, 8),
        (16, 16),
        (4, 6, 6),
        (2, 3, 5, 5),
    ]
)
# The matrix exponential reference supports float32/64, but not float16/bfloat16.
MATRIX_EXP_BACKWARD_DTYPES = [torch.float32] + (
    [torch.float64] if utils.fp64_is_supported else []
)


def _scaled_randn(shape, dtype):
    n = shape[-1]
    return torch.randn(shape, dtype=dtype, device=flag_gems.device) / math.sqrt(n)


def _reference_leaf(inp):
    return utils.to_reference(inp, upcast=True).requires_grad_(True)


def _grad_pair(inp, out_grad):
    """Run the native and Gems autograd chains on independent leaves."""
    ref_inp = _reference_leaf(inp)
    res_inp = inp.detach().clone().requires_grad_(True)
    ref_out_grad = utils.to_reference(out_grad, upcast=True)

    ref_grad = torch.autograd.grad(
        torch.linalg.matrix_exp(ref_inp), ref_inp, ref_out_grad
    )[0]

    res_out = flag_gems.linalg_matrix_exp(res_inp)
    assert res_out.requires_grad
    assert res_out.grad_fn is not None
    res_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]
    return res_grad, ref_grad


@pytest.mark.linalg_matrix_exp_backward
@pytest.mark.parametrize("shape", MATRIX_EXP_BACKWARD_SHAPES)
@pytest.mark.parametrize("dtype", MATRIX_EXP_BACKWARD_DTYPES)
def test_linalg_matrix_exp_backward(shape, dtype):
    n = shape[-1]
    inp = _scaled_randn(shape, dtype)
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    res_grad, ref_grad = _grad_pair(inp, out_grad)

    assert res_grad.shape == inp.shape
    assert res_grad.dtype == inp.dtype
    # The differential exponentiates a 2n x 2n block matrix, so the tolerance
    # grows with that contraction dimension (cf. test_matrix_exp_backward).
    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=2 * n)


@pytest.mark.linalg_matrix_exp_backward
@pytest.mark.parametrize("dtype", MATRIX_EXP_BACKWARD_DTYPES)
def test_linalg_matrix_exp_backward_batched(dtype):
    # Several batch dimensions plus a matrix larger than the small-matrix tile.
    shape = (3, 2, 33, 33)
    inp = _scaled_randn(shape, dtype)
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    res_grad, ref_grad = _grad_pair(inp, out_grad)

    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=2 * shape[-1])


@pytest.mark.linalg_matrix_exp_backward
@pytest.mark.parametrize("dtype", MATRIX_EXP_BACKWARD_DTYPES)
def test_linalg_matrix_exp_backward_noncontiguous(dtype):
    # The saved input is reshaped by the backward, so a non-contiguous leaf
    # must still produce the native gradient.
    shape = (2, 3, 8, 8)
    base = _scaled_randn(shape, dtype)
    inp = base.transpose(-1, -2)
    assert not inp.is_contiguous()
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    res_grad, ref_grad = _grad_pair(inp, out_grad)

    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=2 * shape[-1])


@pytest.mark.linalg_matrix_exp_backward
@pytest.mark.parametrize("dtype", MATRIX_EXP_BACKWARD_DTYPES)
def test_linalg_matrix_exp_backward_zero_grad_output(dtype):
    # A zero upstream gradient must produce a zero gradient, including for the
    # batched block-matrix path.
    shape = (2, 4, 4)
    inp = _scaled_randn(shape, dtype)
    out_grad = torch.zeros(shape, dtype=dtype, device=flag_gems.device)

    res_grad, ref_grad = _grad_pair(inp, out_grad)

    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=2 * shape[-1])
    assert torch.count_nonzero(res_grad) == 0


@pytest.mark.linalg_matrix_exp_backward
@pytest.mark.parametrize("dtype", MATRIX_EXP_BACKWARD_DTYPES)
def test_linalg_matrix_exp_backward_no_grad_input(dtype):
    # An input that does not require grad must keep the plain forward path.
    inp = _scaled_randn((2, 3, 3), dtype)
    out = flag_gems.linalg_matrix_exp(inp)
    assert not out.requires_grad
    assert out.grad_fn is None
    utils.gems_assert_close(
        out, torch.linalg.matrix_exp(utils.to_reference(inp)), dtype, reduce_dim=3
    )

    # The same values as a differentiable leaf must still backpropagate the
    # upstream gradient through the Gems forward.
    out_grad = torch.randn((2, 3, 3), dtype=dtype, device=flag_gems.device)
    res_grad, ref_grad = _grad_pair(inp, out_grad)
    utils.gems_assert_close(res_grad, ref_grad, dtype, reduce_dim=3)
