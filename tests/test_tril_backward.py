import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Square, tall, wide, degenerate (single row/column) and 3-D shapes; the
# off-diagonal extents exercise both sides of every diagonal offset.
SHAPES = [(1, 1), (2, 2), (4, 7), (33, 17), (8, 1), (1, 9), (3, 5, 7)]


@pytest.mark.tril_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("diagonal", [-2, -1, 0, 1, 3])
def test_tril_backward(shape, dtype, diagonal):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True).requires_grad_(True)
    (ref_grad,) = torch.autograd.grad(
        torch.tril(ref_x, diagonal), ref_x, utils.to_reference(grad)
    )

    res_grad = flag_gems.tril_backward(grad, x, diagonal)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.tril_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tril_backward_noncontiguous(dtype):
    x = torch.randn((7, 5), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((7, 5), dtype=dtype, device=flag_gems.device).t()
    ref_x = utils.to_reference(x.detach(), True).requires_grad_(True)
    (ref_grad,) = torch.autograd.grad(
        torch.tril(ref_x, 1), ref_x, utils.to_reference(grad)
    )
    res_grad = flag_gems.tril_backward(grad, x, 1)
    utils.gems_assert_close(res_grad, ref_grad, dtype)
