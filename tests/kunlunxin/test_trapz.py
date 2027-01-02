# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Kunlunxin trapz implementation.

The shared suite in ``tests/test_trapz.py`` covers the operator contract for
every backend. These cases cover behaviour that the backend implementation has
to provide on top of it:

* the backward pass over a reduction dimension that is longer than a single
  kernel tile, where a kernel that only writes the first tile leaves the rest
  of the gradient uninitialized;
* empty inputs, where the result shape and dtype depend on whether the
  reduction dimension itself is empty.

They are scoped to the backend implementation: they run only where the
backend-provided ``trapz`` is in charge.
"""

import pytest
import torch

import flag_gems
from tests import accuracy_utils as utils

pytestmark = [
    pytest.mark.trapz,
    pytest.mark.skipif(
        not flag_gems.trapz.__module__.endswith("_kunlunxin.ops.trapz"),
        reason="requires the Kunlunxin trapz implementation",
    ),
]


@pytest.mark.parametrize("shape, dim", [((4, 8192), -1), ((8192, 4), 0)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trapz_backward_large_reduction(shape, dim, dtype):
    """Backward must cover every column of a reduction dim longer than 4096.

    A kernel that only writes a single ``min(4096, N)`` wide tile leaves the
    tail of ``torch.empty`` gradients uninitialized, so the whole gradient --
    not just the first block -- is compared against the reference.
    """
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.trapezoid(ref_inp, dx=2.0, dim=dim)
    res_out = flag_gems.trapz(inp, dx=2.0, dim=dim)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trapz_empty_non_reduction_dim(dtype):
    """An empty non-reduction dim returns an empty result without a launch."""
    inp = torch.zeros((0, 5), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.trapezoid(ref_inp, dx=1.0, dim=-1)
    res_out = flag_gems.trapz(inp, dx=1.0, dim=-1)

    assert res_out.shape == (0,)
    assert ref_out.shape == (0,)
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.parametrize(
    "dtype, dim",
    [(torch.int32, 0), (torch.bool, 0), (torch.complex64, 0), (torch.int32, -1)],
)
def test_trapz_empty_input_dtype(dtype, dim):
    """Only an empty reduction axis bypasses dtype checks and promotion."""
    inp = torch.empty((0, 5), dtype=dtype, device=flag_gems.device)
    ref_out = torch.trapezoid(inp.cpu(), dx=1.0, dim=dim)
    res_out = flag_gems.trapz(inp, dx=1.0, dim=dim)

    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    assert torch.equal(res_out.cpu(), ref_out)
