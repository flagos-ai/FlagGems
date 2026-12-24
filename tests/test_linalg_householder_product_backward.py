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

"""Accuracy tests for the backward of ``linalg_householder_product``.

ATen registers no ``linalg_householder_product_backward`` schema: native
PyTorch differentiates the forward with the engine-generated
``HouseholderProductBackward0`` node.  FlagGems wraps its Triton forward in
``_HouseholderProductFunction`` whose backward runs the Triton kernel in
``flag_gems.ops.linalg_householder_product``, so these tests drive the real
autograd chain of ``flag_gems.linalg_householder_product`` and compare both
input gradients against native PyTorch evaluated in float64 from the same
``(h, tau, grad)`` triple.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import _SKIP_FP64

# (m, n) with m >= n.  Covers the forward test shapes plus square and larger
# reductions over the reflector index.
HOUSEHOLDER_BWD_SHAPES = [
    (4, 3),
    (8, 5),
    (8, 8),
    (16, 8),
    (16, 16),
    (32, 16),
    (32, 32),
    (64, 32),
    (64, 64),
]

# (batch, m, n) shapes, matching the batched forward tests.
HOUSEHOLDER_BWD_BATCH_SHAPES = [
    (2, 8, 5),
    (3, 16, 8),
    (2, 16, 16),
    (2, 32, 16),
]

# The Triton kernels compute in fp32; fp64 storage only follows the forward's
# contract, so the comparison is performed at fp32 precision on both sides.
# CUDA geqrf supports float32/float64; fp16/bfloat16 are unsupported.
HOUSEHOLDER_BWD_FLOAT_DTYPES = [
    torch.float32,
    pytest.param(torch.float64, marks=_SKIP_FP64),
]


def _householder_pair(shape, dtype, seed=20261208):
    """A valid ``(h, tau)`` pair produced by geqrf in the target dtype."""
    torch.manual_seed(seed)
    a = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    h, tau = torch.geqrf(a)
    return h.to(dtype), tau.to(dtype)


def _reference_input(tensor):
    # GCU native backward can give incorrect batched gradients, and its max
    # reduction aborts when assert_close tries to report a mismatch. Keep
    # the FlagGems computation on GCU and compare against CPU ATen in fp64.
    if flag_gems.vendor_name == "enflame":
        return tensor.detach().cpu().double()
    return utils.to_reference(tensor.detach(), True)


def _reference_grads(h, tau, grad):
    """Native autograd on the reference device, evaluated in high precision."""
    ref_h = _reference_input(h).requires_grad_(True)
    ref_tau = _reference_input(tau).requires_grad_(True)
    ref_grad = _reference_input(grad)
    ref_q = torch.linalg.householder_product(ref_h, ref_tau)
    return torch.autograd.grad(ref_q, (ref_h, ref_tau), ref_grad)


def _assert_grads_close(got_h, got_tau, exp_h, exp_tau, dtype):
    """Compare both input gradients; the reference is fp64, the kernels fp32."""
    utils.gems_assert_close(got_h, exp_h, dtype)
    utils.gems_assert_close(got_tau, exp_tau, dtype)


def _assert_only_lower_active(grad_A, k):
    """The forward reads only the strictly-lower part of the first k columns."""
    assert torch.equal(grad_A, grad_A.tril(-1)), "gradient leaked outside the input"
    if k < grad_A.shape[-1]:
        assert torch.count_nonzero(grad_A[..., :, k:]) == 0


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize("shape", HOUSEHOLDER_BWD_SHAPES)
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward(shape, dtype):
    h, tau = _householder_pair(shape, dtype)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau)
    # The custom autograd node must be the one propagating the gradient.
    assert "HouseholderProduct" in type(res_q.grad_fn).__name__
    res_h, res_tau = torch.autograd.grad((res_q,), (h, tau), (grad,))

    exp_h, exp_tau = _reference_grads(h, tau, grad)
    _assert_grads_close(res_h, res_tau, exp_h, exp_tau, dtype)
    _assert_only_lower_active(res_h, tau.shape[-1])


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize("shape", HOUSEHOLDER_BWD_BATCH_SHAPES)
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward_batched(shape, dtype):
    h, tau = _householder_pair(shape, dtype)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau)
    res_h, res_tau = torch.autograd.grad((res_q,), (h, tau), (grad,))

    exp_h, exp_tau = _reference_grads(h, tau, grad)
    _assert_grads_close(res_h, res_tau, exp_h, exp_tau, dtype)
    _assert_only_lower_active(res_h, tau.shape[-1])


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize("shape", [(16, 8), (2, 16, 8)])
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward_partial_grads(shape, dtype):
    """Only one of the two differentiable inputs asks for a gradient."""
    h, tau = _householder_pair(shape, dtype)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau.detach())
    (res_h,) = torch.autograd.grad((res_q,), (h,), (grad,))
    exp_h, _ = _reference_grads(h, tau.detach(), grad)
    utils.gems_assert_close(res_h, exp_h, dtype)

    h, tau = _householder_pair(shape, dtype)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h.detach(), tau)
    (res_tau,) = torch.autograd.grad((res_q,), (tau,), (grad,))
    _, exp_tau = _reference_grads(h.detach(), tau, grad)
    utils.gems_assert_close(res_tau, exp_tau, dtype)


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize(
    "m, n, k", [(8, 6, 4), (10, 8, 5), (16, 12, 7), (32, 24, 11), (48, 35, 13)]
)
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward_fewer_reflectors(m, n, k, dtype):
    """``k < n``: the trailing columns are identity columns of the forward."""
    h, tau = _householder_pair((m, n), dtype)
    tau = tau[..., :k].contiguous()
    grad = torch.randn(m, n, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau)
    res_h, res_tau = torch.autograd.grad((res_q,), (h, tau), (grad,))

    exp_h, exp_tau = _reference_grads(h, tau, grad)
    _assert_grads_close(res_h, res_tau, exp_h, exp_tau, dtype)
    _assert_only_lower_active(res_h, k)


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize("m, n", [(16, 8), (32, 16), (24, 24)])
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward_noncontiguous(m, n, dtype):
    """Strided inputs are read through their strides, not flattened."""
    torch.manual_seed(20261209)
    a = torch.randn(m, n, dtype=torch.float32, device=flag_gems.device)
    h_contig, tau = torch.geqrf(a)
    # Same values in a column-strided layout: an even-column slice.
    storage = torch.randn(m, 2 * n, dtype=dtype, device=flag_gems.device)
    storage[:, ::2] = h_contig
    h = storage[:, ::2]
    assert not h.is_contiguous()
    tau = tau.to(dtype)
    grad = torch.randn(m, n, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau)
    res_h, res_tau = torch.autograd.grad((res_q,), (h, tau), (grad,))

    exp_h, exp_tau = _reference_grads(h, tau, grad)
    _assert_grads_close(res_h, res_tau, exp_h, exp_tau, dtype)


@pytest.mark.linalg_householder_product_backward
@pytest.mark.parametrize("dtype", HOUSEHOLDER_BWD_FLOAT_DTYPES)
def test_linalg_householder_product_backward_single_reflector(dtype):
    """The smallest nontrivial case: one reflector in a tall matrix."""
    h, tau = _householder_pair((5, 1), dtype)
    grad = torch.randn(5, 1, dtype=dtype, device=flag_gems.device)

    h.requires_grad_(True)
    tau.requires_grad_(True)
    res_q = flag_gems.linalg_householder_product(h, tau)
    res_h, res_tau = torch.autograd.grad((res_q,), (h, tau), (grad,))

    exp_h, exp_tau = _reference_grads(h, tau, grad)
    _assert_grads_close(res_h, res_tau, exp_h, exp_tau, dtype)


@pytest.mark.linalg_householder_product_backward
def test_linalg_householder_product_backward_empty():
    """Empty inputs produce empty gradients instead of launching a kernel."""
    h = torch.empty(4, 0, dtype=torch.float32, device=flag_gems.device)
    tau = torch.empty(0, dtype=torch.float32, device=flag_gems.device)
    h.requires_grad_(True)
    tau.requires_grad_(True)

    res_q = flag_gems.linalg_householder_product(h, tau)
    assert res_q.shape == (4, 0)
    res_h, res_tau = torch.autograd.grad(
        (res_q,), (h, tau), (torch.empty_like(res_q),), allow_unused=True
    )
    assert res_h.shape == (4, 0)
    assert res_tau.shape == (0,)
    utils.gems_assert_close(
        res_h, utils.to_reference(torch.empty_like(res_h)), torch.float32
    )
    utils.gems_assert_close(
        res_tau, utils.to_reference(torch.empty_like(res_tau)), torch.float32
    )


@pytest.mark.linalg_householder_product_backward
def test_linalg_householder_product_backward_triangle():
    # Three coordinate reflections. For r > j, dL/dh[r,j] is
    # -2 * (grad[r,j] - grad[j,r]) in the square part and -2 * grad[r,j]
    # in the last row. The upper triangle of h must be ignored.
    h = torch.tensor(
        [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0], [0.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=flag_gems.device,
        requires_grad=True,
    )
    tau = torch.full((3,), 2.0, dtype=h.dtype, device=h.device, requires_grad=True)
    grad = torch.arange(12, dtype=h.dtype, device=h.device).reshape(4, 3)
    q = flag_gems.linalg_householder_product(h, tau)
    dh, dtau = torch.autograd.grad(q, (h, tau), grad)

    expected = torch.tensor(
        [[0.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [-8.0, -4.0, 0.0], [-18.0, -20.0, -22.0]],
        dtype=h.dtype,
        device="cpu",
    )
    torch.testing.assert_close(dh.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        dtau.cpu(),
        torch.tensor([0.0, -4.0, -8.0], dtype=h.dtype, device="cpu"),
        atol=0,
        rtol=0,
    )
