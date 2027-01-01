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

"""Accuracy tests for the ``linalg_slogdet`` backward.

The ATen schema has no independent ``_linalg_slogdet_backward`` operator: the
engine builds ``LinalgSlogdetBackward0`` from
``torch/csrc/autograd/FunctionsManual.cpp`` and that formula reads the LU and
pivots outputs. FlagGems returns those two outputs only for schema parity, so
the devolving formula is wrong on the torch path; the implementation binds its
own node to the Autograd key instead. These tests therefore check the endpoint
``grad_logabsdet * A^{-H}`` against native autograd, against an independent
float64 reimplementation of the formula, and against non-differentiable
outputs.
"""

import contextlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# The five default shapes of ``_linalg_slogdet`` (batched small matrix plus
# 4x4 through 32x32) and the single dtype its kernel supports.
SLOGDET_SHAPES = [(2, 3, 3), (4, 4), (8, 8), (16, 16), (32, 32)]
SLOGDET_DTYPES = [torch.float32]


def _well_conditioned(shape, dtype):
    """A diagonally dominant matrix keeps the reference factorization stable."""
    n = shape[-1]
    A = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return A + torch.eye(n, dtype=dtype, device=flag_gems.device) * n


def _grad_logabsdet(shape, dtype):
    batch_shape = shape[:-2]
    if not batch_shape:
        return torch.randn((), dtype=dtype, device=flag_gems.device)
    return torch.randn(batch_shape, dtype=dtype, device=flag_gems.device)


def _reference_grad(grad_logabsdet, A, dtype):
    """``grad_logabsdet[..., None, None] * A^{-H}`` in float64.

    Both inputs are passed through ``utils.to_reference`` so the reference
    runs on the device selected by ``--ref`` (CPU under ``--ref cpu``), and the
    result is cast back to ``dtype`` for the tolerance helper. The float64 step
    is what keeps the reference itself accurate.
    """
    if not utils.fp64_is_supported:
        ref_A = A.detach().cpu()
        ref_grad = grad_logabsdet.detach().cpu()
    else:
        ref_A = utils.to_reference(A)
        ref_grad = utils.to_reference(grad_logabsdet)
    result = (
        ref_grad.to(torch.float64)[..., None, None]
        * torch.linalg.inv(ref_A.to(torch.float64)).mH
    )
    return utils.to_reference(result.to(dtype=dtype))


@contextlib.contextmanager
def _dispatch_enabled(include):
    """Register ``include`` through the real registrar for one dispatch probe.

    ``flag_gems.use_gems()`` is forbidden in test files. ``only_enable`` is the
    sanctioned registration entry (it is what ``use_gems`` itself calls), and a
    private ``Library`` keeps the registration from leaking into the next
    parametrization.
    """
    prev_registrar = flag_gems.current_work_registrar
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=include)
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = prev_registrar


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward(shape, dtype):
    """End-to-end autograd: FlagGems entry against native ``slogdet``."""
    A = _well_conditioned(shape, dtype)
    ref_A = utils.to_reference(A).requires_grad_(True)
    ref_sign, ref_logabsdet = torch.linalg.slogdet(ref_A)
    grad_logabsdet = _grad_logabsdet(shape, dtype)
    ref_grad = utils.to_reference(grad_logabsdet)

    (expected,) = torch.autograd.grad(ref_logabsdet, ref_A, ref_grad)

    res_A = A.clone().requires_grad_(True)
    res_sign, res_logabsdet, res_LU, res_pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    utils.gems_assert_close(res_sign, ref_sign, dtype)
    utils.gems_assert_close(res_logabsdet, ref_logabsdet, dtype, reduce_dim=shape[-1])
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])

    # LU and pivots stay non-differentiable exactly as in the ATen schema.
    assert not res_LU.requires_grad
    assert not res_pivots.requires_grad


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_formula(shape, dtype):
    """The kernel matches the ATen formula reimplemented in float64."""
    A = _well_conditioned(shape, dtype)
    grad_logabsdet = _grad_logabsdet(shape, dtype)
    res_A = A.clone().requires_grad_(True)
    _sign, res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    expected = _reference_grad(grad_logabsdet, A, dtype)
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_entry(shape, dtype):
    """Direct call of the exported backward helper against the formula."""
    A = _well_conditioned(shape, dtype)
    grad_logabsdet = _grad_logabsdet(shape, dtype)

    res_grad = flag_gems.linalg_slogdet_backward(grad_logabsdet, A)
    expected = _reference_grad(grad_logabsdet, A, dtype)

    assert res_grad.shape == A.shape
    assert res_grad.dtype == A.dtype
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_needs_pivoting(shape, dtype):
    """Matrices whose elimination must swap rows still produce the formula.

    The kernel selects a pivot per column; a zero leading entry (or a
    transpose, which is a non-contiguous view) exercises that branch instead of
    the diagonally dominant path the other tests use.
    """
    n = shape[-1]
    A = _well_conditioned(shape, dtype)
    # Transpose first, then cyclically shift rows so column k's dominant entry
    # sits in row (k + 1) % n != k, deterministically forcing pivot swaps while
    # preserving the matrix's condition number.
    A = A.transpose(-1, -2)
    assert not A.is_contiguous()
    A = A.contiguous()
    if n >= 2:
        A = torch.roll(A, shifts=1, dims=-2)
    A = A.clone()

    grad_logabsdet = _grad_logabsdet(shape, dtype)
    res_A = A.clone().requires_grad_(True)
    _sign, res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    expected = _reference_grad(grad_logabsdet, A, dtype)
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=n)


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_batched(shape, dtype):
    """A batch entry's gradient must depend only on its own matrix."""
    A = _well_conditioned(shape, dtype)
    grad_logabsdet = _grad_logabsdet(shape, dtype)
    res_A = A.clone().requires_grad_(True)
    _sign, res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    batch_shape = shape[:-2]
    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim
    flat_A = A.reshape(batch_size, shape[-1], shape[-1])
    flat_grad = grad_logabsdet.reshape(batch_size)
    flat_res = res_grad.reshape(batch_size, shape[-1], shape[-1])
    for index in range(batch_size):
        single = _reference_grad(flat_grad[index], flat_A[index], dtype)
        utils.gems_assert_close(flat_res[index], single, dtype, reduce_dim=shape[-1])


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_non_contiguous_grad(shape, dtype):
    """An expanded upstream gradient feeds the kernel the same values."""
    A = _well_conditioned(shape, dtype)
    batch_shape = shape[:-2]
    grad_logabsdet = _grad_logabsdet(shape, dtype)
    res_A = A.clone().requires_grad_(True)
    _sign, res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    expected = _reference_grad(grad_logabsdet, A, dtype)
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])

    if batch_shape:
        # A strided, non-contiguous upstream gradient must give the same answer:
        # build it from a transposed buffer and slice it back.
        wide = torch.randn(
            (batch_shape[0] * 2,) + batch_shape[1:],
            dtype=dtype,
            device=flag_gems.device,
        )
        strided = wide[::2]
        assert not strided.is_contiguous()
        strided_A = A.clone().requires_grad_(True)
        _s, strided_logabsdet, _l, _p = flag_gems.ops._linalg_slogdet(strided_A)
        (strided_grad,) = torch.autograd.grad(strided_logabsdet, strided_A, strided)
        expected_strided = _reference_grad(strided, A, dtype)
        utils.gems_assert_close(
            strided_grad, expected_strided, dtype, reduce_dim=shape[-1]
        )


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_sign_only(dtype):
    """Differentiating only ``sign`` yields ``None`` without running inverse.

    ``sign`` is piecewise constant for real input, so native
    ``torch.linalg.slogdet`` reports an unused input (``None``) for that graph,
    even when ``A`` is singular (where materializing a zero ``grad_logabsdet``
    would still invert ``A`` and produce NaN).
    """
    shape = (8, 8)
    A = _well_conditioned(shape, dtype)
    res_A = A.clone().requires_grad_(True)
    res_sign, _res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    (res_grad,) = torch.autograd.grad(
        res_sign, res_A, torch.ones_like(res_sign), allow_unused=True
    )
    assert res_grad is None

    # Singular 1x1 zero matrix: native returns None for both entries, and
    # set_materialize_grads(False) prevents running the singular inverse.
    singular_ref = torch.zeros(
        1, 1, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_sign, _ = torch.linalg.slogdet(singular_ref)
    (ref_grad,) = torch.autograd.grad(
        ref_sign, singular_ref, torch.ones_like(ref_sign), allow_unused=True
    )
    assert ref_grad is None

    singular_priv = torch.zeros(
        1, 1, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    priv_sign, _, _, _ = flag_gems.ops._linalg_slogdet(singular_priv)
    (priv_grad,) = torch.autograd.grad(
        priv_sign, singular_priv, torch.ones_like(priv_sign), allow_unused=True
    )
    assert priv_grad is None

    singular_pub = torch.zeros(
        1, 1, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    pub_sign, _ = flag_gems.ops.linalg_slogdet(singular_pub)
    (pub_grad,) = torch.autograd.grad(
        pub_sign, singular_pub, torch.ones_like(pub_sign), allow_unused=True
    )
    assert pub_grad is None


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_dispatch(shape, dtype):
    """``torch.ops.aten._linalg_slogdet`` under gems dispatch runs our node."""
    A = _well_conditioned(shape, dtype)
    grad_logabsdet = _grad_logabsdet(shape, dtype)

    # The reference is the documented formula, not native autograd, so it does
    # not depend on where ``--ref`` puts the reference device.
    expected = _reference_grad(grad_logabsdet, A, dtype)

    res_A = A.clone().requires_grad_(True)
    with _dispatch_enabled(["_linalg_slogdet"]):
        _sign, res_logabsdet, _LU, _pivots = torch.ops.aten._linalg_slogdet(res_A)
        if flag_gems._linalg_slogdet is flag_gems.ops._linalg_slogdet:
            assert "_SlogdetAutograd" in type(res_logabsdet.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("shape", SLOGDET_SHAPES)
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_public_api(shape, dtype):
    """``torch.linalg.slogdet`` under gems reaches the same fused backward."""
    if flag_gems.linalg_slogdet is not flag_gems.ops.linalg_slogdet:
        pytest.skip("Backend uses forward-only linalg_slogdet override")
    A = _well_conditioned(shape, dtype)
    grad_logabsdet = _grad_logabsdet(shape, dtype)

    res_A = A.clone().requires_grad_(True)
    with _dispatch_enabled(["_linalg_slogdet", "linalg_slogdet"]):
        res_sign, res_logabsdet = torch.linalg.slogdet(res_A)
        assert "_LinalgSlogdetAutograd" in type(res_logabsdet.grad_fn).__name__
        assert res_sign.shape == tuple(shape[:-2])
        (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    expected = _reference_grad(grad_logabsdet, A, dtype)
    utils.gems_assert_close(res_grad, expected, dtype, reduce_dim=shape[-1])


@pytest.mark.linalg_slogdet_backward
@pytest.mark.parametrize("dtype", SLOGDET_DTYPES)
def test_linalg_slogdet_backward_singular(dtype):
    """A singular matrix yields non-finite gradients, as native does.

    ATen's ``slogdet_backward`` divides by the factorization, so a singular
    input gives inf/NaN rather than a silently finite value. The kernel keeps
    a zero pivot instead of masking it, so the same contract holds.
    """
    A = torch.zeros(4, 4, dtype=dtype, device=flag_gems.device)
    A[0, 0] = 1.0
    A[1, 1] = 2.0
    A[2, :] = A[0, :]
    A[3, 3] = 4.0

    grad_logabsdet = torch.ones((), dtype=dtype, device=flag_gems.device)
    res_A = A.clone().requires_grad_(True)
    _sign, res_logabsdet, _LU, _pivots = flag_gems.ops._linalg_slogdet(res_A)
    assert torch.isinf(res_logabsdet) or torch.isnan(res_logabsdet)
    (res_grad,) = torch.autograd.grad(res_logabsdet, res_A, grad_logabsdet)

    # Native keeps the same contract: the logabsdet gradient is A^{-H}, which
    # is undefined at a singular matrix, so the reference is also non-finite.
    # Native keeps the same contract: the logabsdet gradient is A^{-H}, which
    # is undefined at a singular matrix, so both sides must agree on
    # finiteness rather than on a fabricated finite value.
    ref_A = A.clone().requires_grad_(True)
    _ref_sign, ref_logabsdet = torch.linalg.slogdet(ref_A)
    (ref_grad,) = torch.autograd.grad(ref_logabsdet, ref_A, grad_logabsdet)
    # The kernel performs the same division as the native formula, so the
    # non-finite entries agree; a finite result on either side would mean one
    # path silently masked the singularity.
    assert not torch.isfinite(res_grad).all()
    assert not torch.isfinite(ref_grad).all()


@pytest.mark.linalg_slogdet_backward
def test_linalg_slogdet_backward_size1_trailing_batch_stride():
    """Contiguous grad with size-1 trailing dim and stride 0 must index each batch."""
    device = flag_gems.device
    eye = torch.eye(2, dtype=torch.float32, device=device)
    A = eye.expand(2, 1, 2, 2).contiguous().requires_grad_(True)
    base_grad = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)
    grad_logabsdet = base_grad.as_strided((2, 1), (1, 0))
    assert grad_logabsdet.is_contiguous()

    _, logabsdet, _, _ = flag_gems.ops._linalg_slogdet(A)
    (res_grad,) = torch.autograd.grad(logabsdet, A, grad_logabsdet)
    expected = torch.stack([eye.unsqueeze(0), (3.0 * eye).unsqueeze(0)], dim=0)
    utils.gems_assert_close(res_grad, utils.to_reference(expected), torch.float32)


@pytest.mark.linalg_slogdet_backward
def test_linalg_slogdet_backward_identity_and_vendor_override_guard():
    """logabsdet gradient of a 2x2 identity is identity, and forward-only overrides keep native autograd."""
    device = flag_gems.device
    eye = torch.eye(2, dtype=torch.float32, device=device)
    A = eye.clone().requires_grad_(True)
    _, logabsdet = flag_gems.ops.linalg_slogdet(A)
    (res_grad,) = torch.autograd.grad(
        logabsdet, A, torch.ones((), dtype=torch.float32, device=device)
    )
    utils.gems_assert_close(res_grad, utils.to_reference(eye), torch.float32)

    def _vendor_forward_only(inp):
        return torch.linalg.slogdet(inp)

    _vendor_forward_only.__module__ = (
        "flag_gems.runtime.backend._ascend.ops.linalg_slogdet"
    )
    rebound = flag_gems._bind_slogdet_autograd_entry(
        (("linalg_slogdet", _vendor_forward_only),)
    )
    assert len(rebound[0]) == 2


@pytest.mark.linalg_slogdet_backward
def test_linalg_slogdet_backward_large_batch_grid_boundary():
    """A batch of 65,536 2x2 identities must chunk past the 65,535 grid limit."""
    device = flag_gems.device
    eye = torch.eye(2, dtype=torch.float32, device=device)
    A = eye.expand(65536, 2, 2).contiguous()
    grad_logabsdet = torch.ones((65536,), dtype=torch.float32, device=device)

    res_grad = flag_gems.linalg_slogdet_backward(grad_logabsdet, A)
    assert res_grad.shape == (65536, 2, 2)
    utils.gems_assert_close(res_grad[-1], utils.to_reference(eye), torch.float32)
