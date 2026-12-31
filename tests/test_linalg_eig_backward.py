# Copyright 2026 The FlagOS Contributors.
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

"""Accuracy tests for the ``linalg_eig`` backward (autograd) path.

ATen registers no independent backward schema for ``eig``: the engine builds
``LinalgEigBackward0`` from ``derivatives.yaml`` and runs
``linalg_eig_backward`` with the general (non-Hermitian) formula

    grad_A = V^-H [ diag(grad_w) + M * Q ] V^H
    M = V^H grad_v - (V^H V) diag(Re diag(V^H grad_v))
    Q[i, j] = 1 / (conj(w[j]) - conj(w[i])),   zero on the diagonal

``V`` is only defined up to a per-column phase ``e^{i phi}``, so an eigenvector
gradient is meaningful only for a loss invariant under that gauge; native ATen
rejects every other loss.  All comparisons below therefore use such a loss
(``V diag(w) V^-1`` reconstruction, or an eigenvalue-only function of ``|w|``).

Two independent checks are made:

* ``test_linalg_eig_backward_matches_closed_form_exactly`` differentiates an
  explicit loss through ``flag_gems.linalg_eig`` to obtain the gradient with
  respect to ``A`` (i.e. the Triton backward runs), and compares it against a
  plain-PyTorch evaluation of the formula above on the *same* (w, V), isolating
  the kernel arithmetic from the forward's accuracy.
* ``test_linalg_eig_backward_gradients`` differentiates a real loss end to end
  through ``flag_gems.linalg_eig`` and through ``torch.linalg.eig`` and compares
  the gradients with respect to ``A``.
"""

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend linalg eig/pinv backward depends on the unsupported native SVD/eig path",
)

# Closed-form tolerance, relative to the gradient's own scale.  The reference
# below is evaluated in complex128, and the Triton solve reproduces it to a few
# 1e-7 relative (measured), i.e. at float32 rounding.
CLOSED_FORM_ATOL = 1e-5
# End-to-end tolerance, relative to the gradient's own scale.  The gradient is a
# similarity transform of ``diag(grad_w)`` scaled by ``1 / (w[j] - w[i])``, so
# the comparison is bounded by native's own complex64 backward and by the
# forward's eigenpair accuracy.
END_TO_END_ATOL = 5e-3


def _eig_backward_closed_form(grad_w, grad_v, w, v, dtype=torch.complex128):
    """Evaluate the ATen closed form from explicit ``(w, v, grad_w, grad_v)``.

    Built from plain PyTorch matrix products on purpose, so it shares no code
    with the Triton kernel.  Evaluated in complex128: the float32 path loses ~1e-3
    relative as soon as two eigenvalues are close, while the Triton solve stays
    at float32 rounding against this reference.
    """
    n = w.shape[-1]
    if flag_gems.vendor_name == "enflame":
        # gcu400 aten has no complex128 matmul; evaluate the reference on CPU.
        w = w.cpu()
        v = v.cpu()
        grad_w = grad_w.cpu() if grad_w is not None else None
        grad_v = grad_v.cpu() if grad_v is not None else None
    w = w.to(dtype)
    v = v.to(dtype)
    grad_w = grad_w.to(dtype) if grad_w is not None else None
    grad_v = grad_v.to(dtype) if grad_v is not None else None
    vh = v.mH
    vinv = torch.linalg.inv(v)
    gap = w[..., None, :] - w[..., None]
    eye = torch.eye(n, dtype=torch.bool, device=w.device)
    gap = torch.where(eye, torch.ones_like(gap), gap)
    f = torch.where(eye, torch.zeros_like(gap), 1.0 / gap)
    vg = vh @ (grad_v if grad_v is not None else torch.zeros_like(v))
    radial = vg.diagonal(dim1=-2, dim2=-1).real
    vg = vg - (vh @ v) * radial.unsqueeze(-2)
    scaled = f.conj() * vg
    if grad_w is not None:
        scaled = scaled + torch.diag_embed(grad_w)
    return (vinv.mH @ scaled @ vh).real


def _make_input(batch_shape, n, spectrum, device, seed=0):
    """Well-conditioned matrices with an orthogonal eigenvector matrix.

    A random matrix has an ill-conditioned eigenvector basis; the existing
    forward's residual is then amplified by ``cond(V)`` in the reconstruction
    ``V diag(w) V^-1``, and an end-to-end gradient comparison would measure the
    forward instead of the backward.  Conjugating a diagonal (real spectrum) or
    block-rotation (complex-conjugate spectrum) matrix by an orthogonal ``Q``
    keeps ``cond(V) = 1`` while still exercising both spectral shapes.
    """
    torch.manual_seed(seed)
    full = (*batch_shape, n, n)
    q, _ = torch.linalg.qr(torch.randn(full, dtype=torch.float32, device=device))
    base = torch.zeros(full, dtype=torch.float32, device=device)
    if spectrum == "real":
        diag = torch.linspace(1.0, 1.0 + n - 1, n, dtype=torch.float32, device=device)
        base = base + torch.diag_embed(diag.expand(full[:-1]))
    else:
        i = 0
        while i + 1 < n:
            angle = 0.3 + 0.2 * i
            c = float(torch.cos(torch.tensor(angle)))
            s = float(torch.sin(torch.tensor(angle)))
            base[..., i, i] = c
            base[..., i + 1, i + 1] = c
            base[..., i, i + 1] = -s
            base[..., i + 1, i] = s
            i += 2
        if i < n:
            base[..., i, i] = 1.0 + i
    return (q @ base @ q.transpose(-2, -1)).contiguous()


def _reconstruction_loss(w, v, target):
    """Phase/sign invariant loss in the eigenpairs of ``A``."""
    if flag_gems.vendor_name == "enflame":
        # gcu400 complex inv backward aborts in aten mm on non-contiguous inputs.
        w = w.cpu()
        v = v.cpu()
        target = target.cpu()
    rebuilt = v @ torch.diag_embed(w) @ torch.linalg.inv(v)
    return ((rebuilt - target).abs() ** 2).sum()


@pytest.mark.linalg_eig_backward
@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (5, 5), (8, 8), (16, 16), (2, 4, 4)])
@pytest.mark.parametrize("has_grad_v", [True, False])
def test_linalg_eig_backward_matches_closed_form_exactly(shape, has_grad_v):
    """The Triton backward reproduces the ATen closed form.

    Autograd differentiates a gauge-invariant loss through ``flag_gems.linalg_eig``
    to produce the gradient with respect to ``A``; the reference evaluates the
    backward formula in plain PyTorch on the *same* ``(w, V)`` and the same
    upstream gradients, so this pins the kernel arithmetic to rounding rather
    than to the forward's eigenpair accuracy.
    """
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if flag_gems.vendor_name == "enflame":
        # Float32 rounding scales with cond(V); keep the probe well conditioned.
        _, ref_v = torch.linalg.eig(inp.cpu())
        while float(torch.linalg.cond(ref_v).max()) > 10.0:
            inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            _, ref_v = torch.linalg.eig(inp.cpu())
    inp.requires_grad_(True)
    w, v = flag_gems.linalg_eig(inp)

    torch.manual_seed(1)
    if has_grad_v:
        # Gauge-invariant reconstruction loss: depends on both outputs, so the
        # engine hands the backward a non-None grad_v.
        target = torch.randn(shape, dtype=torch.float32, device=inp.device)
        loss = _reconstruction_loss(w, v, target)
        grad_w, grad_v = torch.autograd.grad(loss, (w, v), retain_graph=True)
    else:
        # Eigenvalue-only loss: grad_v is consumed as None by the backward.
        coef = torch.randn(w.shape, dtype=torch.float32, device=inp.device)
        loss = (coef * w.real).sum()
        (grad_w,) = torch.autograd.grad(loss, w, retain_graph=True)
        grad_v = None

    (grad,) = torch.autograd.grad(loss, (inp,))

    ref_grad = _eig_backward_closed_form(
        grad_w.detach(),
        grad_v.detach() if grad_v is not None else None,
        w.detach(),
        v.detach(),
    )

    assert grad.shape == inp.shape and grad.dtype == inp.dtype
    scale = float(ref_grad.abs().max())
    utils.gems_assert_close(
        grad,
        utils.to_reference(ref_grad),
        inp.dtype,
        atol=float(CLOSED_FORM_ATOL * scale),
    )


@pytest.mark.linalg_eig_backward
@pytest.mark.parametrize("shape", [(2, 3, 3), (1, 5, 5)])
def test_linalg_eig_backward_grad_w_only(shape):
    """``grad_v=None`` (eigenvalue-only loss) still solves the full backward."""
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    if flag_gems.vendor_name == "enflame":
        _, ref_v = torch.linalg.eig(inp.cpu())
        while float(torch.linalg.cond(ref_v).max()) > 10.0:
            inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            _, ref_v = torch.linalg.eig(inp.cpu())
    inp.requires_grad_(True)
    w, v = flag_gems.linalg_eig(inp)

    torch.manual_seed(2)
    coef = torch.randn(w.shape, dtype=torch.float32, device=inp.device)
    loss = (coef * w.real).sum() + (coef * w.imag).sum()
    # Computing the gradient with respect to ``w`` first proves the loss does not
    # depend on ``v``; the backward then receives grad_v=None.
    (grad_w,) = torch.autograd.grad(loss, w, retain_graph=True)
    (grad,) = torch.autograd.grad(loss, (inp,))

    ref_grad = _eig_backward_closed_form(grad_w.detach(), None, w.detach(), v.detach())
    scale = float(ref_grad.abs().max())
    utils.gems_assert_close(
        grad,
        utils.to_reference(ref_grad),
        inp.dtype,
        atol=float(CLOSED_FORM_ATOL * scale),
    )


@pytest.mark.linalg_eig_backward
@pytest.mark.parametrize("spectrum", ["real", "complex"])
@pytest.mark.parametrize("shape", [(2, 4, 4), (5, 5), (8, 8), (16, 16)])
def test_linalg_eig_backward_gradients(shape, spectrum):
    """Invariant-loss gradients match native autograd end to end."""
    n = shape[-1]
    batch_shape = shape[:-2]
    inp = _make_input(batch_shape, n, spectrum, flag_gems.device)
    torch.manual_seed(7)
    target = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "enflame":
        ref_inp = ref_inp.cpu()
    ref_inp = ref_inp.requires_grad_(True)
    ref_target = target.to(ref_inp.device)
    inp = inp.requires_grad_(True)

    ref_w, ref_v = torch.linalg.eig(ref_inp)
    (ref_grad,) = torch.autograd.grad(
        _reconstruction_loss(ref_w, ref_v, ref_target), (ref_inp,)
    )

    w, v = flag_gems.linalg_eig(inp)
    (grad,) = torch.autograd.grad(_reconstruction_loss(w, v, target), (inp,))

    assert grad.shape == inp.shape and grad.dtype == inp.dtype
    scale = float(ref_grad.abs().max())
    utils.gems_assert_close(
        grad.to(ref_grad.device),
        ref_grad,
        inp.dtype,
        atol=float(END_TO_END_ATOL * scale),
    )


@pytest.mark.linalg_eig_backward
@pytest.mark.parametrize("spectrum", ["real", "complex"])
@pytest.mark.parametrize("shape", [(3, 3), (5, 5), (8, 8)])
def test_linalg_eig_backward_eigenvalue_only(shape, spectrum):
    """A loss that uses only the eigenvalues exercises the ``grad_v=None`` path.

    ``|w|^2`` and ``|w|^4`` are symmetric in the eigenvalues, so they do not
    depend on the (arbitrary) order the forward emits them in.
    """
    n = shape[-1]
    inp = _make_input((), n, spectrum, flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "enflame":
        ref_inp = ref_inp.cpu()
    ref_inp = ref_inp.requires_grad_(True)
    inp = inp.requires_grad_(True)

    ref_w, _ = torch.linalg.eig(ref_inp)
    ref_loss = (ref_w.abs() ** 2).sum() + (ref_w.abs() ** 4).sum()
    (ref_grad,) = torch.autograd.grad(ref_loss, (ref_inp,))

    w, v = flag_gems.linalg_eig(inp)
    loss = (w.abs() ** 2).sum() + (w.abs() ** 4).sum()
    (grad,) = torch.autograd.grad(loss, (inp,))

    scale = float(ref_grad.abs().max())
    utils.gems_assert_close(
        grad.to(ref_grad.device),
        ref_grad,
        inp.dtype,
        atol=float(END_TO_END_ATOL * scale),
    )


@pytest.mark.linalg_eig_backward
# Non-normal real matrices have nonorthogonal eigenvectors; both real and
# conjugate-pair spectra exercise the eigenvector normalization projection.
@pytest.mark.parametrize("shape", [(5, 5), (2, 5, 5)])
@pytest.mark.parametrize("seed", [13, 29])
@pytest.mark.parametrize("spectrum", ["random", "complex"])
def test_linalg_eig_backward_eigenvector_normalization(shape, seed, spectrum):
    torch.manual_seed(seed)
    n = shape[-1]
    if spectrum == "complex":
        normal = _make_input(shape[:-2], n, "complex", flag_gems.device, seed)
        # A diagonal similarity preserves conjugate eigenpairs while making
        # the eigenvectors nonorthogonal, with a bounded scaling ratio of 3.
        scale = torch.linspace(1.0, 3.0, n, device=normal.device)
        inp = normal * scale[:, None] / scale[None, :]
    else:
        inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        inp = inp + torch.diag(torch.arange(n, device=inp.device) * 3)
    ref_inp = utils.to_reference(inp.detach().clone())
    if flag_gems.vendor_name == "enflame":
        ref_inp = ref_inp.cpu()
    ref_inp = ref_inp.requires_grad_(True)
    inp.requires_grad_(True)
    _, ref_v = torch.linalg.eig(ref_inp)
    _, v = flag_gems.linalg_eig(inp)
    # A row-weighted column-norm loss is phase and permutation invariant;
    # its nonzero radial gradient exposes a missing normalization projection.
    weights = torch.arange(1, n + 1, device=inp.device)[:, None]
    ref_weights = utils.to_reference(weights)
    if flag_gems.vendor_name == "enflame":
        ref_weights = ref_weights.cpu()
    loss = (v.abs().square() * weights).sum()
    ref_loss = (ref_v.abs().square() * ref_weights).sum()
    (actual,) = torch.autograd.grad(loss, inp)
    (expected,) = torch.autograd.grad(ref_loss, ref_inp)
    utils.gems_assert_close(actual, expected, inp.dtype, atol=5e-3)
