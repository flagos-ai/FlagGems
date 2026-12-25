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
from . import conftest as cfg

# torch.linalg.qr has no standalone ``aten::linalg_qr_backward`` op; the VJP is
# implemented inside the FlagGems forward module (``flag_gems.ops.linalg_qr``)
# as a ``torch.autograd.Function``.  These tests drive the real autograd entry
# point and compare each input gradient with PyTorch's own backward.
#
# Q/R are only defined up to column signs, and backwards through *different*
# sign conventions are different linear maps for the same upstream gradients.
# Each test therefore harmonises the reference's R with the Gems one and
# applies the matching sign transform to the reference's upstream gradients.

# The native linear algebra reference does not support float16/bfloat16.
_TEST_DTYPES = [torch.float32]
if utils.fp64_is_supported:
    _TEST_DTYPES.append(torch.float64)

# The VJP feeds R^{-1} with a forward factorisation computed by a different
# (Triton) algorithm than LAPACK, so the gradient inherits the forward
# decomposition error -- which is ~1e-6 relative here and amplified through the
# triangular solve.  Keep fp32 at a modest absolute tolerance and fp64 strict.
_ATOL = {torch.float32: 1e-3, torch.float64: 1e-8}

if cfg.QUICK_MODE:
    QR_BACKWARD_CASES = [
        ((8, 8), "reduced"),
        ((16, 8), "reduced"),
        ((6, 10), "reduced"),
        ((2, 8, 8), "reduced"),
    ]
else:
    QR_BACKWARD_CASES = [
        # fused single-kernel path: square / tall / wide
        ((8, 8), "reduced"),
        ((8, 8), "complete"),
        ((16, 8), "reduced"),
        ((6, 10), "reduced"),
        ((6, 10), "complete"),
        # blocked path
        ((64, 32), "reduced"),
        ((64, 256), "reduced"),
        ((64, 256), "complete"),
        # tall-skinny TSQR path
        ((1024, 16), "reduced"),
        # larger tall/wide matrices exercise the split and composed fallbacks
        ((256, 128), "reduced"),
        ((512, 64), "reduced"),
        ((128, 256), "reduced"),
        # batched (with and without extra batch dims)
        ((2, 8, 8), "reduced"),
        ((2, 6, 10), "reduced"),
        ((4, 64, 40), "reduced"),
        ((2, 4, 4, 4), "reduced"),
    ]


def _reference_input(inp):
    """Independent leaf for the PyTorch reference graph."""
    return utils.to_reference(inp.detach().clone(), False).requires_grad_(True)


def _reference_grad(grad):
    """Move an upstream gradient to the reference device."""
    return utils.to_reference(grad.detach(), False)


def _sign_matrix(res_R, ref_R):
    """Signs aligning the reference factorisation with the Gems one.

    ``ref_Q = res_Q @ S`` and ``ref_R = S @ res_R`` (column/row sign flips),
    so a gradient pair ``(gQ, gR)`` on the reference corresponds to
    ``(gQ @ S, S @ gR)`` on the Gems factorisation.
    """
    ref_R = ref_R.detach().to(res_R.device)
    k = min(res_R.shape[-2], res_R.shape[-1])
    sg = torch.sign(res_R.diagonal(dim1=-2, dim2=-1)[..., :k])
    st = torch.sign(ref_R.diagonal(dim1=-2, dim2=-1)[..., :k])
    full = torch.ones(
        *res_R.shape[:-2], res_R.shape[-2], dtype=res_R.dtype, device=res_R.device
    )
    full[..., :k] = sg * st
    return full


def _upstream_grads(shape, mode, dtype):
    """Random upstream gradients shaped like the (Q, R) outputs of ``mode``."""
    *batch, m, n = shape
    k = min(m, n)
    if mode == "complete":
        qcols, rrows = m, m
    else:
        qcols, rrows = k, k
    torch.manual_seed(1234)
    grad_Q = torch.randn((*batch, m, qcols), dtype=dtype, device=flag_gems.device)
    grad_R = torch.randn((*batch, rrows, n), dtype=dtype, device=flag_gems.device)
    return grad_Q, grad_R


def _reference_upstream(grad_Q, grad_R, sign):
    """Transform Gems upstream gradients into the reference sign convention."""
    ref_Q = None
    if grad_Q is not None:
        ref_Q = _reference_grad(grad_Q * sign[..., : grad_Q.shape[-1]].unsqueeze(-2))
    ref_R = None
    if grad_R is not None:
        ref_R = _reference_grad(sign.unsqueeze(-1) * grad_R)
    return ref_Q, ref_R


@pytest.mark.linalg_qr_backward
@pytest.mark.parametrize("shape,mode", QR_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_backward(shape, mode, dtype):
    """Both (Q, R) outputs contribute to the loss; compare dA."""
    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    res_Q, res_R = flag_gems.linalg_qr(res_inp, mode=mode)
    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)

    sign = _sign_matrix(res_R, ref_R)
    grad_Q, grad_R = _upstream_grads(shape, mode, dtype)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)

    (res_grad,) = torch.autograd.grad((res_Q, res_R), (res_inp,), (grad_Q, grad_R))
    (ref_grad,) = torch.autograd.grad(
        (ref_Q, ref_R), (ref_inp,), (ref_grad_Q, ref_grad_R)
    )

    assert res_grad.shape == res_inp.shape
    assert res_grad.dtype == res_inp.dtype
    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), dtype, atol=_ATOL[dtype]
    )


@pytest.mark.linalg_qr_backward
@pytest.mark.parametrize("shape,mode", QR_BACKWARD_CASES)
@pytest.mark.parametrize("which", ["q", "r"])
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_backward_partial(shape, mode, which, dtype):
    """Only one of the two differentiable outputs is used (the other grad is None)."""
    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    res_Q, res_R = flag_gems.linalg_qr(res_inp, mode=mode)
    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)

    sign = _sign_matrix(res_R, ref_R)
    grad_Q, grad_R = _upstream_grads(shape, mode, dtype)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)

    if which == "q":
        (res_grad,) = torch.autograd.grad((res_Q,), (res_inp,), (grad_Q,))
        (ref_grad,) = torch.autograd.grad((ref_Q,), (ref_inp,), (ref_grad_Q,))
    else:
        (res_grad,) = torch.autograd.grad((res_R,), (res_inp,), (grad_R,))
        (ref_grad,) = torch.autograd.grad((ref_R,), (ref_inp,), (ref_grad_R,))

    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), dtype, atol=_ATOL[dtype]
    )


@pytest.mark.linalg_qr_backward
@pytest.mark.parametrize(
    "shape", [(40, 20), (20, 40), (4, 20, 40)] if not cfg.QUICK_MODE else [(40, 20)]
)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_backward_noncontiguous(shape, dtype):
    """Transposed / strided inputs must produce a correct VJP."""
    if len(shape) == 3:
        full = torch.randn(
            shape[:-2] + (shape[-2], shape[-1] * 2),
            dtype=dtype,
            device=flag_gems.device,
        )
        res_inp = full[..., ::2]
    else:
        full = torch.randn(shape[-1], shape[-2], dtype=dtype, device=flag_gems.device)
        res_inp = full.transpose(-1, -2)
    assert not res_inp.is_contiguous()
    res_inp = res_inp.detach().requires_grad_(True)
    ref_inp = _reference_input(res_inp)

    res_Q, res_R = flag_gems.linalg_qr(res_inp)
    ref_Q, ref_R = torch.linalg.qr(ref_inp)

    sign = _sign_matrix(res_R, ref_R)
    grad_Q, grad_R = _upstream_grads(shape, "reduced", dtype)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)

    (res_grad,) = torch.autograd.grad((res_Q, res_R), (res_inp,), (grad_Q, grad_R))
    (ref_grad,) = torch.autograd.grad(
        (ref_Q, ref_R), (ref_inp,), (ref_grad_Q, ref_grad_R)
    )

    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), dtype, atol=_ATOL[dtype]
    )


@pytest.mark.linalg_qr_backward
@pytest.mark.parametrize("shape,mode", QR_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", _TEST_DTYPES)
def test_linalg_qr_backward_loss(shape, mode, dtype):
    """Full autograd chain: ``.backward()`` through a scalar loss on (Q, R)."""
    res_inp = torch.randn(
        shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    res_Q, res_R = flag_gems.linalg_qr(res_inp, mode=mode)
    ref_Q, ref_R = torch.linalg.qr(ref_inp, mode=mode)

    sign = _sign_matrix(res_R, ref_R)
    weight_Q, weight_R = _upstream_grads(shape, mode, dtype)

    res_loss = (res_Q * weight_Q).sum() + (res_R * weight_R).sum()
    res_loss.backward()

    ref_weight_Q, ref_weight_R = _reference_upstream(weight_Q, weight_R, sign)
    ref_loss = (ref_Q * ref_weight_Q).sum() + (ref_R * ref_weight_R).sum()
    ref_loss.backward()

    assert res_inp.grad is not None
    assert ref_inp.grad is not None
    utils.gems_assert_close(
        res_inp.grad, _reference_grad(ref_inp.grad), dtype, atol=_ATOL[dtype]
    )


@pytest.mark.linalg_qr_backward
def test_linalg_qr_backward_mode_r_raises():
    """torch cannot differentiate mode='r' (Q is not computed)."""
    inp = torch.randn(8, 6, device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_input(inp)
    _, R = flag_gems.linalg_qr(inp, mode="r")
    _, ref_R = torch.linalg.qr(ref_inp, mode="r")
    with pytest.raises(RuntimeError):
        torch.autograd.grad(R.sum(), (inp,))
    with pytest.raises(RuntimeError):
        torch.autograd.grad(ref_R.sum(), (ref_inp,))

    # The neighbouring mode='reduced' path is differentiable: its input
    # gradient must still match PyTorch's, so the raise is a genuine contract
    # check and not a hidden backward-kernel failure.
    res_inp = torch.randn(8, 6, device=flag_gems.device, requires_grad=True)
    ref2_inp = _reference_input(res_inp)
    res_Q, res_R = flag_gems.linalg_qr(res_inp, mode="reduced")
    ref_Q, ref_R = torch.linalg.qr(ref2_inp, mode="reduced")
    sign = _sign_matrix(res_R, ref_R)
    grad_Q, grad_R = _upstream_grads((8, 6), "reduced", torch.float32)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)
    (res_grad,) = torch.autograd.grad((res_Q, res_R), (res_inp,), (grad_Q, grad_R))
    (ref_grad,) = torch.autograd.grad(
        (ref_Q, ref_R), (ref2_inp,), (ref_grad_Q, ref_grad_R)
    )
    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=_ATOL[torch.float32]
    )


@pytest.mark.linalg_qr_backward
def test_linalg_qr_backward_complete_tall_raises():
    """mode='complete' with m > n is not differentiable (matches torch)."""
    inp = torch.randn(8, 6, device=flag_gems.device, requires_grad=True)
    ref_inp = _reference_input(inp)
    _, R = flag_gems.linalg_qr(inp, mode="complete")
    _, ref_R = torch.linalg.qr(ref_inp, mode="complete")
    with pytest.raises(RuntimeError):
        torch.autograd.grad(R.sum(), (inp,))
    with pytest.raises(RuntimeError):
        torch.autograd.grad(ref_R.sum(), (ref_inp,))

    # mode='complete' on a square input *is* differentiable; compare dA.
    res_inp = torch.randn(8, 8, device=flag_gems.device, requires_grad=True)
    ref2_inp = _reference_input(res_inp)
    res_Q, res_R = flag_gems.linalg_qr(res_inp, mode="complete")
    ref_Q, ref_R = torch.linalg.qr(ref2_inp, mode="complete")
    sign = _sign_matrix(res_R, ref_R)
    grad_Q, grad_R = _upstream_grads((8, 8), "complete", torch.float32)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)
    (res_grad,) = torch.autograd.grad((res_Q, res_R), (res_inp,), (grad_Q, grad_R))
    (ref_grad,) = torch.autograd.grad(
        (ref_Q, ref_R), (ref2_inp,), (ref_grad_Q, ref_grad_R)
    )
    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=_ATOL[torch.float32]
    )


@pytest.mark.linalg_qr_backward
def test_linalg_qr_backward_out_has_no_graph():
    """The out= variant is not differentiable (matches torch's out= contract)."""
    inp = torch.randn(8, 8, device=flag_gems.device, requires_grad=True)
    # torch rejects out= when an argument requires grad, so the reference
    # out-variant is driven with a plain leaf.
    ref_plain = utils.to_reference(inp.detach(), False)
    Q = torch.empty(8, 8, dtype=inp.dtype, device=flag_gems.device)
    R = torch.empty(8, 8, dtype=inp.dtype, device=flag_gems.device)
    ref_Q = torch.empty(8, 8, dtype=inp.dtype, device=ref_plain.device)
    ref_R = torch.empty(8, 8, dtype=inp.dtype, device=ref_plain.device)

    out_Q, out_R = flag_gems.linalg_qr_out(inp, Q=Q, R=R)
    ref_out_Q, ref_out_R = torch.linalg.qr(ref_plain, out=(ref_Q, ref_R))
    assert out_Q.grad_fn is None and out_R.grad_fn is None
    assert ref_out_Q.grad_fn is None and ref_out_R.grad_fn is None
    with pytest.raises(RuntimeError):
        torch.autograd.grad(out_Q.sum(), (inp,))

    # The regular (non-out) entry point is differentiable: compare dA so the
    # out= contract above cannot mask a broken VJP.
    res_inp = torch.randn(8, 8, device=flag_gems.device, requires_grad=True)
    ref2_inp = _reference_input(res_inp)
    res_Q2, res_R2 = flag_gems.linalg_qr(res_inp)
    ref_Q2, ref_R2 = torch.linalg.qr(ref2_inp)
    sign = _sign_matrix(res_R2, ref_R2)
    grad_Q, grad_R = _upstream_grads((8, 8), "reduced", torch.float32)
    ref_grad_Q, ref_grad_R = _reference_upstream(grad_Q, grad_R, sign)
    (res_grad,) = torch.autograd.grad((res_Q2, res_R2), (res_inp,), (grad_Q, grad_R))
    (ref_grad,) = torch.autograd.grad(
        (ref_Q2, ref_R2), (ref2_inp,), (ref_grad_Q, ref_grad_R)
    )
    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=_ATOL[torch.float32]
    )
