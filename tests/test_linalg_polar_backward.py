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

USE_CPU_SVD = flag_gems.vendor_name in ("ascend", "kunlunxin")

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="FlagGems native SVD used by linalg_polar is not supported on Ascend",
)

if cfg.QUICK_MODE:
    # Square, batched, or rectangular cases exercise the supported matrix layouts.
    POLAR_BACKWARD_SHAPES = [(8, 4)]
else:
    # Square, batched, or rectangular cases exercise the supported matrix layouts.
    POLAR_BACKWARD_SHAPES = [
        (3, 2),
        (4, 4),
        (8, 4),
        (16, 8),
        (2, 8, 4),
        (8, 16, 8),
    ]

# The backward reuses the Triton SVD factors of the forward pass, so the
# gradient error tracks the forward decomposition error (the forward suite
# uses the same 1e-2 absolute tolerance).
ATOL = 1e-2


def _reference_polar(inp):
    """PyTorch reference of the right polar decomposition (A = U @ H)."""
    svd_U, singular_values, Vh = torch.linalg.svd(inp, full_matrices=False)
    polar_U = svd_U @ Vh
    polar_H = Vh.mH @ (singular_values.unsqueeze(-1) * Vh)
    return polar_U, polar_H


def _reference_input(inp):
    # Keep the reference graph on CPU where native device SVD is unavailable
    # or unreliable. The operator and its autograd graph stay on the device.
    if USE_CPU_SVD:
        return inp.detach().to(device="cpu").clone().requires_grad_(True)
    return utils.to_reference(inp.detach().clone(), False).requires_grad_(True)


def _reference_grad(grad):
    if USE_CPU_SVD:
        return grad.detach().to(device="cpu")
    return utils.to_reference(grad.detach(), False)


def _upstream_grads(shape):
    n = shape[-1]
    torch.manual_seed(1234)
    grad_U = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    # Deliberately not symmetric: the true VJP only sees sym(grad_H) because
    # every differential of H is symmetric.
    grad_H = torch.randn(
        (*shape[:-2], n, n), dtype=torch.float32, device=flag_gems.device
    )
    return grad_U, grad_H


@pytest.mark.linalg_polar_backward
@pytest.mark.parametrize("shape", POLAR_BACKWARD_SHAPES)
def test_linalg_polar_backward(shape):
    res_inp = torch.randn(
        shape, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    res_U, res_H = flag_gems.linalg_polar(res_inp)
    ref_U, ref_H = _reference_polar(ref_inp)

    grad_U, grad_H = _upstream_grads(shape)
    (res_grad,) = torch.autograd.grad((res_U, res_H), (res_inp,), (grad_U, grad_H))
    # The reference must not consume the Gems tensors: rebuild the graph on
    # the independent leaf.
    (ref_grad,) = torch.autograd.grad(
        (ref_U, ref_H),
        (ref_inp,),
        (_reference_grad(grad_U), _reference_grad(grad_H)),
    )

    assert res_grad.shape == res_inp.shape
    assert res_grad.dtype == res_inp.dtype
    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=ATOL
    )


@pytest.mark.linalg_polar_backward
@pytest.mark.parametrize("shape", POLAR_BACKWARD_SHAPES)
def test_linalg_polar_backward_partial_outputs(shape):
    """Only one of the two differentiable outputs contributes to the loss."""
    res_inp = torch.randn(
        shape, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    res_U, _ = flag_gems.linalg_polar(res_inp)
    ref_U, _ = _reference_polar(ref_inp)

    grad_U, _ = _upstream_grads(shape)
    (res_grad,) = torch.autograd.grad((res_U,), (res_inp,), (grad_U,))
    (ref_grad,) = torch.autograd.grad((ref_U,), (ref_inp,), (_reference_grad(grad_U),))

    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=ATOL
    )


@pytest.mark.linalg_polar_backward
def test_linalg_polar_backward_noncontiguous():
    # Square, batched, or rectangular cases exercise the supported matrix layouts.
    shape = (4, 16)
    base = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    res_inp = base.mT
    assert not res_inp.is_contiguous()
    res_inp.requires_grad_(True)
    ref_inp = _reference_input(res_inp)

    res_U, res_H = flag_gems.linalg_polar(res_inp)
    ref_U, ref_H = _reference_polar(ref_inp)

    grad_U, grad_H = _upstream_grads((shape[1], shape[0]))
    (res_grad,) = torch.autograd.grad((res_U, res_H), (res_inp,), (grad_U, grad_H))
    (ref_grad,) = torch.autograd.grad(
        (ref_U, ref_H),
        (ref_inp,),
        (_reference_grad(grad_U), _reference_grad(grad_H)),
    )

    utils.gems_assert_close(
        res_grad, _reference_grad(ref_grad), torch.float32, atol=ATOL
    )


@pytest.mark.linalg_polar_backward
@pytest.mark.parametrize("shape", POLAR_BACKWARD_SHAPES)
def test_linalg_polar_backward_loss(shape):
    """Full autograd chain: backward() through a scalar loss on (U, H)."""
    res_inp = torch.randn(
        shape, dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    ref_inp = _reference_input(res_inp)

    weight_U, weight_H = _upstream_grads(shape)
    torch.manual_seed(7)
    target_U = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)

    res_U, res_H = flag_gems.linalg_polar(res_inp)
    res_loss = (res_U * weight_U).sum() + (res_H * weight_H).sum()
    res_loss = res_loss + ((res_U - target_U) ** 2).sum()
    res_loss.backward()

    ref_U, ref_H = _reference_polar(ref_inp)
    ref_loss = (ref_U * _reference_grad(weight_U)).sum() + (
        ref_H * _reference_grad(weight_H)
    ).sum()
    ref_loss = ref_loss + ((ref_U - _reference_grad(target_U)) ** 2).sum()
    ref_loss.backward()

    assert res_inp.grad is not None
    assert ref_inp.grad is not None
    utils.gems_assert_close(
        res_inp.grad, _reference_grad(ref_inp.grad), torch.float32, atol=ATOL
    )


@pytest.mark.linalg_polar_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend Jacobi factors")
@pytest.mark.parametrize("rows", [1, 7])
def test_linalg_polar_backward_single_column(rows):
    # With one column H is the norm and its derivative is the unit vector.
    x = torch.arange(1, 2 * rows + 1, dtype=torch.float32).reshape(2, rows, 1)
    x[0].neg_()
    ref_h = torch.linalg.vector_norm(x.double(), dim=-2, keepdim=True)
    ref_u = x / ref_h
    inp = x.to(flag_gems.device).requires_grad_(True)
    u, h = flag_gems.linalg_polar(inp)
    (grad,) = torch.autograd.grad(h, inp, torch.ones_like(h))
    utils.gems_assert_close(h, ref_h, torch.float32)
    utils.gems_assert_close(u, ref_u, torch.float32)
    utils.gems_assert_close(grad, ref_u, torch.float32)


@pytest.mark.linalg_polar_backward
def test_linalg_polar_large_batch_grid_boundary():
    """Batches >65,535 must chunk both forward and backward across the boundary."""
    n_batch = 65536
    x = torch.full((n_batch, 1, 1), 2.0, dtype=torch.float32, device=flag_gems.device)
    x[-2] = -3.0
    x[-1] = 5.0
    inp = x.clone().requires_grad_(True)

    u, h = flag_gems.linalg_polar(inp)
    grad_h = torch.zeros_like(h)
    grad_h[-2] = 1.5
    grad_h[-1] = 2.5
    (grad,) = torch.autograd.grad(h, inp, grad_h)

    expected_u = torch.tensor([[[-1.0]], [[1.0]]], dtype=torch.float32)
    expected_h = torch.tensor([[[3.0]], [[5.0]]], dtype=torch.float32)
    expected_grad = torch.tensor([[[-1.5]], [[2.5]]], dtype=torch.float32)
    utils.gems_assert_close(u[-2:], expected_u, torch.float32)
    utils.gems_assert_close(h[-2:], expected_h, torch.float32)
    utils.gems_assert_close(grad[-2:], expected_grad, torch.float32)
