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

from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.gt_backward_
@pytest.mark.parametrize("overload", ["Tensor", "Scalar"])
@pytest.mark.parametrize("include", [["gt_backward_"], ["gt_backward_", "gt_tensor_"]])
def test_aten_dispatch_for_gt_backward_(overload, include):
    op = getattr(torch.ops.aten.gt_, overload)
    x = torch.randn(3, 5, device=flag_gems.device, requires_grad=True)
    if overload == "Tensor":
        other = torch.randn(5, dtype=torch.float16, device=x.device, requires_grad=True)
        targets = (x, other)
    else:
        other = 0.5
        targets = (x,)
    grad = torch.randn_like(x)
    ref_targets = tuple(
        utils.to_reference(t.detach()).requires_grad_() for t in targets
    )
    ref_other = ref_targets[1] if overload == "Tensor" else other
    reference = op(ref_targets[0].clone(), ref_other)
    expected = torch.autograd.grad(reference, ref_targets, utils.to_reference(grad))

    # Register only after computing the native reference and restore it
    # before checking results. Both implementations return zero gradients.
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=include)
        keys = flag_gems.current_work_registrar.get_all_keys()
        assert sorted(keys) == ["gt_.Scalar", "gt_.Tensor"]
        receiver = x.clone()
        version = receiver._version
        out = op(receiver, other)
        assert out is receiver and out._version == version + 1
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous

    with patch("flag_gems.ops.gt.gt_backward_", wraps=flag_gems.gt_backward_) as call:
        actual = torch.autograd.grad(out, targets, grad)
        call.assert_called_once()
    utils.gems_assert_close(out, reference, x.dtype, atol=0)
    for actual_grad, expected_grad in zip(actual, expected, strict=True):
        utils.gems_assert_close(actual_grad, expected_grad, expected_grad.dtype, atol=0)


@pytest.mark.gt_backward_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("overload", ["gt_.Tensor", "gt_.Scalar"])
@pytest.mark.parametrize("shape", [(0,), (7, 9), (3, 4, 5)])
@pytest.mark.parametrize("strided", [False, True])
def test_gt_backward_(dtype, overload, shape, strided):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        inp = inp.transpose(0, -1)
    other = torch.randn(inp.shape[-1:], dtype=dtype, device=flag_gems.device)
    gradient = torch.randn_like(inp)

    def run(reference):
        data = utils.to_reference(inp) if reference else inp
        rhs = utils.to_reference(other) if reference else other
        base = data.detach().clone().requires_grad_()
        receiver = base * 2
        operand = (
            rhs.detach().clone().requires_grad_() if overload == "gt_.Tensor" else 0.5
        )
        original_version = receiver._version
        if reference:
            out = receiver.gt_(operand)
        elif overload == "gt_.Tensor":
            out = flag_gems.gt_tensor_(receiver, operand)
        else:
            out = flag_gems.gt_scalar_(receiver, operand)
        assert out is receiver
        assert receiver._version == original_version + 1
        targets = (base, operand) if overload == "gt_.Tensor" else (base,)
        grad = utils.to_reference(gradient) if reference else gradient
        grads = torch.autograd.grad(out, targets, grad)
        return out.detach(), grads

    ref_out, ref_grads = run(True)
    out, grads = run(False)
    utils.gems_assert_equal(out, ref_out)
    for grad, ref_grad in zip(grads, ref_grads):
        utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.gt_backward_
@pytest.mark.parametrize("overload", ["gt_.Tensor", "gt_.Scalar"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_saved_tensor_invalidation_for_gt_backward_(overload, requires_grad):
    base = torch.randn((3, 4), device=flag_gems.device, requires_grad=True)
    receiver = base * 2 if requires_grad else base.detach().clone()
    multiplier = torch.randn_like(receiver, requires_grad=True)
    saved = (receiver * multiplier).sum()
    old_version = receiver._version
    with torch.no_grad():
        if overload == "gt_.Tensor":
            out = flag_gems.gt_tensor_(
                receiver, torch.zeros((4,), device=flag_gems.device)
            )
        else:
            out = flag_gems.gt_scalar_(receiver, 0)
    assert out is receiver
    assert receiver._version == old_version + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.backward()


@pytest.mark.gt_backward_
@pytest.mark.parametrize("overload", ["gt_.Tensor", "gt_.Scalar"])
@pytest.mark.parametrize("view", [False, True])
def test_leaf_rejection_for_gt_backward_(overload, view):
    receiver = torch.randn((3, 4), device=flag_gems.device, requires_grad=True)
    if view:
        receiver = receiver.T
    version = receiver._version
    values = receiver.detach().clone()
    operand = torch.zeros_like(receiver) if overload == "gt_.Tensor" else 0
    op = flag_gems.gt_tensor_ if overload == "gt_.Tensor" else flag_gems.gt_scalar_
    with pytest.raises(RuntimeError, match="leaf Variable that requires grad"):
        op(receiver, operand)
    assert receiver._version == version
    utils.gems_assert_equal(receiver, utils.to_reference(values))


@pytest.mark.gt_backward_
def test_broadcast_operand_gradient_for_gt_backward_():
    receiver = torch.randn((3, 4), device=flag_gems.device)
    operand = torch.randn((4,), device=flag_gems.device, requires_grad=True)
    ref_receiver = utils.to_reference(receiver).detach().clone()
    ref_operand = utils.to_reference(operand).detach().clone().requires_grad_()
    ref = ref_receiver.gt_(ref_operand)
    out = flag_gems.gt_tensor_(receiver, operand)
    utils.gems_assert_equal(out, ref)
    grad = torch.randn_like(out)
    (ref_grad,) = torch.autograd.grad(ref, ref_operand, utils.to_reference(grad))
    (actual_grad,) = torch.autograd.grad(out, operand, grad)
    utils.gems_assert_equal(actual_grad, ref_grad)


@pytest.mark.gt_backward_
def test_version_without_grad_for_gt_backward_():
    receiver = torch.randn((3, 4), device=flag_gems.device)
    version = receiver._version
    assert flag_gems.gt_scalar_(receiver, 0) is receiver
    assert receiver._version == version + 1


@pytest.mark.gt_backward_
@pytest.mark.parametrize("other_shape", [(4,), (1, 0, 3)])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_invalid_empty_broadcast_for_gt_backward_(other_shape, requires_grad):
    x = torch.empty((0, 3), device=flag_gems.device, requires_grad=requires_grad) * 2
    y = torch.empty(other_shape, device=x.device)
    version = x._version
    with pytest.raises(RuntimeError):
        flag_gems.gt_tensor_(x, y)
    assert x._version == version


@pytest.mark.gt_backward_
def test_restricted_view_for_gt_backward_():
    x = torch.full((4,), 3.0, device=flag_gems.device, requires_grad=True)
    for base in (x, x * 2):
        view = base.chunk(2)[0]
        original, version = base.detach().clone(), base._version
        with pytest.raises(RuntimeError):
            flag_gems.gt_scalar_(view, 0.0)
        assert base._version == version
        utils.gems_assert_close(base, utils.to_reference(original), base.dtype, atol=0)


@pytest.mark.gt_backward_
@pytest.mark.parametrize("shape", [(0, 3), (7, 3), (349, 3)])
def test_public_api_for_gt_backward_(shape):
    grad = torch.randn(shape[::-1], device=flag_gems.device).T
    ref_grad = utils.to_reference(grad)
    dx, dy = flag_gems.gt_backward_(grad, (3,), other_dtype=torch.float16)
    utils.gems_assert_close(dx, torch.zeros_like(ref_grad), grad.dtype, atol=0)
    utils.gems_assert_close(
        dy, ref_grad.new_zeros((3,), dtype=torch.float16), torch.float16, atol=0
    )
    dx, dy = flag_gems.gt_backward_(grad, (), need_self=False)
    assert dx is None
    utils.gems_assert_close(dy, ref_grad.new_zeros(()), grad.dtype, atol=0)
