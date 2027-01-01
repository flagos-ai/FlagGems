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

import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.fmax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shapes",
    [
        ((4, 7), (4, 7)),
        ((2, 3, 7), (1, 3, 1)),
        ((3, 1), (1, 4)),
        ((), (2, 3)),
        ((0, 3), (1, 3)),
    ],
)
def test_fmax_backward(shapes, dtype):
    a_shape, b_shape = shapes
    a = torch.randn(a_shape, dtype=dtype, device=flag_gems.device)
    b = torch.randn(b_shape, dtype=dtype, device=flag_gems.device)
    # Include ties and both possible one-sided NaNs.
    a = a.clone()
    b = b.clone()
    if a.numel() and b.numel():
        a.view(-1)[0] = 1
        b.view(-1)[0] = 1
        a.view(-1)[-1] = float("nan")
        b.view(-1)[-1] = float("nan")
        if a.numel() > 2 and b.numel() > 2:
            a.view(-1)[1] = float("nan")
            b.view(-1)[1] = 2
            a.view(-1)[2] = 2
            b.view(-1)[2] = float("nan")
    a_ref = utils.to_reference(a).detach().requires_grad_()
    b_ref = utils.to_reference(b).detach().requires_grad_()
    a = a.detach().requires_grad_()
    b = b.detach().requires_grad_()
    out_shape = torch.broadcast_shapes(a_shape, b_shape)
    grad = torch.randn(out_shape, dtype=dtype, device=flag_gems.device)
    torch.fmax(a_ref, b_ref).backward(utils.to_reference(grad))
    flag_gems.fmax(a, b).backward(grad)
    # The gradient of a broadcast operand is a sum over the broadcast axes,
    # and torch and the reduction kernel add the terms in different orders.
    if a_shape == out_shape:
        utils.gems_assert_equal(a.grad, a_ref.grad)
    else:
        utils.gems_assert_close(a.grad, a_ref.grad, dtype)
    if b_shape == out_shape:
        utils.gems_assert_equal(b.grad, b_ref.grad)
    else:
        utils.gems_assert_close(b.grad, b_ref.grad, dtype)


@pytest.mark.fmax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("requires_grad", [(True, False), (False, True)])
def test_fmax_backward_one_input(dtype, requires_grad):
    a = torch.tensor(
        [1, 2, float("nan"), 4, float("nan")], dtype=dtype, device=flag_gems.device
    )
    b = torch.tensor(
        [1, float("nan"), 3, float("nan"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    a_ref = utils.to_reference(a).detach().requires_grad_(requires_grad[0])
    b_ref = utils.to_reference(b).detach().requires_grad_(requires_grad[1])
    a = a.detach().requires_grad_(requires_grad[0])
    b = b.detach().requires_grad_(requires_grad[1])
    grad = torch.tensor([2, 3, 4, 5, 6], dtype=dtype, device=flag_gems.device)
    torch.fmax(a_ref, b_ref).backward(utils.to_reference(grad))
    flag_gems.fmax(a, b).backward(grad)
    if requires_grad[0]:
        utils.gems_assert_equal(a.grad, a_ref.grad)
    if requires_grad[1]:
        utils.gems_assert_equal(b.grad, b_ref.grad)


@pytest.mark.fmax_backward
def test_fmax_backward_grad_fn():
    a = torch.tensor(
        [1.0, float("nan"), 2.0], device=flag_gems.device, requires_grad=True
    )
    b = torch.tensor(
        [1.0, 3.0, float("nan")], device=flag_gems.device, requires_grad=True
    )
    grad = torch.tensor([2.0, 3.0, 4.0], device=flag_gems.device)
    a_ref = utils.to_reference(a).detach().requires_grad_()
    b_ref = utils.to_reference(b).detach().requires_grad_()
    torch.fmax(a_ref, b_ref).backward(utils.to_reference(grad))
    result = flag_gems.fmax(a, b)
    assert type(result.grad_fn).__name__ == "FmaxFunctionBackward"
    result.backward(grad)
    utils.gems_assert_equal(a.grad, a_ref.grad)
    utils.gems_assert_equal(b.grad, b_ref.grad)


NAN = float("nan")
# Every pair of {1, 2, NaN}: equal values, a NaN on either side and on both.
TIE_A = [1, 1, 1, 2, 2, 2, NAN, NAN, NAN]
TIE_B = [1, 2, NAN, 1, 2, NAN, 1, 2, NAN]
# (gradient to a, gradient to b) for every pair above, under each rule.
TIE_RULES = {
    0: [(1, 0), (0, 1), (1, 0), (1, 0), (1, 0), (1, 0), (0, 1), (0, 1), (1, 0)],
    1: [(0.5, 0.5), (0, 1), (1, 1), (1, 0), (0.5, 0.5), (1, 1), (1, 1), (1, 1), (1, 1)],
    2: [(0.5, 0.5), (0, 1), (1, 0), (1, 0), (0.5, 0.5), (1, 0), (0, 1), (0, 1), (1, 0)],
}


# Some backends replace fmax with an implementation of their own.
_generic_fmax = pytest.mark.skipif(
    flag_gems.fmax.__module__ != "flag_gems.ops.fmax",
    reason="this backend replaces fmax with an implementation of its own",
)


@_generic_fmax
@pytest.mark.fmax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("rule", sorted(TIE_RULES))
def test_fmax_backward_tie_rules(monkeypatch, dtype, rule):
    """The three rules PyTorch used for two equal or two NaN inputs.

    2.14 splits equal values and compares plainly; from 2.15 on it splits
    equal values and selects again. The installed version picks the rule, so
    each one is checked against the values ``tools/autograd/derivatives.yaml``
    of that version gives for a gradient of 1.
    """
    a = torch.tensor(TIE_A, dtype=dtype, device=flag_gems.device).requires_grad_()
    b = torch.tensor(TIE_B, dtype=dtype, device=flag_gems.device).requires_grad_()
    module = importlib.import_module("flag_gems.ops.fmax")
    monkeypatch.setattr(module, "TIE_RULE", rule)
    grad = torch.ones(9, dtype=dtype, device=flag_gems.device)

    flag_gems.fmax(a, b).backward(grad)

    expected = utils.to_reference(
        torch.tensor(TIE_RULES[rule], dtype=dtype, device=flag_gems.device)
    )
    utils.gems_assert_equal(a.grad, expected[:, 0])
    utils.gems_assert_equal(b.grad, expected[:, 1])


@pytest.mark.fmax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shapes", [((9,), (9,)), ((1, 9), (2, 1))])
def test_fmax_backward_call(shapes, dtype):
    """The exported function returns the gradient of each input."""
    a_shape, b_shape = shapes
    a = torch.tensor(TIE_A, dtype=dtype, device=flag_gems.device).reshape(a_shape)
    b = torch.tensor(TIE_B, dtype=dtype, device=flag_gems.device)
    b = b[: b_shape[0]].reshape(b_shape)
    grad = torch.arange(1, 10, dtype=dtype, device=flag_gems.device).reshape(a_shape)
    out_shape = torch.broadcast_shapes(a_shape, b_shape)
    grad = grad.expand(out_shape).contiguous()
    a_ref = utils.to_reference(a.detach()).requires_grad_()
    b_ref = utils.to_reference(b.detach()).requires_grad_()
    torch.fmax(a_ref, b_ref).backward(utils.to_reference(grad))

    grad_a, grad_b = flag_gems.fmax_backward(grad, a, b)

    assert grad_a.shape == a_shape and grad_b.shape == b_shape
    utils.gems_assert_equal(grad_a, a_ref.grad)
    utils.gems_assert_equal(grad_b, b_ref.grad)


@pytest.mark.fmax_backward
def test_fmax_backward_call_with_a_number():
    """A number stands for a scalar input, whose gradient sums the broadcast axes."""
    a = torch.tensor(TIE_A, device=flag_gems.device)
    grad = torch.arange(1, 10, dtype=a.dtype, device=flag_gems.device)

    grad_a, grad_b = flag_gems.fmax_backward(grad, a, 2)

    a_ref = utils.to_reference(a).requires_grad_()
    b_ref = utils.to_reference(torch.tensor(2.0)).requires_grad_()
    torch.fmax(a_ref, b_ref).backward(utils.to_reference(grad))
    assert grad_a.shape == (9,) and grad_b.shape == ()
    utils.gems_assert_equal(grad_a, a_ref.grad)
    utils.gems_assert_equal(grad_b, b_ref.grad)


@pytest.mark.fmax_backward
def test_fmax_backward_call_with_two_numbers():
    """Two numbers stand for two scalars, on the device of the gradient."""
    grad = torch.tensor(3.0, device=flag_gems.device)

    grad_a, grad_b = flag_gems.fmax_backward(grad, 1.0, 2.0)

    assert grad_a.shape == () and grad_b.shape == ()
    utils.gems_assert_equal(grad_a, torch.zeros(()))
    utils.gems_assert_equal(grad_b, torch.full((), 3.0))
