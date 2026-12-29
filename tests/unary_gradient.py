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
"""Checks of the input gradient shared by the tests of the unary operators."""

import contextlib
import warnings

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@contextlib.contextmanager
def registered(*names):
    """The operators of FlagGems registered for a block, as the test framework registers them."""
    missing = object()
    previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
    try:
        with torch.library._scoped_library("aten", "IMPL") as lib:
            flag_gems.only_enable(lib=lib, include=list(names))
            yield
    finally:
        if previous_registrar is missing:
            del flag_gems.current_work_registrar
        else:
            flag_gems.current_work_registrar = previous_registrar


# A scalar, an empty tensor, more than one block of 256 elements and a strided view.
GRADIENT_SHAPES = [(), (0,), (257,), (19, 37)]


def _input(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return x.t() if x.ndim == 2 else x


def _upstream(x, strided):
    """An upstream gradient of the shape of `x`: contiguous, or transposed, so that it has other strides."""
    if strided:
        return torch.randn(x.shape[::-1], dtype=x.dtype, device=x.device).t()
    return torch.randn_like(x, memory_format=torch.contiguous_format)


def input_gradient(
    op, reference, name, dtype, shape, backward=None, strided_grad=False
):
    """`op` has the gradient of `reference`, called directly and through the dispatcher.

    `backward(grad, out)`, if given, is the gradient of `reference` from its output.
    With `strided_grad` the upstream gradient is a transposed tensor.
    """
    x = _input(shape, dtype).requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = _upstream(x, strided_grad)

    out = op(x)
    ref_out = reference(ref_x)
    if backward is None:
        (ref_dx,) = torch.autograd.grad(ref_out, ref_x, utils.to_reference(grad))
    else:
        ref_dx = backward(utils.to_reference(grad), utils.to_reference(out.detach()))
    (dx,) = torch.autograd.grad(out, x, grad)
    utils.gems_assert_close(out, ref_out, dtype)
    utils.gems_assert_close(dx, ref_dx, dtype)

    # The operator of PyTorch with FlagGems registered for it, the form of the issue.
    # No warning of the fallback of PyTorch for operators without an autograd kernel.
    x = x.detach().requires_grad_()
    with registered(name):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message=".*autograd kernel was not registered.*"
            )
            out = reference(x)
            (dx,) = torch.autograd.grad(out, x, grad)
    utils.gems_assert_close(dx, ref_dx, dtype)


def inplace_input_gradient(op, reference, name, dtype, shape, strided_grad=False):
    """The in-place `op` on a tensor of the graph has the gradient of `reference`.

    With `strided_grad` the upstream gradient is a transposed tensor.
    """
    x = _input(shape, dtype).requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = _upstream(x, strided_grad) if strided_grad else None

    def value_and_gradient(function, value, given):
        y = torch.sin(value)
        out = function(y)
        if given is None:
            (dx,) = torch.autograd.grad(out.sum(), value)
        else:
            (dx,) = torch.autograd.grad(out, value, given)
        return out, dx

    out, dx = value_and_gradient(op, x, grad)
    ref_out, ref_dx = value_and_gradient(
        reference, ref_x, utils.to_reference(grad) if grad is not None else None
    )
    utils.gems_assert_close(out, ref_out, dtype)
    utils.gems_assert_close(dx, ref_dx, dtype)

    x = x.detach().requires_grad_()
    with registered(name):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message=".*autograd kernel was not registered.*"
            )
            _, dx = value_and_gradient(reference, x, grad)
    utils.gems_assert_close(dx, ref_dx, dtype)


def cpu_input_gradient(reference, name):
    """A CPU tensor keeps the gradient of ATen while the operator is registered:
    the registration is for this backend."""
    x = torch.randn((19, 37), dtype=torch.float32, device="cpu").t().requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    grad = torch.randn_like(x, memory_format=torch.contiguous_format)

    (ref_dx,) = torch.autograd.grad(reference(ref_x), ref_x, grad)
    with registered(name):
        (dx,) = torch.autograd.grad(reference(x), x, grad)
    torch.testing.assert_close(dx, ref_dx)


def cpu_inplace_input_gradient(reference, name):
    """A CPU tensor of the graph keeps the gradient of ATen while the in-place
    operator is registered."""

    def gradient(value):
        (dx,) = torch.autograd.grad(reference(torch.sin(value)).sum(), value)
        return dx

    x = torch.randn((19, 37), dtype=torch.float32, device="cpu").t().requires_grad_()
    ref_dx = gradient(x.detach().clone().requires_grad_())
    with registered(name):
        dx = gradient(x)
    torch.testing.assert_close(dx, ref_dx)


def inplace_rules(op, name, reference):
    """The in-place `op` refuses a leaf and a tensor a node saved, as ATen does, and
    moves the version counter without autograd."""
    # A leaf that requires grad and a view of it.
    leaf = torch.randn(5, dtype=torch.float32, device=flag_gems.device).requires_grad_()
    for value, message in (
        (leaf, "leaf Variable"),
        (leaf.view(5, 1), "view of a leaf"),
    ):
        with pytest.raises(RuntimeError, match=message):
            reference(value)
        with pytest.raises(RuntimeError, match=message):
            op(value)

    # A tensor whose elements share storage. ATen checks it in the kernel, with the
    # message of the backend.
    shared = torch.randn(5, 1, dtype=torch.float32, device=flag_gems.device).expand(
        5, 2
    )
    with pytest.raises(RuntimeError):
        reference(shared)
    with pytest.raises(RuntimeError, match="single memory location"):
        op(shared)

    # An empty expanded tensor has no element that shares its storage.
    empty = torch.empty((0, 1), dtype=torch.float32, device=flag_gems.device).expand(
        0, 4
    )
    assert reference(empty) is empty
    assert op(empty) is empty

    # A tensor that an earlier node saved: its backward finds the newer version.
    base = torch.randn(5, dtype=torch.float32, device=flag_gems.device).requires_grad_()
    saved = torch.sigmoid(base)
    reference(saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.sum().backward()
    base = torch.randn(5, dtype=torch.float32, device=flag_gems.device).requires_grad_()
    saved = torch.sigmoid(base)
    op(saved)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.sum().backward()

    # Without autograd the version counter moves as well.
    value = torch.randn(5, dtype=torch.float32, device=flag_gems.device)
    version = value._version
    with registered(name):
        assert reference(value) is value
    assert value._version == version + 1
    with torch.inference_mode():
        value = torch.randn(5, dtype=torch.float32, device=flag_gems.device)
        with registered(name):
            assert reference(value) is value

    # An inference tensor outside inference mode is refused. ATen raises after its
    # kernel has written the tensor (torch 2.16, CPU and CUDA); the op raises before it.
    with torch.inference_mode():
        value = torch.randn(5, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="inference tensor"):
        reference(value)
    before = value.clone()
    with pytest.raises(RuntimeError, match="inference tensor"):
        op(value)
    assert torch.equal(value, before)

    # A view made in no-grad mode and a view of a function that returns several: ATen
    # refuses both under autograd, before it writes.
    moved = (
        2
        * torch.randn(6, dtype=torch.float32, device=flag_gems.device).requires_grad_()
    )
    with torch.no_grad():
        no_grad_view = moved.view(3, 2)
    with torch.inference_mode():
        inference_view = moved.view(3, 2)
    for view, message in (
        (no_grad_view, "view was created in no_grad mode"),
        (inference_view, "view was created in inference mode"),
        (moved.chunk(2)[0], "multiple views"),
    ):
        before = moved.detach().clone()
        with pytest.raises(RuntimeError, match=message):
            reference(view)
        with pytest.raises(RuntimeError, match=message):
            op(view)
        assert torch.equal(moved.detach(), before)


def inplace_then_inplace(op, reference):
    """The in-place `op` followed by another in-place operator: the backward passes
    when the derivative reads no tensor, as it does in ATen."""

    def gradient(function, value):
        y = 2 * value
        function(y)
        y.add_(1)
        return torch.autograd.grad(y.sum(), value)[0]

    x = torch.randn((19, 37), dtype=torch.float32, device=flag_gems.device)
    ref_dx = gradient(reference, utils.to_reference(x).requires_grad_())
    dx = gradient(op, x.requires_grad_())
    utils.gems_assert_close(dx, ref_dx, torch.float32)


def generic_entry_point(op, module):
    """A marker for a test of the signature of an entry point.

    The signature under test is that of the generic operator, the function of the module
    ``flag_gems.ops.<module>``. A vendor backend rebinds the name to its copy, which has a signature of
    its own: the Ascend `relu6` and `selu` take `x` only. The copy is told by its module, which is not
    that of the generic operator: where a backend loads its package is its own affair.
    """
    return pytest.mark.skipif(
        getattr(op, "__module__", None) != f"flag_gems.ops.{module}",
        reason=f"{getattr(op, '__name__', op)} is not the generic operator here",
    )


def keyword_argument(op, reference, keyword):
    """`op` takes the tensor under `keyword`, as its kernel does, without and with autograd."""
    x = torch.randn((19, 37), dtype=torch.float32, device=flag_gems.device)
    grad = torch.randn_like(x, memory_format=torch.contiguous_format)
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    ref_out = reference(ref_x)
    (ref_dx,) = torch.autograd.grad(ref_out, ref_x, utils.to_reference(grad))

    for call in (op, lambda value: op(**{keyword: value})):
        value = x.clone().requires_grad_()
        out = call(value)
        (dx,) = torch.autograd.grad(out, value, grad)
        utils.gems_assert_close(out, ref_out, torch.float32)
        utils.gems_assert_close(dx, ref_dx, torch.float32)


def inplace_keyword_argument(op, reference, keyword):
    """The in-place `op` takes the tensor under `keyword`, as its kernel does."""

    def run(call, value, given):
        y = torch.sin(value)
        assert call(y) is y
        return y, torch.autograd.grad(y, value, given)[0]

    x = torch.randn((19, 37), dtype=torch.float32, device=flag_gems.device)
    given = torch.ones_like(x)
    ref_out, ref_dx = run(
        reference,
        utils.to_reference(x.detach()).requires_grad_(),
        utils.to_reference(given),
    )
    for call in (op, lambda y: op(**{keyword: y})):
        out, dx = run(call, x.clone().requires_grad_(), given)
        utils.gems_assert_close(out, ref_out, torch.float32)
        utils.gems_assert_close(dx, ref_dx, torch.float32)


def double_input_gradient(op, reference):
    """A double upstream gradient beyond the range of float32 stays finite, as in ATen."""

    def gradient(function, value, given):
        y = torch.sin(value)
        out = function(y)
        return out, torch.autograd.grad(out, value, given)[0]

    x = torch.randn((19, 37), dtype=torch.float64, device=flag_gems.device)
    grad = torch.full_like(x, 1e100)

    ref_out, ref_dx = gradient(
        reference, utils.to_reference(x).requires_grad_(), utils.to_reference(grad)
    )
    out, dx = gradient(op, x.requires_grad_(), grad)
    utils.gems_assert_close(out, ref_out, torch.float64)
    utils.gems_assert_close(dx, ref_dx, torch.float64)
