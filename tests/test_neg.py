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

import contextlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.neg
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
@pytest.mark.parametrize("shape", [(), (1,), (32,)])
def test_neg_bf16_small_tensor(shape):
    # Small bf16 tensors take the scalar tile path, which hit unsupported
    # scalar bf16 fneg on MUSA (#11955).
    inp = torch.randn(shape, dtype=torch.bfloat16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", [(), (1,), (32,)])
def test_neg__bf16_small_tensor(shape):
    inp = torch.randn(shape, dtype=torch.bfloat16, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
def test_neg_bf16_preserves_signed_zero():
    inp = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf")],
        dtype=torch.bfloat16,
        device=flag_gems.device,
    )
    ref_out = torch.neg(utils.to_reference(inp))
    res_out = flag_gems.neg(inp)

    assert torch.equal(res_out.cpu().view(torch.int16), ref_out.cpu().view(torch.int16))


# complex32 is left out: the reference of it has no kernel on every backend.
COMPLEX_DTYPES = [
    pytest.param(torch.complex64, marks=utils._SKIP_COMPLEX),
    pytest.param(torch.complex128, marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64]),
]


@pytest.mark.neg
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex(shape, dtype):
    inp = utils.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg__complex(shape, dtype):
    inp = utils.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex_transposed(dtype):
    base = utils.randn((47, 31), dtype=dtype, device=flag_gems.device)
    inp = base.t()

    ref_out = torch.neg(utils.to_reference(base).t())
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex_registered(dtype):
    """Through the registered operator, with its gradient."""
    values = torch.tensor([1 + 2j, -3 + 0.5j, 0.25 - 0.75j, 2j], dtype=torch.complex128)
    given = torch.tensor([1 - 2j, 0.5j, 2, -1j], dtype=torch.complex128)
    reference = values.to(dtype).requires_grad_()
    expected = torch.neg(reference)
    (expected_grad,) = torch.autograd.grad(expected, reference, given.to(dtype))
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["neg"])
        result = torch.neg(inp)
        (grad,) = torch.autograd.grad(result, inp, given.to(dtype).to(flag_gems.device))
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous
    torch.testing.assert_close(result.cpu(), expected.detach())
    torch.testing.assert_close(grad.cpu(), expected_grad)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex_gradient(dtype):
    inp = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)
    given = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.neg(ref_inp), ref_inp, utils.to_reference(given)
    )

    inp.requires_grad_()
    (grad,) = torch.autograd.grad(flag_gems.neg(inp), inp, given)
    utils.gems_assert_equal(grad, ref_grad)


# A complex view can carry a lazy conjugate bit, a lazy negative bit or both.
LAZY_BITS = ["conj", "neg", "conj_neg"]
# Registered, these operators would take over a call to ``conj``, ``resolve_conj``,
# ``resolve_neg`` or ``copy_`` made from ``neg``.
LAZY_VIEW_REGISTERED_OPS = [
    "neg",
    "neg_",
    "conj",
    "resolve_conj",
    "resolve_neg",
    "copy_",
]


def _lazy_view(base, bits):
    """A view of ``base`` that stands for its conjugate, its negation or both."""
    view = base.conj() if "conj" in bits else base
    return torch._neg_view(view) if "neg" in bits else view


def _values(view):
    """What a view with a lazy bit stands for, in a tensor of its own."""
    return view.resolve_conj().resolve_neg()


@contextlib.contextmanager
def _registered(names):
    """Register the FlagGems operators ``names`` for ATen inside the block."""
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=names)
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg_complex_lazy_view(dtype, bits):
    """A view with a lazy bit is negated for the values it stands for."""
    base = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)

    ref_out = torch.neg(_lazy_view(utils.to_reference(base), bits))
    res_out = flag_gems.neg(_lazy_view(base, bits))

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view(dtype, bits):
    """In place, the view keeps its bit and stands for the negated values."""
    base = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)
    ref_base = utils.to_reference(base).clone()
    view = _lazy_view(base, bits)
    ref_view = _lazy_view(ref_base, bits)

    ref_out = torch.neg_(ref_view)
    res_out = flag_gems.neg_(view)

    assert res_out is view
    utils.gems_assert_equal(_values(res_out), _values(ref_out))


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg_complex_lazy_view_gradient(dtype, bits):
    """The gradient of such a view is the negated gradient of the values it stands for."""
    base = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)
    given = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)
    ref_base = utils.to_reference(base).requires_grad_()
    inp = base.detach().requires_grad_()

    (ref_grad,) = torch.autograd.grad(
        torch.neg(_lazy_view(ref_base, bits)), ref_base, utils.to_reference(given)
    )
    (grad,) = torch.autograd.grad(flag_gems.neg(_lazy_view(inp, bits)), inp, given)

    utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg_complex_lazy_view_registered(dtype, bits):
    """Through the registered operator, with its gradient."""
    values = torch.tensor([1 + 2j, -3 + 0.5j, 0.25 - 0.75j, 2j], dtype=torch.complex128)
    given = torch.tensor([1 - 2j, 0.5j, 2, -1j], dtype=torch.complex128)
    reference = values.to(dtype).requires_grad_()
    expected = torch.neg(_lazy_view(reference, bits))
    (expected_grad,) = torch.autograd.grad(expected, reference, given.to(dtype))
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    inp_view = _lazy_view(inp, bits)
    upstream = given.to(dtype).to(flag_gems.device)
    with _registered(LAZY_VIEW_REGISTERED_OPS):
        result = torch.neg(inp_view)
        (grad,) = torch.autograd.grad(result, inp, upstream)
    torch.testing.assert_close(result.cpu(), expected.detach())
    torch.testing.assert_close(grad.cpu(), expected_grad)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view_registered(dtype, bits):
    """Called as the dispatcher calls it, with the lazy-bit operators registered: the storage is
    negated and the view keeps its bit.

    ``torch.neg_`` is not used: ATen copies a conjugate view before it dispatches the operator.
    """
    base = utils.randn((16, 7), dtype=dtype, device=flag_gems.device)
    ref_base = utils.to_reference(base).clone()
    view = _lazy_view(base, bits)
    ref_view = _lazy_view(ref_base, bits)

    ref_out = torch.neg_(ref_view)
    with _registered(LAZY_VIEW_REGISTERED_OPS):
        res_out = flag_gems.neg_(view)

    assert res_out is view
    assert (view.is_conj(), view.is_neg()) == ("conj" in bits, "neg" in bits)
    utils.gems_assert_equal(_values(res_out), _values(ref_out))
