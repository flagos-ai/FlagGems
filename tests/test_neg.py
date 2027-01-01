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


def _complex_input(shape, dtype):
    """A complex tensor on the device, and a CPU tensor with the same values that no test writes to.

    The reference is taken on the CPU on every backend: ATen's kernels for a complex
    dtype abort on Enflame (see ``benchmark/test_neg.py``), and so does its comparison.
    """
    reference = utils.randn(shape, dtype=dtype, device="cpu")
    return reference.to(flag_gems.device), reference.clone()


@pytest.mark.neg
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex(shape, dtype):
    inp, ref_inp = _complex_input(shape, dtype)

    ref_out = torch.neg(ref_inp)
    res_out = flag_gems.neg(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg__complex(shape, dtype):
    inp, ref_inp = _complex_input(shape, dtype)

    ref_out = torch.neg_(ref_inp)
    res_out = flag_gems.neg_(inp)

    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_neg_complex_transposed(dtype):
    base, ref_base = _complex_input((47, 31), dtype)

    ref_out = torch.neg(ref_base.t())
    res_out = flag_gems.neg(base.t())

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
    inp, ref_inp = _complex_input((16, 7), dtype)
    given, ref_given = _complex_input((16, 7), dtype)
    ref_inp.requires_grad_()

    (ref_grad,) = torch.autograd.grad(torch.neg(ref_inp), ref_inp, ref_given)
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
    base, ref_base = _complex_input((16, 7), dtype)

    ref_out = torch.neg(_lazy_view(ref_base, bits))
    res_out = flag_gems.neg(_lazy_view(base, bits))

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view(dtype, bits):
    """In place, the view keeps its bit and the storage behind it is negated."""
    base, ref_base = _complex_input((16, 7), dtype)
    view = _lazy_view(base, bits)

    res_out = flag_gems.neg_(view)

    assert res_out is view
    assert (view.is_conj(), view.is_neg()) == ("conj" in bits, "neg" in bits)
    utils.gems_assert_equal(base, torch.neg(ref_base))


def _host_values(view):
    """The values of ``view`` on the CPU, a lazy bit applied there.

    A backend's copy to the host can lack the kernels for a lazy bit, or drop the bit
    as Kunlunxin's does (see ``tests/test_complex_reduction.py``): the storage is moved
    as it is, through a view without the bit.
    """
    conjugate, negative = view.is_conj(), view.is_neg()
    if conjugate or negative:
        view = view.as_strided(view.shape, view.stride(), view.storage_offset())
        torch._C._set_conj(view, False)
        torch._C._set_neg(view, False)
    view = view.to("cpu")
    if conjugate:
        view = view.conj()
    return torch._neg_view(view) if negative else view


@pytest.mark.neg
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg_complex_lazy_view_registered(dtype, bits):
    """Through the registered operator, with its gradient.

    The gradient is taken here only: autograd materializes the gradient of a negative
    view with ``aten::neg``, which without the registration is ATen's kernel.
    """
    inp, ref_inp = _complex_input((16, 7), dtype)
    given, ref_given = _complex_input((16, 7), dtype)
    ref_inp.requires_grad_()

    ref_out = torch.neg(_lazy_view(ref_inp, bits))
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_given)
    inp.requires_grad_()
    # A registered ``conj`` materializes: the view is made before the operators are.
    inp_view = _lazy_view(inp, bits)

    with _registered(LAZY_VIEW_REGISTERED_OPS):
        res_out = torch.neg(inp_view)
        (grad,) = torch.autograd.grad(res_out, inp, given)

    assert not res_out.is_conj() and not res_out.is_neg()
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(_host_values(grad), ref_grad)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view_registered(dtype, bits):
    """With the lazy-bit operators registered: the storage is negated and the view keeps its bit.

    The FlagGems function is called, not ``torch.neg_``: ATen copies a conjugate view
    before it dispatches the operator.
    """
    base, ref_base = _complex_input((16, 7), dtype)
    view = _lazy_view(base, bits)

    with _registered(LAZY_VIEW_REGISTERED_OPS):
        res_out = flag_gems.neg_(view)

    assert res_out is view
    assert (view.is_conj(), view.is_neg()) == ("conj" in bits, "neg" in bits)
    utils.gems_assert_equal(base, torch.neg(ref_base))


# float32 takes the generic kernel only where no backend serves it with one of its own; a complex
# tensor takes the shared function on every backend.
AUTOGRAD_DTYPES = [torch.float32, *COMPLEX_DTYPES]


def _autograd_input(shape, dtype):
    """A tensor on the device and a CPU tensor with the same values that no test writes to."""
    reference = utils.randn(shape, dtype=dtype, device="cpu")
    return reference.to(flag_gems.device), reference.clone()


def _skip_behind_a_copy(dtype):
    """The tests of the autograd bookkeeping hold the shared function to its word."""
    from importlib import import_module

    if (
        not dtype.is_complex
        and flag_gems.neg_ is not import_module("flag_gems.ops.neg").neg_
    ):
        pytest.skip("the backend serves neg_ with a kernel of its own")


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg__gradient_of_a_non_leaf(dtype):
    """Called on a tensor with a gradient, the write is recorded: the gradient changes sign."""
    _skip_behind_a_copy(dtype)
    inp, ref_inp = _autograd_input((16, 7), dtype)
    given, ref_given = _autograd_input((16, 7), dtype)
    inp.requires_grad_()
    ref_inp.requires_grad_()

    ref_value = torch.mul(ref_inp, 2.0)
    value = torch.mul(inp, 2.0)
    assert flag_gems.neg_(value) is value

    (ref_grad,) = torch.autograd.grad(torch.neg(ref_value), ref_inp, ref_given)
    (grad,) = torch.autograd.grad(value, inp, given)

    assert type(value.grad_fn).__name__ == "NegInplaceFunctionBackward"
    utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
@pytest.mark.parametrize("kind", ["leaf", "view", "view_of_view", "transposed"])
def test_neg__rejects_leaves(dtype, kind):
    """The calls native rejects are rejected before anything is written."""
    _skip_behind_a_copy(dtype)
    inp, ref_inp = _autograd_input((16, 7), dtype)
    inp.requires_grad_()
    x = {
        "leaf": inp,
        "view": inp[:2],
        "view_of_view": inp[:2][:1],
        "transposed": inp.t(),
    }[kind]
    before = x._version
    message = "a leaf Variable" if kind == "leaf" else "a view of a leaf Variable"

    with pytest.raises(RuntimeError, match=message):
        flag_gems.neg_(x)

    assert x._version == before
    utils.gems_assert_equal(inp.detach(), ref_inp)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg__counts_the_write_once(dtype):
    """A call that builds no node advances the version counter once; an inference tensor keeps none."""
    _skip_behind_a_copy(dtype)
    inp, _ = _autograd_input((16, 7), dtype)

    before = inp._version
    assert flag_gems.neg_(inp) is inp
    assert inp._version == before + 1

    with torch.no_grad():
        before = inp._version
        flag_gems.neg_(inp)
        assert inp._version == before + 1

    with torch.inference_mode():
        before = inp._version
        flag_gems.neg_(inp)
        assert inp._version == before + 1

        created = torch.empty_like(inp)
        assert flag_gems.neg_(created) is created


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg__registered_adds_nothing_to_aten(dtype):
    """Through the registered operator ATen keeps the counter and the node; the kernel adds to neither."""
    _skip_behind_a_copy(dtype)
    inp, ref_inp = _autograd_input((16, 7), dtype)
    given, ref_given = _autograd_input((16, 7), dtype)
    inp.requires_grad_()
    ref_inp.requires_grad_()

    ref_value = torch.mul(ref_inp, 2.0)
    value = torch.mul(inp, 2.0)
    (ref_grad,) = torch.autograd.grad(torch.neg(ref_value), ref_inp, ref_given)
    with _registered(["neg_"]):
        before = value._version
        assert torch.neg_(value) is value
        assert value._version == before + 1
        assert type(value.grad_fn).__name__ == "NegBackward0"
        (grad,) = torch.autograd.grad(value, inp, given)

    utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view_counts_once(dtype, bits):
    """The view and its base share one version counter: it advances once, and the bit stays."""
    base, _ = _complex_input((16, 7), dtype)
    view = _lazy_view(base, bits)
    before = base._version

    assert flag_gems.neg_(view) is view

    assert (base._version, view._version) == (before + 1, before + 1)
    assert (view.is_conj(), view.is_neg()) == ("conj" in bits, "neg" in bits)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
@pytest.mark.parametrize("bits", LAZY_BITS)
def test_neg__complex_lazy_view_gradient(dtype, bits):
    """In place on a view with a lazy bit that requires grad: the gradient follows the bit."""
    inp, ref_inp = _complex_input((16, 7), dtype)
    given, ref_given = _complex_input((16, 7), dtype)
    ref_inp.requires_grad_()
    inp.requires_grad_()
    ref_view = _lazy_view(torch.mul(ref_inp, 2.0), bits)
    view = _lazy_view(torch.mul(inp, 2.0), bits)

    torch.neg_(ref_view)
    (ref_grad,) = torch.autograd.grad(ref_view, ref_inp, ref_given)
    assert flag_gems.neg_(view) is view
    (grad,) = torch.autograd.grad(view, inp, given)

    utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.neg_
def test_neg__graph_op_rejects_views_of_leaves():
    """The graph operator keeps the two rejections of native as well."""
    from importlib import import_module

    import_module("flag_gems.ops.neg")
    inp, _ = _autograd_input((16, 7), torch.float32)
    inp.requires_grad_()
    for x, message in (
        (inp, "a leaf Variable"),
        (inp[:2], "a view of a leaf Variable"),
    ):
        before = x._version

        with pytest.raises(RuntimeError, match=message):
            torch.ops.flag_gems._neg_inplace_graph_v1.default(x)

        assert x._version == before


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg__refused_call_keeps_the_version(dtype):
    """A view the kernel refuses to write is left as it was, its version counter included."""
    _skip_behind_a_copy(dtype)
    inp, ref_inp = _autograd_input((1, 7), dtype)
    view = inp.expand(4, 7)
    before = view._version

    with pytest.raises(RuntimeError, match="internal overlapping"):
        flag_gems.neg_(view)

    assert (view._version, inp._version) == (before, before)
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.neg
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "sliced"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_neg_real_negative_view(dtype, layout):
    """A real view that stands for the negated storage is negated for the values it stands for."""
    inp, ref_inp = _autograd_input((16, 7), dtype)
    view = {"contiguous": inp, "transposed": inp.t(), "sliced": inp[:, ::2]}[layout]
    ref_view = {
        "contiguous": ref_inp,
        "transposed": ref_inp.t(),
        "sliced": ref_inp[:, ::2],
    }[layout]

    res_out = flag_gems.neg(torch._neg_view(view))

    assert not res_out.is_neg()
    utils.gems_assert_equal(res_out, torch.neg(torch._neg_view(ref_view)))


@pytest.mark.neg
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg_gradient_from_a_negative_view(dtype):
    """The gradient that arrives at the backward of ``neg`` is negated for the values it stands for."""
    inp, ref_inp = _autograd_input((16, 7), dtype)
    given, ref_given = _autograd_input((16, 7), dtype)
    inp.requires_grad_()
    ref_inp.requires_grad_()

    ref_out = torch.neg(torch.mul(ref_inp, 2.0))
    out = flag_gems.neg(torch.mul(inp, 2.0))
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, torch._neg_view(ref_given))
    (grad,) = torch.autograd.grad(out, inp, torch._neg_view(given))

    utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.neg_
@pytest.mark.parametrize("dtype", AUTOGRAD_DTYPES)
def test_neg__gradient_from_a_negative_view(dtype):
    """The gradient that arrives at the backward of an in-place ``neg_`` is negated for its values."""
    _skip_behind_a_copy(dtype)
    inp, ref_inp = _autograd_input((16, 7), dtype)
    given, ref_given = _autograd_input((16, 7), dtype)
    inp.requires_grad_()
    ref_inp.requires_grad_()

    ref_value = torch.mul(ref_inp, 2.0)
    value = torch.mul(inp, 2.0)
    torch.neg_(ref_value)
    assert flag_gems.neg_(value) is value
    (ref_grad,) = torch.autograd.grad(ref_value, ref_inp, torch._neg_view(ref_given))
    (grad,) = torch.autograd.grad(value, inp, torch._neg_view(given))

    utils.gems_assert_equal(grad, ref_grad)
