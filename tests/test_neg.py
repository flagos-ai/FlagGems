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


# The neg of Cambricon, Enflame, Kunlunxin, Sunrise and Tsingmicro is a vendor kernel
# that reads the storage of its input.
_GENERIC_NEG = flag_gems.neg.__module__ == "flag_gems.ops.neg"
_GENERIC_ONLY = pytest.mark.skipif(
    not _GENERIC_NEG, reason="the neg of this backend is a vendor kernel"
)
_INT_VIEW = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _in_layout(tensor, layout):
    """A view of a (4, 8) tensor in one of the layouts; ``contiguous`` is the tensor."""
    if layout == "transposed":
        return tensor.t()
    if layout == "strided":
        return tensor[:, ::2]
    return tensor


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
@_GENERIC_ONLY
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "strided"])
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_neg_negative_view(dtype, layout):
    # torch._neg_view sets a bit on an alias: the storage keeps the values without the
    # sign. Negating it again gives the stored values in a tensor without the bit, as
    # the neg of ATen does.
    inp = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    view = torch._neg_view(_in_layout(inp, layout))

    ref_out = torch.neg(torch._neg_view(_in_layout(ref_inp, layout)))
    res_out = flag_gems.neg(view)

    utils.gems_assert_equal(res_out, ref_out)
    assert not res_out.is_neg()
    assert view.is_neg()
    assert res_out.stride() == ref_out.stride()


@pytest.mark.neg
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_neg_negative_view_keeps_the_sign_of_a_zero(dtype):
    # The stored values are copied bit for bit, a zero with its sign.
    inp = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), -7.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    view = torch._neg_view(inp)
    res_out = flag_gems.neg(view).cpu()
    ref_out = torch.neg(torch._neg_view(inp.cpu()))

    assert view.is_neg()

    assert (
        res_out.view(_INT_VIEW[dtype]).tolist()
        == ref_out.view(_INT_VIEW[dtype]).tolist()
    )


@pytest.mark.neg
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg_negative_view_registered(dtype):
    """Through the registered operator, with its gradient.

    ``neg`` is registered above the handling of the lazy bits of ATen and receives
    the view itself.
    """
    reference = torch.randn((16, 7), dtype=dtype).requires_grad_()
    given = torch.randn((16, 7), dtype=dtype)
    expected = torch.neg(torch._neg_view(reference))
    (expected_grad,) = torch.autograd.grad(expected, reference, given)
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    # The view is made before the operator is registered.
    view = torch._neg_view(inp)

    with _registered(["neg"]):
        res_out = torch.neg(view)
        (grad,) = torch.autograd.grad(res_out, inp, given.to(flag_gems.device))

    assert not res_out.is_neg()
    utils.gems_assert_equal(res_out, expected.detach())
    utils.gems_assert_equal(grad, expected_grad)


@pytest.mark.neg
@_GENERIC_ONLY
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_neg_gradient_of_a_negative_view(dtype):
    """A gradient that reaches ``neg`` as a negative view is negated for the values it stands for."""
    reference = torch.randn((16, 7), dtype=dtype).requires_grad_()
    given = torch.randn((16, 7), dtype=dtype)
    expected = torch.neg(reference)
    (expected_grad,) = torch.autograd.grad(expected, reference, torch._neg_view(given))
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    # The view is made before the operator is registered.
    given_view = torch._neg_view(given.to(flag_gems.device))

    with _registered(["neg"]):
        res_out = torch.neg(inp)
        (grad,) = torch.autograd.grad(res_out, inp, given_view)

    utils.gems_assert_equal(grad, expected_grad)
