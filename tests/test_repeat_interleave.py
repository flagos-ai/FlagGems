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
from . import conftest as cfg

if cfg.QUICK_MODE:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0]
else:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
        (16, 128, 64, 60),
        (16, 7, 57, 32, 29),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0, None]


@pytest.mark.repeat_interleave
@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES + [(1,)])
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int_non_contiguous(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)[::2]
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_tensor
@pytest.mark.parametrize("shape", utils.UT_SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.int32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_tensor(shape, dtype):
    repeats = torch.randint(0, 30, shape, dtype=dtype, device=flag_gems.device)
    ref_repeats = utils.to_reference(repeats)
    ref_out = torch.repeat_interleave(ref_repeats)

    res_out = flag_gems.repeat_interleave_tensor(repeats)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_tensor(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = torch.randint(0, 30, (shape[dim],), device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_repeats = utils.to_reference(repeats)

    ref_out = torch.repeat_interleave(ref_inp, ref_repeats, dim)
    res_out = flag_gems.repeat_interleave_self_tensor(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


def _negated(inp):
    """The negated values in a tensor of their own.

    ``-inp`` may stay a lazy negative view, and ``repeat_interleave`` is
    fallthrough at the Negative key: the native kernel of a backend may read
    the storage of such a view as it is (#12721), as torch_npu does for a
    tensor of repeats. The reference must not depend on that.
    """
    return inp * -1


def _forward_ad_available():
    """Forward-mode AD registers its decompositions through TorchScript, which a build may leave out."""
    try:
        with torch.autograd.forward_ad.dual_level():
            base = torch.ones((1,), device=flag_gems.device)
            torch.autograd.forward_ad.unpack_dual(
                torch.autograd.forward_ad.make_dual(base, base)
            )
    except (AttributeError, RuntimeError):
        return False
    return True


@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int_negative_view(shape, dim, dtype):
    """A negative view stands for the values with the other sign (#12721)."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(inp)
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(_negated(ref_inp), repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(view, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int_zero_repeats_of_an_expanded_negative_view(dtype):
    """Zero repeats answer an empty result without materialising the view."""
    base = torch.randn(1, dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(base).expand(1 << 16)
    ref_base = utils.to_reference(base)

    ref_out = torch.repeat_interleave(_negated(ref_base).expand(1 << 16), 0)
    res_out = flag_gems.repeat_interleave_self_int(view, 0)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_tensor_negative_view(shape, dim, dtype):
    """The form with a tensor of repeats reads a negative view with its sign too."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(inp)
    repeats = torch.randint(0, 30, (shape[dim],), device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_repeats = utils.to_reference(repeats)

    ref_out = torch.repeat_interleave(_negated(ref_inp), ref_repeats, dim)
    res_out = flag_gems.repeat_interleave_self_tensor(view, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_tensor_zero_repeats_of_an_expanded_negative_view(dtype):
    """An expanded negative view whose repeats are all zero answers an empty result."""
    base = torch.randn(1, dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(base).expand(4, 1 << 14)
    repeats = torch.zeros((1 << 14,), dtype=torch.int64, device=flag_gems.device)
    ref_base = utils.to_reference(base)
    ref_repeats = utils.to_reference(repeats)

    ref_out = torch.repeat_interleave(
        _negated(ref_base).expand(4, 1 << 14), ref_repeats, -1
    )
    res_out = flag_gems.repeat_interleave_self_tensor(view, repeats, -1)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend tensor-of-repeats entry"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ascend_repeat_interleave_zero_repeats_leave_a_negative_view_alone(
    monkeypatch, dtype
):
    namespace = flag_gems.repeat_interleave_self_tensor.__globals__
    materialise = namespace["materialise_lazy_view"]
    calls = []
    monkeypatch.setitem(
        namespace,
        "materialise_lazy_view",
        lambda tensor: calls.append(1) or materialise(tensor),
    )
    base = torch.randn(1, dtype=dtype, device=flag_gems.device)
    view = torch._neg_view(base).expand(4, 1 << 14)
    repeats = torch.zeros((1 << 14,), dtype=torch.int64, device=flag_gems.device)

    out = flag_gems.repeat_interleave_self_tensor(view, repeats, -1)

    assert out.shape == (4, 0)
    assert calls == []


@pytest.mark.repeat_interleave_self_int
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_negative_view_materialisation_keeps_the_gradient():
    """A negative view of a tensor that needs a gradient reaches that tensor with the sign flipped."""
    module = importlib.import_module("flag_gems.ops.repeat_interleave")
    base = torch.randn((4, 6), device=flag_gems.device, requires_grad=True)
    given = torch.randn((4, 6), device=flag_gems.device, requires_grad=True)

    materialised = module.materialise_lazy_view(torch._neg_view(base))
    (grad,) = torch.autograd.grad(materialised, base, given, create_graph=True)

    utils.gems_assert_equal(
        materialised.detach(), utils.to_reference(_negated(base.detach()))
    )
    utils.gems_assert_equal(grad, utils.to_reference(_negated(given.detach())))

    # The gradient is a sign flip of the upstream gradient, so it can be differentiated again.
    (of_given,) = torch.autograd.grad(grad, given, torch.ones_like(grad))
    utils.gems_assert_equal(
        of_given, utils.to_reference(_negated(torch.ones_like(grad)))
    )

    # The upstream gradient can be a negative view too.
    (grad,) = torch.autograd.grad(materialised, base, torch._neg_view(given))
    utils.gems_assert_equal(grad, utils.to_reference(given.detach()))


@pytest.mark.repeat_interleave_self_int
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_negative_view_materialisation_carries_a_tangent():
    """Forward-mode AD propagates tangents through the negated alias too."""
    if not _forward_ad_available():
        pytest.skip("forward-mode AD is not available in this build")
    module = importlib.import_module("flag_gems.ops.repeat_interleave")
    base = torch.randn((4, 6), device=flag_gems.device)
    tangent = torch.randn((4, 6), device=flag_gems.device)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(base, tangent)
        out_dual = module.materialise_lazy_view(torch._neg_view(dual))
        primal, out_tangent = torch.autograd.forward_ad.unpack_dual(out_dual)
    utils.gems_assert_equal(primal, utils.to_reference(_negated(base)))
    utils.gems_assert_equal(out_tangent, utils.to_reference(_negated(tangent)))
