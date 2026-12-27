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
import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_tensor
@pytest.mark.parametrize("reverse", [False, True])
def test_true_divide_broadcast_singleton_axis(reverse):
    # Keep distinct values behind the view so a nonzero broadcast stride
    # gives a deterministic mismatch without reading past the allocation.
    values = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    column = values[:, :1]
    lhs, rhs = (column, values) if reverse else (values, column)
    ref = torch.true_divide(
        utils.to_reference(lhs, False), utils.to_reference(rhs, False)
    )
    result = flag_gems.true_divide(lhs, rhs)
    utils.gems_assert_close(result, ref, values.dtype)


@pytest.mark.div_tensor_
def test_true_divide_inplace_router_normalization():
    weights = torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device).view(
        2, 8
    )
    ref = utils.to_reference(weights.clone(), False)
    ref = ref / ref.sum(dim=-1, keepdim=True)
    sums = weights.flatten().clone()
    denominator = sums[:2].view(2, 1)
    denominator.copy_(weights.sum(dim=-1, keepdim=True))
    result = flag_gems.true_divide_(weights, denominator)
    assert result is weights
    utils.gems_assert_close(result, ref, weights.dtype)


@pytest.mark.div_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_inp1.true_divide_(ref_inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_out(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.empty_like(ref_inp1)
    res_out = torch.empty_like(inp1)

    torch.true_divide(ref_inp1, ref_inp2, out=ref_out)
    flag_gems.true_divide_out(inp1, inp2, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, False)

    ref_out = torch.true_divide(ref_inp1, inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.div_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), False)

    ref_inp1.true_divide_(inp2)
    flag_gems.true_divide_(inp1, inp2)

    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_scalar_tensor(shape, scalar, dtype):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.true_divide(inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.ops.aten.true_divide.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.true_divide_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_true_divide_tensor_inplace_dispatch(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    torch.ops.aten.true_divide_.Tensor(ref_inp1, ref_inp2)
    res_out = flag_gems.true_divide_(inp1, inp2)

    assert res_out is inp1
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


# A backend that replaces one of these operators with an implementation of its
# own keeps it: the float64 paths below are those of the generic operators.
_generic_float64 = pytest.mark.skipif(
    any(
        "runtime.backend" in op.__module__
        for op in (flag_gems.true_divide, flag_gems.true_divide_)
    ),
    reason="this backend replaces true_divide with its own implementation",
)


@utils._SKIP_FP64
@pytest.mark.div_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("number", utils.FLOAT64_NUMBERS)
@_generic_float64
def test_true_divide_float64_number(shape, number):
    """A Python number next to a float64 tensor is divided as the double it is."""
    inp = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    reference = inp.cpu()

    utils.gems_assert_double(flag_gems.true_divide(inp, number), reference / number)
    utils.gems_assert_double(flag_gems.true_divide(number, inp), number / reference)

    res_out = flag_gems.true_divide_(inp, number)
    assert res_out is inp
    utils.gems_assert_double(res_out, reference.div_(number))


@utils._SKIP_FP64
@pytest.mark.div_scalar
@pytest.mark.parametrize("number", utils.FLOAT64_NUMBERS)
@pytest.mark.parametrize("number_first", [False, True])
@_generic_float64
def test_true_divide_float64_number_gradient(number, number_first):
    """Through the registered operator, the gradient of ``x / number`` and of ``number / x``."""
    inp = torch.randn((16, 7), dtype=torch.float64, device=flag_gems.device)
    given = torch.randn((16, 7), dtype=torch.float64, device=flag_gems.device)
    call = (lambda x: number / x) if number_first else (lambda x: x / number)
    reference = inp.cpu().requires_grad_()
    (expected_grad,) = torch.autograd.grad(call(reference), reference, given.cpu())

    value = inp.clone().requires_grad_()
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["true_divide"])
        (grad,) = torch.autograd.grad(call(value), value, given)
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous
    utils.gems_assert_double(grad, expected_grad)


@utils._SKIP_FP64
@pytest.mark.div_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@_generic_float64
def test_true_divide_float64(shape):
    """Two float64 tensors are divided in double: float32 overflows on the dividend."""
    inp1 = torch.randn(shape, dtype=torch.float64, device=flag_gems.device) * 1e300
    inp2 = torch.rand(shape, dtype=torch.float64, device=flag_gems.device) + 0.5
    ref1, ref2 = inp1.cpu(), inp2.cpu()

    utils.gems_assert_double(flag_gems.true_divide(inp1, inp2), torch.div(ref1, ref2))

    inp = inp2.clone()
    res_out = flag_gems.true_divide_(inp, inp1)
    assert res_out is inp
    utils.gems_assert_double(res_out, torch.div(ref2, ref1))

    inp = inp2.clone()
    res_out = flag_gems.true_divide_(inp, inp1.flatten()[:1].view(()))
    assert res_out is inp
    utils.gems_assert_double(res_out, torch.div(ref2, ref1.flatten()[0]))


@utils._SKIP_FP64
@pytest.mark.div_tensor
@_generic_float64
def test_true_divide_float64_broadcast():
    """The kernel of the broadcast shapes divides in double as well."""
    inp1 = torch.randn((4, 1, 8), dtype=torch.float64, device=flag_gems.device) * 1e300
    inp2 = torch.rand((3, 8), dtype=torch.float64, device=flag_gems.device) + 0.5

    res_out = flag_gems.true_divide(inp1, inp2)
    utils.gems_assert_double(res_out, torch.div(inp1.cpu(), inp2.cpu()))


@utils._SKIP_FP64
@pytest.mark.div_tensor
@_generic_float64
def test_true_divide_float64_inplace_broadcast():
    """The strided kernel of the in-place form divides in double as well."""
    numbers = torch.randn((4, 8), dtype=torch.float64, device=flag_gems.device) * 1e300
    divisors = (
        torch.rand((4, 1), dtype=torch.float64, device=flag_gems.device) + 0.5,
        torch.rand((8, 4), dtype=torch.float64, device=flag_gems.device).t() + 0.5,
    )
    for divisor in divisors:
        inp = numbers.clone()
        expected = torch.div(inp.cpu(), divisor.cpu())

        res_out = flag_gems.true_divide_(inp, divisor)
        assert res_out is inp
        utils.gems_assert_double(inp, expected)


def _generic_entry(name):
    """The entry of the generic module, the one a backend hands float64 tensors to.

    MThreads divides them through ``flag_gems.ops.true_divide.true_divide`` and
    ``flag_gems.ops.true_divide_.true_divide_``: its own kernels cover the smaller types.
    """
    return getattr(importlib.import_module(f"flag_gems.ops.{name}"), name)


@contextlib.contextmanager
def _without_device_float64():
    """The division modules as a device without a usable float64 loads them.

    Such a device has ``fp64_enabled=False`` and keeps the numbers in float32. The modules
    read the flag when they are imported, so they are loaded again with the flag off, and
    once more as they were.
    """
    names = ("utils.float64_scalar", "ops.true_divide", "ops.true_divide_")
    modules = [importlib.import_module(f"flag_gems.{name}") for name in names]
    supported = flag_gems.runtime.device.support_fp64
    flag_gems.runtime.device.support_fp64 = False
    try:
        for module in modules:
            importlib.reload(module)
        yield
    finally:
        flag_gems.runtime.device.support_fp64 = supported
        for module in modules:
            importlib.reload(module)


def _assert_divided_in_float32(res, *operands):
    """``res`` is the division of the operands in float32, as a kernel without a float64 does it."""
    narrow = [
        (
            operand.cpu().to(torch.float32)
            if isinstance(operand, torch.Tensor)
            else torch.tensor(operand, dtype=torch.float32)
        )
        for operand in operands
    ]
    expected = torch.div(*narrow).to(res.dtype)
    torch.testing.assert_close(res.cpu(), expected, rtol=1e-5, atol=0)


@utils._SKIP_FP64
@pytest.mark.div_scalar
@pytest.mark.parametrize("number", utils.FLOAT64_NUMBERS)
def test_true_divide_float64_number_without_device_float64(number):
    """Without a usable float64 a Python number is the float32 it always was there.

    Such a device is simulated on one that has a float64: float64 tensors are not run
    where the backend has no usable one.
    """
    with _without_device_float64():
        true_divide = _generic_entry("true_divide")
        true_divide_ = _generic_entry("true_divide_")
        inp = torch.randn((4, 8), dtype=torch.float64, device=flag_gems.device)
        reference = inp.cpu().to(torch.float32)

        _assert_divided_in_float32(true_divide(inp, number), reference, number)
        _assert_divided_in_float32(true_divide(number, inp), number, reference)

        res_out = true_divide_(inp, number)
        assert res_out is inp
        _assert_divided_in_float32(res_out, reference, number)


@utils._SKIP_FP64
@pytest.mark.div_tensor
def test_true_divide_float64_without_device_float64():
    """Without a usable float64 two float64 tensors are divided in float32.

    The dividend scaled by 1e300 overflows there, where the division in double keeps it.
    """
    with _without_device_float64():
        true_divide = _generic_entry("true_divide")
        true_divide_ = _generic_entry("true_divide_")
        inp1 = (
            torch.randn((4, 1, 8), dtype=torch.float64, device=flag_gems.device) * 1e300
        )
        inp2 = torch.rand((3, 8), dtype=torch.float64, device=flag_gems.device) + 0.5
        ref1, ref2 = inp1.cpu().to(torch.float32), inp2.cpu().to(torch.float32)

        _assert_divided_in_float32(true_divide(inp1, inp2), ref1, ref2)

        inp = inp2.clone()
        res_out = true_divide_(inp, inp2.flip(0).contiguous())
        assert res_out is inp
        _assert_divided_in_float32(res_out, ref2, ref2.flip(0))

        inp = inp2.clone()
        res_out = true_divide_(inp, inp1.flatten()[0].view(()))
        assert res_out is inp
        _assert_divided_in_float32(res_out, ref2, ref1.flatten()[0])
