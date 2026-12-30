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


def _randn(shape, dtype, device):
    # Ascend's aclnnInplaceNormal has no complex64 kernel; build complex
    # samples from real random components instead.
    if flag_gems.vendor_name == "ascend" and dtype.is_complex:
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        return torch.view_as_complex(
            torch.randn((*shape, 2), dtype=real_dtype, device=device)
        )
    return torch.randn(shape, dtype=dtype, device=device)


def _randn_like(tensor):
    return _randn(tuple(tensor.shape), tensor.dtype, tensor.device)


@pytest.mark.sub_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((0,), (0,)),
        ((7, 9), (7, 9)),
        ((3, 4, 5), (5,)),
        ((5,), (3, 4, 5)),
        ((3, 1, 5), (1, 4, 5)),
    ],
)
def test_sub_backward(shape_a, shape_b, dtype):
    # Non-contiguous transposed views exercise the broadcast/stride handling:
    # allocate a contiguous reversed-shape buffer and view it as the original
    # shape via permute, so the operands keep their broadcastable shapes while
    # carrying reversed strides.
    inp1 = (
        torch.randn(shape_a[::-1], dtype=dtype, device=flag_gems.device)
        .permute(tuple(range(shape_a.__len__()))[::-1])
        .requires_grad_()
    )
    inp2 = (
        torch.randn(shape_b[::-1], dtype=dtype, device=flag_gems.device)
        .permute(tuple(range(shape_b.__len__()))[::-1])
        .requires_grad_()
    )
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype)
    utils.gems_assert_close(res_g2, ref_g2, dtype)


@pytest.mark.sub_backward
@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_sub_backward_alpha(alpha):
    shape = (6, 8)
    dtype = torch.float32
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype)
    utils.gems_assert_close(res_g2, ref_g2, dtype)


@pytest.mark.sub_backward
def test_sub_backward_needs_input_grad():
    dtype = torch.float32
    # Verify the needs_input_grad branches: an input with requires_grad=False
    # receives no gradient computation.
    inp1 = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn((4, 4), dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.sub(inp1, inp2)
    out_grad = torch.randn_like(res_out)
    (res_g1,) = torch.autograd.grad(res_out, inp1, out_grad)
    assert res_g1 is not None


@pytest.mark.sub_backward
@pytest.mark.parametrize("scalar_first", [False, True])
@pytest.mark.parametrize("alpha", [1, 0.5, 2.0])
@pytest.mark.parametrize("shape", [(), (2, 3)])
def test_sub_backward_real_scalar(scalar_first, alpha, shape):
    tensor = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_tensor = utils.to_reference(tensor).requires_grad_()
    res_tensor = tensor.detach().requires_grad_()
    scalar = 1.25

    ref_out = (
        torch.sub(scalar, ref_tensor, alpha=alpha)
        if scalar_first
        else torch.sub(ref_tensor, scalar, alpha=alpha)
    )
    res_out = (
        flag_gems.sub(scalar, res_tensor, alpha=alpha)
        if scalar_first
        else flag_gems.sub(res_tensor, scalar, alpha=alpha)
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    grad = torch.randn_like(res_out)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_tensor, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_tensor, grad)
    utils.gems_assert_close(res_grad, ref_grad, torch.float32)


@pytest.mark.sub_backward
@pytest.mark.parametrize("alpha", [1, 0.5, 0.5 + 0.25j])
@pytest.mark.parametrize(
    "dtype_a,dtype_b,requires_grad",
    [
        (torch.complex64, torch.complex64, (True, True)),
        (torch.complex64, torch.complex64, (True, False)),
        (torch.complex64, torch.complex64, (False, True)),
        (torch.complex64, torch.float32, (True, True)),
        (torch.complex64, torch.int64, (True, False)),
        pytest.param(
            torch.complex64, torch.float64, (True, True), marks=utils._SKIP_FP64
        ),
        pytest.param(
            torch.complex128, torch.float32, (True, True), marks=utils._SKIP_FP64
        ),
    ],
)
@pytest.mark.parametrize("shape_a,shape_b", [((3, 4), (3, 4)), ((3, 1), (1, 4))])
def test_sub_backward_complex_tensor_tensor(
    alpha, dtype_a, dtype_b, requires_grad, shape_a, shape_b
):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device aten complex sub backward aborts the process; "
            "run with --ref cpu to exercise the kernel"
        )
    inp1 = _randn(shape_a, dtype_a, flag_gems.device)
    if dtype_b == torch.int64:
        inp2 = torch.randint(-5, 5, shape_b, dtype=dtype_b, device=flag_gems.device)
    else:
        inp2 = _randn(shape_b, dtype_b, flag_gems.device)
    ref1 = utils.to_reference(inp1).requires_grad_(requires_grad[0])
    ref2 = utils.to_reference(inp2).requires_grad_(requires_grad[1])
    res1 = inp1.detach().requires_grad_(requires_grad[0])
    res2 = inp2.detach().requires_grad_(requires_grad[1])

    ref_out = torch.sub(ref1, ref2, alpha=alpha)
    res_out = flag_gems.sub(res1, res2, alpha=alpha)
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, ref_out.dtype)
    grad = _randn_like(res_out)
    inputs = tuple(t for t in (ref1, ref2) if t.requires_grad)
    ref_grads = torch.autograd.grad(ref_out, inputs, utils.to_reference(grad))
    res_grads = torch.autograd.grad(
        res_out, tuple(t for t in (res1, res2) if t.requires_grad), grad
    )
    for actual, expected in zip(res_grads, ref_grads):
        utils.gems_assert_close(actual, expected, expected.dtype)


@pytest.mark.sub_backward
@pytest.mark.parametrize("scalar_first", [False, True])
@pytest.mark.parametrize("alpha", [1, 0.5, 0.5 + 0.25j])
@pytest.mark.parametrize(
    "dtype",
    utils.COMPLEX_DTYPES + ([torch.complex128] if utils.fp64_is_supported else []),
)
def test_sub_backward_complex_scalar(scalar_first, alpha, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device aten complex sub backward aborts the process; "
            "run with --ref cpu to exercise the kernel"
        )
    if flag_gems.vendor_name == "ascend":
        pytest.skip("Ascend does not support complex32")
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("TX81 does not support complex32")
    tensor = _randn((2, 3), dtype, flag_gems.device)
    ref_tensor = utils.to_reference(tensor).requires_grad_()
    res_tensor = tensor.detach().requires_grad_()
    scalar = 1.25 - 0.75j

    ref_out = (
        torch.sub(scalar, ref_tensor, alpha=alpha)
        if scalar_first
        else torch.sub(ref_tensor, scalar, alpha=alpha)
    )
    res_out = (
        flag_gems.sub(scalar, res_tensor, alpha=alpha)
        if scalar_first
        else flag_gems.sub(res_tensor, scalar, alpha=alpha)
    )
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, dtype)
    grad = _randn_like(res_out)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_tensor, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_tensor, grad)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.sub_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sub_backward_complex_conjugate_semantics(dtype):
    if flag_gems.vendor_name == "enflame":
        if dtype == torch.float32:
            pytest.skip(
                "enflame device aten abs backward returns wrong gradients; "
                "the abs().square() loss path is unusable"
            )
        if not utils.TO_CPU:
            pytest.skip(
                "enflame device aten complex backward aborts the process; "
                "run with --ref cpu to exercise the kernel"
            )
    # A non-real alpha makes the conjugate in -grad * conj(alpha) observable.
    # This scalar loss also checks conjugate-bit handling in autograd.
    inp = _randn((2, 3), dtype, flag_gems.device)
    other = _randn((1, 3), dtype, flag_gems.device)
    ref_inp = utils.to_reference(inp).requires_grad_()
    ref_other = utils.to_reference(other).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()
    alpha = 0.5 + 0.25j if dtype.is_complex else 0.5

    ref_out = torch.sub(ref_inp, ref_other, alpha=alpha)
    res_out = flag_gems.sub(res_inp, res_other, alpha=alpha)
    ref_loss = ref_out.abs().square().sum()
    res_loss = res_out.abs().square().sum()
    ref_grads = torch.autograd.grad(ref_loss, (ref_inp, ref_other))
    res_grads = torch.autograd.grad(res_loss, (res_inp, res_other))
    for actual, expected in zip(res_grads, ref_grads):
        utils.gems_assert_close(actual, expected, dtype)


@pytest.mark.sub_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("scalar_first", [False, True])
def test_sub_backward_registered_dispatch(dtype, scalar_first):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype == torch.complex64
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device aten complex sub backward aborts the process; "
            "run with --ref cpu to exercise the kernel"
        )
    tensor = _randn((4, 4), dtype, flag_gems.device)
    other = _randn_like(tensor)
    ref_tensor = utils.to_reference(tensor).requires_grad_()
    ref_other = utils.to_reference(other).requires_grad_()
    res_tensor = tensor.detach().requires_grad_()
    res_other = other.detach().requires_grad_()
    alpha = 0.5 + 0.25j if dtype.is_complex else 0.5
    ref_out = torch.sub(ref_tensor, ref_other, alpha=alpha)
    grad = _randn_like(tensor)
    ref_grads = torch.autograd.grad(
        ref_out, (ref_tensor, ref_other), utils.to_reference(grad)
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["sub"])
        res_out = torch.sub(res_tensor, res_other, alpha=alpha)
        assert "_SubBackward" in type(res_out.grad_fn).__name__
        if scalar_first:
            scalar_out = torch.sub(
                1.25 - 0.5j if dtype.is_complex else 1.25, res_tensor
            )
            assert "_SubBackward" in type(scalar_out.grad_fn).__name__
        res_grads = torch.autograd.grad(
            res_out,
            (res_tensor, res_other),
            grad,
        )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    for actual, expected in zip(res_grads, ref_grads):
        utils.gems_assert_close(actual, expected, dtype)


@pytest.mark.sub_backward
def test_sub_backward_cpu_isolation_while_enabled(monkeypatch):
    ref1 = torch.tensor([1.0, 3.0], requires_grad=True)
    ref2 = torch.tensor([2.0], requires_grad=True)
    expected = torch.autograd.grad(
        torch.sub(ref1, ref2, alpha=0.5), (ref1, ref2), torch.tensor([2.0, -1.0])
    )

    def unexpected_gems_call(*args, **kwargs):
        raise AssertionError("CPU subtraction must not call FlagGems")

    monkeypatch.setattr(flag_gems, "sub", unexpected_gems_call)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["sub"])
        actual_out = torch.sub(ref1, ref2, alpha=0.5)
        assert type(actual_out.grad_fn).__name__ == "SubBackward0"
        actual = torch.autograd.grad(
            actual_out, (ref1, ref2), torch.tensor([2.0, -1.0])
        )
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()
    for actual_grad, expected_grad in zip(actual, expected):
        utils.gems_assert_close(actual_grad, expected_grad, expected_grad.dtype)
