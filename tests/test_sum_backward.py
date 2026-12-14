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


@pytest.mark.sum_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (8,), (7, 9), (3, 4, 5)])
def test_sum_backward(shape, dtype):
    # Non-contiguous transposed layouts exercise the stride handling.
    shape = shape[::-1]
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sum(ref_inp)
    res_out = flag_gems.sum(inp)
    # Two-stage bf16 sum rounds each partial to bf16; use the same
    # numel-scaled tolerance as master's test_sum.
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.numel())

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(
        ref_out, ref_inp, ref_grad, allow_unused=True, materialize_grads=True
    )[0]
    res_in_grad = torch.autograd.grad(
        res_out, inp, out_grad, allow_unused=True, materialize_grads=True
    )[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sum_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sum_backward_zero_grad(dtype):
    # A non-unit upstream gradient must fill the input gradient uniformly.
    inp = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    res_out = flag_gems.sum(inp)

    out_grad = torch.full([], 2.5, dtype=dtype, device=flag_gems.device)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    assert torch.allclose(res_in_grad, torch.full_like(res_in_grad, 2.5))


@pytest.mark.sum_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sum_backward_dtype(dtype):
    # sum(dtype=...) casts the forward; the input gradient keeps the input dtype.
    inp = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sum(ref_inp, dtype=torch.float32)
    res_out = flag_gems.sum(inp, dtype=torch.float32)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert res_in_grad.dtype == dtype
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sum_backward
@pytest.mark.parametrize("dim", [None, [], 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 0, 4)])
def test_sum_backward_dispatch(dim, keepdim, shape):
    shape = shape
    inp = torch.randn(shape, device=flag_gems.device).transpose(0, 2)
    inp.requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    ref = torch.sum(ref_inp, dim=dim, keepdim=keepdim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sum_dim"])
        res = torch.sum(inp, dim=dim, keepdim=keepdim)
    finally:
        lib._destroy()
    assert type(res.grad_fn).__name__ == "_SumDimBackward"
    outputs, refs = (res,), (ref,)
    grads = (torch.randn_like(res),)
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    expected = torch.autograd.grad(
        refs, ref_inp, tuple(utils.to_reference(g, True) for g in grads)
    )[0]
    torch.testing.assert_close(
        actual.cpu(),
        expected.to(dtype=actual.dtype).cpu(),
        rtol=2e-4,
        atol=2e-5,
        equal_nan=True,
    )


@pytest.mark.sum_backward
@pytest.mark.parametrize("dim", [0, -1, [], (), None])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_backward_scalar_dispatch(dim, keepdim):
    inp = torch.randn((), device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    ref = torch.sum(ref_inp, dim=dim, keepdim=keepdim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sum_dim"])
        res = torch.sum(inp, dim=dim, keepdim=keepdim)
    finally:
        lib._destroy()
    assert res.shape == ref.shape
    grad = torch.randn_like(res)
    actual = torch.autograd.grad(res, inp, grad)[0]
    expected = torch.autograd.grad(ref, ref_inp, utils.to_reference(grad, True))[0]
    torch.testing.assert_close(actual.cpu(), expected.to(actual.dtype).cpu())


@pytest.mark.sum_backward
@pytest.mark.parametrize("dim", [2, -3, [0, 0], [0, 2]])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_sum_backward_invalid_dim(dim, requires_grad):
    inp = torch.randn(2, 3, device=flag_gems.device, requires_grad=requires_grad)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sum_dim"])
        with pytest.raises((IndexError, RuntimeError)):
            torch.sum(inp, dim=dim)
    finally:
        lib._destroy()


@pytest.mark.sum_backward
def test_sum_backward_cpu_scope():
    inp = torch.randn(3, 4, requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sum_dim"])
        out = torch.sum(inp, dim=1)
        assert out.requires_grad
        torch.autograd.grad(out.sum(), inp)
    finally:
        lib._destroy()
    assert torch.sum(inp, dim=1).requires_grad
