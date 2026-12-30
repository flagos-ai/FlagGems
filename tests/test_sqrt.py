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


@pytest.mark.sqrt
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_sqrt(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sqrt(ref_inp)
    res_out = flag_gems.sqrt(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.sqrt_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_sqrt_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.sqrt_(ref_inp)
    res_out = flag_gems.sqrt_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.sqrt_backward
@pytest.mark.parametrize("shape", [(), (0,), (17,), (7, 9), (1025,)])
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
@pytest.mark.parametrize("dispatch", [False, True])
def test_sqrt_backward(shape, dtype, dispatch):
    inp = (
        torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.1
    ).requires_grad_()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_out = torch.sqrt(ref_inp)
    if dispatch:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["sqrt"])
            res_out = torch.sqrt(inp)
        finally:
            lib._destroy()
        assert type(res_out.grad_fn).__name__ == "_SqrtBackward"
    else:
        res_out = flag_gems.sqrt(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)
    grad = torch.randn_like(res_out)
    expected = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))[0]
    actual = torch.autograd.grad(res_out, inp, grad)[0]
    utils.gems_assert_close(actual, expected, dtype)
    direct = flag_gems.sqrt_backward(grad, res_out.detach())
    utils.gems_assert_close(direct, expected, dtype)


@pytest.mark.sqrt_backward
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["transpose", "slice", "expanded"])
def test_sqrt_backward_layout(dtype, layout):
    inp = torch.rand((7, 18), dtype=dtype, device=flag_gems.device) + 0.1
    if layout == "transpose":
        inp = inp.t()
    elif layout == "slice":
        inp = inp[:, ::2]
    else:
        inp = inp[:1].expand(7, 18)
    inp.requires_grad_()
    ref = utils.to_reference(inp.detach()).requires_grad_()
    result = flag_gems.sqrt(inp)
    expected = torch.sqrt(ref)
    grad = torch.ones((), dtype=dtype, device=inp.device).expand_as(inp)
    actual = torch.autograd.grad(result, inp, grad)[0]
    ref_grad = torch.autograd.grad(expected, ref, utils.to_reference(grad))[0]
    utils.gems_assert_close(actual, ref_grad, dtype)
    direct = flag_gems.sqrt_backward(grad, result.detach())
    utils.gems_assert_close(direct, ref_grad, dtype)


@pytest.mark.sqrt_backward
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_sqrt_backward_special_values(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device aten torch.sqrt(-0.0) returns +0.0, so the device "
            "autograd reference yields -inf at index 1 while the FlagGems kernel "
            "matches CPU semantics; --ref cpu is unaffected"
        )
    inp = torch.tensor(
        [0.0, -0.0, -1.0, float("inf"), float("nan"), 1.0],
        dtype=dtype,
        device=flag_gems.device,
    ).requires_grad_()
    ref = utils.to_reference(inp.detach()).requires_grad_()
    grad = torch.tensor([1.0, -1.0, 1.0, 1.0, 0.0, 0.0], dtype=dtype, device=inp.device)
    actual = torch.autograd.grad(flag_gems.sqrt(inp), inp, grad)[0]
    expected = torch.autograd.grad(torch.sqrt(ref), ref, utils.to_reference(grad))[0]
    utils.gems_assert_close(actual, expected, dtype, equal_nan=True)
    zero_grad = torch.zeros_like(inp)
    actual = flag_gems.sqrt_backward(zero_grad, flag_gems.sqrt(inp.detach()))
    expected = utils.to_reference(zero_grad) / (2 * torch.sqrt(ref.detach()))
    utils.gems_assert_close(actual, expected, dtype, equal_nan=True)


@pytest.mark.sqrt_backward
def test_sqrt_backward_saved_result_version():
    inp = torch.ones(3, device=flag_gems.device, requires_grad=True)
    result = flag_gems.sqrt(inp)
    with torch.no_grad():
        result.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.sum().backward()


@pytest.mark.sqrt_backward
def test_sqrt_backward_cpu_during_dispatch():
    inp = torch.tensor([1.0, 4.0, 9.0], requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sqrt"])
        result = torch.sqrt(inp)
        actual = torch.autograd.grad(result, inp, torch.ones_like(result))[0]
    finally:
        lib._destroy()
    assert type(result.grad_fn).__name__ == "SqrtBackward0"
    utils.gems_assert_close(result, torch.tensor([1.0, 2.0, 3.0]), inp.dtype)
    utils.gems_assert_close(actual, torch.tensor([0.5, 0.25, 1 / 6]), inp.dtype)


@pytest.mark.sqrt
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP64")
def test_hygon_sqrt_fp64_autograd():
    ref = torch.linspace(0.25, 4.0, 257, dtype=torch.float64, requires_grad=True)
    x = ref.detach().to(flag_gems.device).requires_grad_()
    expected = torch.sqrt(ref)
    actual = flag_gems.sqrt(x)
    grad = torch.linspace(-1, 1, x.numel(), dtype=x.dtype)
    expected.backward(grad)
    actual.backward(grad.to(x.device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x.grad.cpu(), ref.grad, rtol=1e-12, atol=1e-12)
