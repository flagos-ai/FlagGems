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

from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.relu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.relu(ref_inp)
    res_out = flag_gems.relu(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.relu_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.relu_(ref_inp)
    res_out = flag_gems.relu_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.relu_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.relu is not flag_gems.ops.relu,
    reason="requires the generic relu implementation",
)
def test_relu_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.relu(ref_inp), ref_inp, utils.to_reference(grad)
    )

    inp.requires_grad_()
    out = flag_gems.relu(inp)
    assert "ReluFunction" in type(out.grad_fn).__name__
    (result,) = torch.autograd.grad(out, inp, grad)
    utils.gems_assert_close(result, ref_grad, dtype)


@pytest.mark.relu_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_relu_backward_boundary(dtype):
    inp = torch.tensor([-2.0, -0.0, 0.0, 1.5], dtype=dtype, device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=flag_gems.device)
    result = flag_gems.relu(inp)
    grad_input = flag_gems.relu_backward(grad, result)
    expected = torch.tensor([0.0, 0.0, 0.0, 4.0], dtype=dtype, device=flag_gems.device)
    utils.gems_assert_equal(grad_input, utils.to_reference(expected))


@pytest.mark.relu_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.relu is not flag_gems.ops.relu,
    reason="requires the generic relu implementation",
)
def test_relu_backward_noncontiguous(dtype):
    inp = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()
    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.relu(ref_inp), ref_inp, utils.to_reference(grad)
    )

    inp.requires_grad_()
    (result,) = torch.autograd.grad(flag_gems.relu(inp), inp, grad)
    utils.gems_assert_close(result, ref_grad, dtype)


@pytest.mark.relu_backward
@pytest.mark.skipif(
    flag_gems.relu is not flag_gems.ops.relu,
    reason="requires the generic relu implementation",
)
def test_relu_backward_registered_fallthrough():
    inp = torch.randn((7, 11), device=flag_gems.device, requires_grad=True)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    (expected,) = torch.autograd.grad(
        torch.relu(ref_inp), ref_inp, utils.to_reference(grad)
    )

    missing = object()
    previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
    try:
        with torch.library._scoped_library("aten", "IMPL") as lib:
            with patch.object(lib, "impl", wraps=lib.impl) as register:
                flag_gems.only_enable(lib=lib, include=["relu"])
            register.assert_any_call(
                "relu",
                torch.library.fallthrough_kernel,
                flag_gems.AUTOGRAD_BACKEND_DISPATCH_KEY,
            )
            out = torch.relu(inp)
            if flag_gems.relu is flag_gems.ops.relu:
                assert "ReluFunction" in type(out.grad_fn).__name__
            (result,) = torch.autograd.grad(out, inp, grad)

            cpu_input = torch.tensor([-1.0, 2.0], device="cpu", requires_grad=True)
            (cpu_grad,) = torch.autograd.grad(torch.relu(cpu_input).sum(), cpu_input)
            utils.gems_assert_equal(cpu_grad, torch.tensor([0.0, 1.0], device="cpu"))
    finally:
        if previous_registrar is missing:
            del flag_gems.current_work_registrar
        else:
            flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(result, expected)


@pytest.mark.relu_backward
@pytest.mark.skipif(
    flag_gems.relu is not flag_gems.ops.relu,
    reason="requires the generic relu implementation",
)
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="ProfilerActivity.CUDA is only available on NVIDIA hardware",
)
def test_relu_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn(
        (64, 129), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(inp)
    out = flag_gems.relu(inp)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "relu_backward" in item[0].lower()]
    assert len(backward) == 1 and backward[0][1] == 1, launches


@pytest.mark.relu_backward
@pytest.mark.skipif(
    flag_gems.relu_backward is not flag_gems.ops.relu_backward,
    reason="requires the generic ReLU backward wrapper",
)
def test_relu_backward_nan_result():
    device = flag_gems.device
    result = torch.tensor([0.0, float("nan"), 1.0], device=device)
    grad = torch.tensor([2.0, 3.0, 4.0], device=device)
    expected = torch.ops.aten.threshold_backward(grad, result, 0)
    actual = flag_gems.relu_backward(grad, result)
    utils.gems_assert_equal(actual, utils.to_reference(expected))
