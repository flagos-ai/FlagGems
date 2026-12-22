# Copyright 2026, The FlagOS Contributors.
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


@pytest.mark.tan_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tan_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward_zero(dtype):
    # d/dx tan(x) at x = 0 is exactly 1.
    inp = torch.zeros((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tan
@pytest.mark.tan_backward
@pytest.mark.parametrize("dim", [None, 0, -1])
def test_torch_tan_dispatches_to_gems(dim, monkeypatch):
    inp = (
        torch.linspace(-1.0, 1.0, 24, dtype=torch.float32, device=flag_gems.device)
        .reshape(4, 6)
        .requires_grad_()
    )
    if dim is not None:
        inp = inp.transpose(0, dim)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    expected = torch.tan(ref_inp)

    calls = []
    original = flag_gems.tan

    def tracked_tan(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    tracked_tan.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "tan", tracked_tan)
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["tan"])
        actual = torch.tan(inp)
        assert len(calls) == 1
        assert calls[0] is inp
        assert actual.grad_fn is not None
        utils.gems_assert_close(actual, expected, inp.dtype)
        grad = torch.randn_like(actual)
        (actual_grad,) = torch.autograd.grad(actual, inp, grad)
        (expected_grad,) = torch.autograd.grad(
            expected, ref_inp, utils.to_reference(grad)
        )
        utils.gems_assert_close(actual_grad, expected_grad, inp.dtype)
    finally:
        flag_gems.current_work_registrar = previous
        lib._destroy()


@pytest.mark.tan
@pytest.mark.tan_backward
def test_torch_tan_cpu_autograd_isolated(monkeypatch):
    inp = torch.linspace(
        -1.0, 1.0, 24, dtype=torch.float32, device="cpu", requires_grad=True
    )
    expected_out = torch.tan(inp)
    grad = torch.linspace(-0.5, 0.5, inp.numel()).reshape_as(inp)
    expected_grad = grad / torch.cos(inp).square()
    calls = []
    original = flag_gems.tan

    def tracked_tan(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    tracked_tan.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "tan", tracked_tan)
    lib = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["tan"])
        actual = torch.tan(inp)
        assert actual.requires_grad
        assert actual.grad_fn is not None
        assert type(actual.grad_fn).__name__ == "TanBackward0"
        (actual_grad,) = torch.autograd.grad(actual, inp, grad)
    finally:
        flag_gems.current_work_registrar = previous
        lib._destroy()

    assert calls == []
    utils.gems_assert_close(actual, expected_out, inp.dtype)
    utils.gems_assert_close(actual_grad, expected_grad, inp.dtype)


@pytest.mark.tan_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tan_backward_strided(dtype):
    inp = torch.randn((7, 9), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp = inp.transpose(0, -1)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()

    ref_out = torch.tan(ref_inp)
    res_out = flag_gems.tan(inp)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.tan
@pytest.mark.tan_backward
@pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="Requires native FP64; an FP32 fallback cannot validate FP64 precision",
)
def test_tan_float64_precision(monkeypatch):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic and the Triton compiler "
            "cannot legalize float64 tan, so the 1e-12 tolerance is unreachable"
        )
    # Keep the 1e-12 relative tolerance so a float32 round trip fails this test.
    monkeypatch.setitem(flag_gems.testing.RESOLUTION, torch.float64, 1e-12)
    inp = torch.linspace(
        -1.5, 1.5, 31, dtype=torch.float64, device=flag_gems.device, requires_grad=True
    )
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    expected = torch.tan(ref_inp)
    actual = flag_gems.tan(inp)
    utils.gems_assert_close(actual, expected, inp.dtype, atol=1e-12)

    grad = torch.linspace(-0.5, 0.5, 31, dtype=torch.float64, device=inp.device)
    (actual_grad,) = torch.autograd.grad(actual, inp, grad)
    (expected_grad,) = torch.autograd.grad(expected, ref_inp, utils.to_reference(grad))
    utils.gems_assert_close(actual_grad, expected_grad, inp.dtype, atol=1e-12)


@pytest.mark.tan
@pytest.mark.tan_backward
def test_tan_backward_first_order_only():
    inp = torch.randn(16, device=flag_gems.device, requires_grad=True)
    actual = flag_gems.tan(inp)
    grad = torch.randn_like(actual, requires_grad=True)
    (actual_grad,) = torch.autograd.grad(actual, inp, grad, create_graph=True)
    assert type(actual_grad.grad_fn).__name__ == "Error"
