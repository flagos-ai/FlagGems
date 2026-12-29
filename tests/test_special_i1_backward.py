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

from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_GENERIC = getattr(flag_gems.special_i1, "attaches_autograd", False)
needs_generic = pytest.mark.skipif(
    not _GENERIC,
    reason="The generic autograd path in #12931 is replaced by a backend override",
)
_DTYPES = utils.FLOAT_DTYPES


@contextmanager
def _enable_special_i1():
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_i1"])
        yield
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()


def _check_backward(x, grad, *, dispatch=False):
    ref = utils.to_reference(x.detach())
    # ATen's backward is unavailable for fp16 and bf16.
    if ref.dtype in (torch.float16, torch.bfloat16):
        ref = ref.float()
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.i1(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        with _enable_special_i1():
            out = torch.special.i1(x)
    else:
        out = flag_gems.special_i1(x)
    assert type(out.grad_fn).__name__ == "_SpecialI1FunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_i1_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_i1_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(-5.0, 5.0)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_i1_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_i1_backward_strides(dtype):
    # Odd, unequal dimensions expose swapped strides and partial tiles.
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(-5.0, 5.0)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_i1_backward
@needs_generic
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not utils.TO_CPU,
    reason=(
        "enflame device-side ATen special_i1 backward deviates from the FP64 "
        "truth by ~3e-6 at x=85, beyond the fp32 rtol 1.3e-6; the CPU "
        "reference matches this kernel"
    ),
)
def test_special_i1_backward_edges():
    x = torch.tensor(
        [
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            1e-13,
            -1e-13,
            1e-12,
            -1e-12,
            1e-11,
            -1e-11,
            1e-08,
            -1e-08,
            0.0001,
            -0.0001,
            0.01,
            -0.01,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            3.7499999,
            -3.7499999,
            3.75,
            -3.75,
            3.7500001,
            -3.7500001,
            5.0,
            -5.0,
            10.0,
            -10.0,
            20.0,
            -20.0,
            50.0,
            -50.0,
            85.0,
            -85.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=True)


@pytest.mark.special_i1_backward
@needs_generic
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame" and not utils.TO_CPU,
    reason=(
        "enflame device-side ATen special_i1 backward returns sign-flipped "
        "gradients for neg-bit views; the CPU reference matches this kernel"
    ),
)
def test_special_i1_backward_negative_views():
    # Both arguments have a negative bit but unchanged underlying storage.
    x = torch.tensor([-1.25, 0.0, 0.2, 2.0], device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, -3.0, 0.5], device=x.device)
    # The imaginary part of a conjugate is a lazy negative view.
    inp = torch.view_as_complex(torch.stack((x, -x), dim=-1)).conj().imag
    upstream = torch.view_as_complex(torch.stack((x, grad), dim=-1)).conj().imag
    assert inp.is_neg() and upstream.is_neg()
    _check_backward(inp, upstream)


@pytest.mark.special_i1_backward
@needs_generic
@pytest.mark.parametrize("variable_grad", [False, True])
def test_special_i1_double_backward(variable_grad):
    x = torch.tensor([-1.25, 0.0, 0.2, 2.0], device=flag_gems.device)
    grad = torch.tensor([-0.5, 1.0, 0.25, 1.5], device=x.device)
    gg = torch.tensor([2.0, -1.0, 0.5, 1.25], device=x.device)

    def second(op, inp, g, v):
        inp = inp.detach().requires_grad_()
        g = g.detach().requires_grad_(variable_grad)
        (dx,) = torch.autograd.grad(op(inp), inp, g, create_graph=True)
        targets = (inp, g) if variable_grad else (inp,)
        return torch.autograd.grad(dx, targets, v)

    expected = second(
        torch.special.i1,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(gg),
    )
    actual = second(flag_gems.special_i1, x, grad, gg)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value, ref, x.dtype)


@pytest.mark.special_i1_backward
@needs_generic
def test_special_i1_forward_only_override(monkeypatch):
    # A vendor override may implement only forward and rely on ATen autograd.
    original = flag_gems.special_i1

    def special_i1(x):
        with torch.no_grad():
            return original(x)

    x = torch.tensor([0.25, 0.75], device=flag_gems.device, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    native = torch.special.i1(ref)
    expected = torch.autograd.grad(native.sum(), ref)[0]
    monkeypatch.setattr(flag_gems, "special_i1", special_i1)
    with _enable_special_i1():
        assert "special_i1" in flag_gems.current_work_registrar.get_all_keys()
        y = torch.special.i1(x)
        assert type(y.grad_fn) is type(native.grad_fn)
        actual = torch.autograd.grad(y.sum(), x)[0]
        cpu = torch.tensor([0.5], requires_grad=True, device="cpu")
        assert torch.special.i1(cpu).grad_fn is not None
    utils.gems_assert_close(actual, expected, x.dtype)


@pytest.mark.special_i1_backward
@needs_generic
@utils._SKIP_FP64
def test_special_i1_backward_fp64():
    # Use CPU ATen even when the device lacks a native FP64 i1 implementation.
    ref = torch.tensor(
        [
            -700.0,
            -100.0,
            -16.0,
            -3.75,
            -0.25,
            0.0,
            0.75,
            9.0,
            16.01,
            65.0,
            100.0,
            700.0,
        ],
        dtype=torch.float64,
        device="cpu",
        requires_grad=True,
    )
    grad = torch.ones_like(ref)
    grad[ref == 0] = 1e100
    grad[ref == 0.75] = -1e100
    expected = torch.special.i1(ref)
    (expected_grad,) = torch.autograd.grad(expected, ref, grad)

    x = ref.detach().to(flag_gems.device).requires_grad_()
    out = flag_gems.special_i1(x)
    (actual_grad,) = torch.autograd.grad(out, x, grad.to(x))
    utils.gems_assert_close(out, expected, x.dtype, atol=0.0)
    utils.gems_assert_close(actual_grad, expected_grad, x.dtype, atol=0.0)
