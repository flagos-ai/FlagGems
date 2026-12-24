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

_GENERIC = getattr(flag_gems.special_log_ndtr, "attaches_autograd", False)
needs_generic = pytest.mark.skipif(
    not _GENERIC,
    reason="The generic autograd path in #12933 is replaced by a backend override",
)
# The generic log_ndtr forward supports only FP32.
_DTYPES = [torch.float32]


def _check_backward(x, grad, *, dispatch=False):
    ref = utils.to_reference(x.detach())
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.log_ndtr(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["special_log_ndtr"])
            out = torch.special.log_ndtr(x)
        finally:
            lib._destroy()
    else:
        out = flag_gems.special_log_ndtr(x)
    assert type(out.grad_fn).__name__ == "_SpecialLogNdtrFunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_log_ndtr_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_log_ndtr_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(-6.0, 6.0)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_log_ndtr_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_log_ndtr_backward_strides(dtype):
    # Odd, unequal dimensions expose swapped strides and partial tiles.
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(-6.0, 6.0)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_log_ndtr_backward
@needs_generic
def test_special_log_ndtr_backward_edges():
    x = torch.tensor(
        [
            0.0,
            -0.0,
            1e-08,
            -1e-08,
            0.0001,
            -0.0001,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            3.0,
            -3.0,
            8.0,
            -8.0,
            -8.5,
            -10.0,
            -40.0,
            -80.0,
            8.0,
            30.0,
            40.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=flag_gems.vendor_name == "nvidia")


@pytest.mark.special_log_ndtr_backward
@needs_generic
def test_special_log_ndtr_backward_negative_views():
    # Both arguments have a negative bit but unchanged underlying storage.
    x = torch.tensor([-1.25, 0.0, 0.2, 2.0], device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, -3.0, 0.5], device=x.device)
    # The imaginary part of a conjugate is a lazy negative view.
    inp = torch.view_as_complex(torch.stack((x, -x), dim=-1)).conj().imag
    upstream = torch.view_as_complex(torch.stack((x, grad), dim=-1)).conj().imag
    assert inp.is_neg() and upstream.is_neg()
    _check_backward(inp, upstream)


@pytest.mark.special_log_ndtr_backward
@needs_generic
@pytest.mark.parametrize("variable_grad", [False, True])
def test_special_log_ndtr_double_backward(variable_grad):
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
        torch.special.log_ndtr,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(gg),
    )
    actual = second(flag_gems.special_log_ndtr, x, grad, gg)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value, ref, x.dtype)


@pytest.mark.special_log_ndtr_backward
@needs_generic
def test_special_log_ndtr_forward_only_override(monkeypatch):
    # A vendor override may implement only forward and rely on ATen autograd.
    original = flag_gems.special_log_ndtr

    def special_log_ndtr(x):
        with torch.no_grad():
            return original(x)

    x = torch.tensor([0.25, 0.75], device=flag_gems.device, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    native = torch.special.log_ndtr(ref)
    expected = torch.autograd.grad(native.sum(), ref)[0]
    monkeypatch.setattr(flag_gems, "special_log_ndtr", special_log_ndtr)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_log_ndtr"])
        assert "special_log_ndtr" in flag_gems.current_work_registrar.get_all_keys()
        y = torch.special.log_ndtr(x)
        assert type(y.grad_fn) is type(native.grad_fn)
        actual = torch.autograd.grad(y.sum(), x)[0]
        cpu = torch.tensor([0.5], requires_grad=True, device="cpu")
        assert torch.special.log_ndtr(cpu).grad_fn is not None
    finally:
        lib._destroy()
    utils.gems_assert_close(actual, expected, x.dtype)
