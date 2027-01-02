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

_GENERIC = getattr(flag_gems.special_entr, "attaches_autograd", False)
needs_generic = pytest.mark.skipif(
    not _GENERIC,
    reason="The generic autograd path in #12928 is replaced by a backend override",
)
_DTYPES = utils.FLOAT_DTYPES


@contextmanager
def _enable_special_entr():
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_entr"])
        yield
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()


def _check_backward(x, grad, *, dispatch=False):
    ref = utils.to_reference(x.detach())
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.entr(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        with _enable_special_entr():
            out = torch.special.entr(x)
    else:
        out = flag_gems.special_entr(x)
    assert type(out.grad_fn).__name__ == "_SpecialEntrFunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_entr_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_entr_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(0.01, 4.0)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_entr_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_entr_backward_strides(dtype):
    # Odd, unequal dimensions expose swapped strides and partial tiles.
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(0.01, 4.0)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_entr_backward
@needs_generic
def test_special_entr_backward_edges():
    x = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.0,
            10.0,
            1e-08,
            -1e-08,
            1e-30,
            1e-45,
            1e20,
            3.4028234663852886e38,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=True)


@pytest.mark.special_entr_backward
@needs_generic
def test_special_entr_backward_negative_views():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen ignores the neg view bit in the entr "
            "backward reference; the FlagGems kernel matches CPU ATen"
        )
    # Both arguments have a negative bit but unchanged underlying storage.
    x = torch.tensor([0.15, 0.25, 0.5, 0.8], device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, -3.0, 0.5], device=x.device)
    # Keep the views strided without requiring complex tensor support.
    inp = torch._neg_view(torch.stack((x, -x), dim=-1)[:, 1])
    upstream = torch._neg_view(torch.stack((x, grad), dim=-1)[:, 1])
    assert inp.is_neg() and upstream.is_neg()
    _check_backward(inp, upstream)


@pytest.mark.special_entr_backward
@needs_generic
@pytest.mark.parametrize("variable_grad", [False, True])
def test_special_entr_double_backward(variable_grad):
    x = torch.tensor([0.15, 0.25, 0.5, 0.8], device=flag_gems.device)
    grad = torch.tensor([-0.5, 1.0, 0.25, 1.5], device=x.device)
    gg = torch.tensor([2.0, -1.0, 0.5, 1.25], device=x.device)

    def second(op, inp, g, v):
        inp = inp.detach().requires_grad_()
        g = g.detach().requires_grad_(variable_grad)
        (dx,) = torch.autograd.grad(op(inp), inp, g, create_graph=True)
        targets = (inp, g) if variable_grad else (inp,)
        return torch.autograd.grad(dx, targets, v)

    expected = second(
        torch.special.entr,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(gg),
    )
    actual = second(flag_gems.special_entr, x, grad, gg)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value, ref, x.dtype)


@pytest.mark.special_entr_backward
@needs_generic
def test_special_entr_forward_only_override(monkeypatch):
    # A vendor override may implement only forward and rely on ATen autograd.
    original = flag_gems.special_entr

    def special_entr(x):
        with torch.no_grad():
            return original(x)

    x = torch.tensor([0.25, 0.75], device=flag_gems.device, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    native = torch.special.entr(ref)
    expected = torch.autograd.grad(native.sum(), ref)[0]
    monkeypatch.setattr(flag_gems, "special_entr", special_entr)
    with _enable_special_entr():
        assert "special_entr" in flag_gems.current_work_registrar.get_all_keys()
        y = torch.special.entr(x)
        assert type(y.grad_fn) is type(native.grad_fn)
        actual = torch.autograd.grad(y.sum(), x)[0]
        cpu = torch.tensor([0.5], requires_grad=True, device="cpu")
        assert torch.special.entr(cpu).grad_fn is not None
    utils.gems_assert_close(actual, expected, x.dtype)


@pytest.mark.special_entr_backward
@needs_generic
@pytest.mark.skipif(
    not utils.fp64_is_supported or flag_gems.vendor_name != "nvidia",
    reason="The FP64 regression in #12928 requires NVIDIA double precision",
)
def test_special_entr_backward_fp64():
    x = torch.tensor(
        [0.125, 0.5, 1.0, 1e60, 1e-80], dtype=torch.float64, device=flag_gems.device
    )
    _check_backward(x, torch.ones_like(x))
