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

_GENERIC = getattr(flag_gems.special_ndtri, "attaches_autograd", False)
needs_generic = pytest.mark.skipif(
    not _GENERIC,
    reason="The generic autograd path in #12934 is replaced by a backend override",
)
# ATen ndtri supports FP32 and FP64 only.
_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])


def _quantile_reference(x):
    # The derivative magnifies a one-ulp quantile error in the tails. Keep
    # the reference in double precision even on devices without FP64.
    ref = utils.to_reference(x.detach(), True)
    if ref.dtype != torch.float64:
        return ref.to(device="cpu", dtype=torch.float64)
    return ref


@contextmanager
def _enable_special_ndtri():
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["special_ndtri"])
        yield
    finally:
        flag_gems.current_work_registrar = previous_registrar
        lib._destroy()


def _check_backward(x, grad, *, dispatch=False):
    ref = _quantile_reference(x)
    ref.requires_grad_(True)
    expected = torch.autograd.grad(torch.special.ndtri(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        with _enable_special_ndtri():
            out = torch.special.ndtri(x)
    else:
        out = flag_gems.special_ndtri(x)
    assert type(out.grad_fn).__name__ == "_SpecialNdtriFunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_ndtri_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_ndtri_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(0.001, 0.999)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_ndtri_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_ndtri_backward_strides(dtype):
    # Odd, unequal dimensions expose swapped strides and partial tiles.
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(0.001, 0.999)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_ndtri_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_ndtri_backward_edges(dtype):
    x = torch.tensor(
        [
            0.0,
            1.0,
            0.5,
            0.1,
            0.9,
            1e-6,
            1.0 - 1e-6,
            -1.0,
            2.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=True)


@pytest.mark.special_ndtri_backward
@needs_generic
def test_special_ndtri_backward_tail():
    # Check cancellation near the old 1/8 split and rounding in the far
    # tail, where exp(quantile**2 / 2) amplifies a single FP32 ulp.
    x = torch.tensor(
        [0.12512928, 0.12344305, 0.03125, 1e-12, 1e-20, 1.206129e-31, 1e-38],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref = _quantile_reference(x).requires_grad_()
    ref_out = torch.special.ndtri(ref)
    expected = torch.autograd.grad(ref_out.sum(), ref)[0]
    x.requires_grad_()
    out = flag_gems.special_ndtri(x)
    utils.gems_assert_close(out, ref_out, x.dtype, atol=0)
    actual = torch.autograd.grad(out.sum(), x)[0]
    expected = expected.float()
    # Comparing the relative error to zero keeps the bound at exactly 2e-5.
    relative_error = (actual.to(expected.device) - expected) / expected
    utils.gems_assert_close(
        relative_error, torch.zeros_like(relative_error), torch.float32, atol=2e-5
    )


@pytest.mark.special_ndtri_backward
@needs_generic
@utils._SKIP_COMPLEX
def test_special_ndtri_backward_negative_views():
    # Both arguments have a negative bit but unchanged underlying storage.
    x = torch.tensor([0.15, 0.25, 0.5, 0.8], device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, -3.0, 0.5], device=x.device)
    # The imaginary part of a conjugate is a lazy negative view.
    inp = torch.view_as_complex(torch.stack((x, -x), dim=-1)).conj().imag
    upstream = torch.view_as_complex(torch.stack((x, grad), dim=-1)).conj().imag
    assert inp.is_neg() and upstream.is_neg()
    _check_backward(inp, upstream)


@pytest.mark.special_ndtri_backward
@needs_generic
@pytest.mark.parametrize("variable_grad", [False, True])
def test_special_ndtri_double_backward(variable_grad):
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
        torch.special.ndtri,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(gg),
    )
    actual = second(flag_gems.special_ndtri, x, grad, gg)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value, ref, x.dtype)


@pytest.mark.special_ndtri_backward
@needs_generic
def test_special_ndtri_forward_only_override(monkeypatch):
    # A vendor override may implement only forward and rely on ATen autograd.
    original = flag_gems.special_ndtri

    def special_ndtri(x):
        with torch.no_grad():
            return original(x)

    x = torch.tensor([0.25, 0.75], device=flag_gems.device, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    native = torch.special.ndtri(ref)
    expected = torch.autograd.grad(native.sum(), ref)[0]
    monkeypatch.setattr(flag_gems, "special_ndtri", special_ndtri)
    with _enable_special_ndtri():
        assert "special_ndtri" in flag_gems.current_work_registrar.get_all_keys()
        y = torch.special.ndtri(x)
        assert type(y.grad_fn) is type(native.grad_fn)
        actual = torch.autograd.grad(y.sum(), x)[0]
        cpu = torch.tensor([0.5], requires_grad=True, device="cpu")
        assert torch.special.ndtri(cpu).grad_fn is not None
    utils.gems_assert_close(actual, expected, x.dtype)
