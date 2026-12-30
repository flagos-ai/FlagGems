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

_GENERIC = getattr(flag_gems.special_i1e, "attaches_autograd", False)
needs_generic = pytest.mark.skipif(
    not _GENERIC,
    reason="The generic autograd path in #12932 is replaced by a backend override",
)
_DTYPES = utils.FLOAT_DTYPES


@contextmanager
def _enable_special_i1e():
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["special_i1e"])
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
    expected = torch.autograd.grad(torch.special.i1e(ref), ref, grad.to(ref))[0]

    x.requires_grad_(True)
    if dispatch:
        with _enable_special_i1e():
            out = torch.special.i1e(x)
    else:
        out = flag_gems.special_i1e(x)
    assert type(out.grad_fn).__name__ == "_SpecialI1EFunctionBackward"
    actual = torch.autograd.grad(out, x, grad)[0]
    utils.gems_assert_close(actual, expected, x.dtype, equal_nan=True)


@pytest.mark.special_i1e_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", [*utils.POINTWISE_SHAPES, (3, 0)])
def test_special_i1e_backward(shape, dtype):
    x = torch.empty(shape, device=flag_gems.device, dtype=dtype).uniform_(-5.0, 5.0)
    _check_backward(x, torch.randn_like(x))


@pytest.mark.special_i1e_backward
@needs_generic
@pytest.mark.parametrize("dtype", _DTYPES)
def test_special_i1e_backward_strides(dtype):
    # Odd, unequal dimensions expose swapped strides and partial tiles.
    x = (
        torch.empty((19, 13), device=flag_gems.device, dtype=dtype)
        .uniform_(-5.0, 5.0)
        .t()
    )
    grad = torch.randn((13, 38), device=x.device, dtype=dtype)[:, ::2]
    _check_backward(x, grad)
    _check_backward(x.detach(), grad[:, :1].expand_as(x))


@pytest.mark.special_i1e_backward
@needs_generic
def test_special_i1e_backward_export():
    x = torch.tensor([-1.25, 0.0, 0.25, 2.0], device=flag_gems.device)
    grad = torch.tensor([0.5, -2.0, 1.0, 3.0], device=x.device)
    ref = utils.to_reference(x.detach()).requires_grad_()
    (expected,) = torch.autograd.grad(torch.special.i1e(ref), ref, grad.to(ref))
    actual = flag_gems.special_i1e_backward(grad, x)
    utils.gems_assert_close(actual, expected, x.dtype)

    with pytest.raises(ValueError, match="same shape"):
        flag_gems.special_i1e_backward(grad, x[:1])


@pytest.mark.special_i1e_backward
@needs_generic
def test_special_i1e_backward_edges():
    x = torch.tensor(
        [
            0.0,
            -0.0,
            -100.0,
            100.0,
            -20.0,
            20.0,
            -8.0,
            8.0,
            -3.75,
            3.75,
            -1.0,
            1.0,
            -0.51,
            0.51,
            -0.5,
            0.5,
            -0.25,
            0.25,
            -0.1,
            0.1,
            -0.001,
            0.001,
            -1e-06,
            1e-06,
            -1e-08,
            1e-08,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x), dispatch=True)


@pytest.mark.special_i1e_backward
@needs_generic
@utils._SKIP_COMPLEX
def test_special_i1e_backward_negative_views():
    # Both arguments have a negative bit but unchanged underlying storage.
    x = torch.tensor([-1.25, 0.0, 0.2, 2.0], device=flag_gems.device)
    grad = torch.tensor([1.0, 2.0, -3.0, 0.5], device=x.device)
    # The imaginary part of a conjugate is a lazy negative view.
    inp = torch.view_as_complex(torch.stack((x, -x), dim=-1)).conj().imag
    upstream = torch.view_as_complex(torch.stack((x, grad), dim=-1)).conj().imag
    assert inp.is_neg() and upstream.is_neg()
    _check_backward(inp, upstream)


@pytest.mark.special_i1e_backward
@needs_generic
@pytest.mark.parametrize("variable_grad", [False, True])
def test_special_i1e_double_backward(variable_grad):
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
        torch.special.i1e,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(gg),
    )
    actual = second(flag_gems.special_i1e, x, grad, gg)
    for value, ref in zip(actual, expected):
        utils.gems_assert_close(value, ref, x.dtype)


@pytest.mark.special_i1e_backward
@needs_generic
def test_special_i1e_forward_only_override(monkeypatch):
    # A vendor override may implement only forward and rely on ATen autograd.
    original = flag_gems.special_i1e

    def special_i1e(x):
        with torch.no_grad():
            return original(x)

    x = torch.tensor([0.25, 0.75], device=flag_gems.device, requires_grad=True)
    ref = utils.to_reference(x.detach()).requires_grad_()
    native = torch.special.i1e(ref)
    expected = torch.autograd.grad(native.sum(), ref)[0]
    monkeypatch.setattr(flag_gems, "special_i1e", special_i1e)
    with _enable_special_i1e():
        assert "special_i1e" in flag_gems.current_work_registrar.get_all_keys()
        y = torch.special.i1e(x)
        assert type(y.grad_fn) is type(native.grad_fn)
        actual = torch.autograd.grad(y.sum(), x)[0]
        cpu = torch.tensor([0.5], requires_grad=True, device="cpu")
        assert torch.special.i1e(cpu).grad_fn is not None
    utils.gems_assert_close(actual, expected, x.dtype)


@pytest.mark.special_i1e_backward
@needs_generic
@utils._SKIP_FP64
def test_special_i1e_backward_fp64_near_zero():
    # At 1e-7 the fp32 cutoff gives 0.5, outside the fp64 test tolerance.
    ref = torch.tensor(
        [-0.01, -1e-7, 0.0, 1e-7, 0.01], dtype=torch.float64, requires_grad=True
    )
    x = ref.detach().to(flag_gems.device).requires_grad_()
    (expected,) = torch.autograd.grad(torch.special.i1e(ref).sum(), ref)
    (actual,) = torch.autograd.grad(flag_gems.special_i1e(x).sum(), x)
    utils.gems_assert_close(actual, expected, torch.float64, atol=1e-12)


@pytest.mark.special_i1e_backward
@needs_generic
@pytest.mark.skipif(
    not utils.fp64_is_supported or flag_gems.vendor_name != "nvidia",
    reason="The FP64 regression in #12932 requires NVIDIA double precision",
)
def test_special_i1e_backward_fp64():
    x = torch.tensor(
        [-100.0, -3.75, -0.25, 0.0, 0.75, 9.0, 65.0, 100.0],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    _check_backward(x, torch.ones_like(x))
