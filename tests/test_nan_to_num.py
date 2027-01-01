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

import importlib
import inspect
from decimal import Decimal

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.nan_to_num
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("nan", [None, 0.0, 2.3])
@pytest.mark.parametrize("posinf", [None, 999.0])
@pytest.mark.parametrize("neginf", [None, -999.0])
def test_nan_to_num(shape, dtype, nan, posinf, neginf):
    base = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    base.view(-1)[0] = float("nan")
    if base.numel() > 1:
        base.view(-1)[1] = float("inf")
    if base.numel() > 2:
        base.view(-1)[2] = float("-inf")

    ref_input = utils.to_reference(base)
    ref_out = torch.nan_to_num(ref_input, nan=nan, posinf=posinf, neginf=neginf)

    res_out = flag_gems.nan_to_num(base, nan=nan, posinf=posinf, neginf=neginf)

    utils.gems_assert_equal(res_out, ref_out)


_HYGON_SHAPES = [(), (1,), (511,), (512,), (513,), (65536,), (65537,), (1048577,)]
_HYGON_REPLACEMENTS = [
    (None, None, None),
    (2.3, 999.0, -999.0),
    (-0.0, -0.0, 0.0),
    (float("inf"), -float("inf"), float("nan")),
    (torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max, 1),
    (2.0**-149, -(2.0**-149), -0.0),
]


def _hygon_nan_to_num_input(shape):
    # Initialize every bit, including NaN payloads, signed zeros, subnormals,
    # normal boundaries and maximum finite FP32 values.
    bits = [
        0x7FC00000,
        0xFFC00001,
        0x7F800000,
        0xFF800000,
        0,
        0x80000000,
        1,
        0x80000001,
        0x007FFFFF,
        0x807FFFFF,
        0x00800000,
        0x80800000,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x3F000000,
        0xBF000000,
    ]
    values = torch.tensor(
        [b if b < 2**31 else b - 2**32 for b in bits], dtype=torch.int32
    ).view(torch.float32)
    size = 1
    for extent in shape:
        size *= extent
    return (
        values.repeat((size + len(bits) - 1) // len(bits))[:size].clone().reshape(shape)
    )


def _assert_hygon_nan_to_num_bits(result, reference):
    result = result.cpu()
    utils.gems_assert_equal(result, reference, equal_nan=True)
    not_nan = ~torch.isnan(reference)
    utils.gems_assert_equal(
        result.view(torch.int32)[not_nan], reference.view(torch.int32)[not_nan]
    )
    zeros = reference == 0
    utils.gems_assert_equal(
        torch.signbit(result[zeros]), torch.signbit(reference[zeros])
    )


@pytest.mark.nan_to_num
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon launch and scalar coverage"
)
@pytest.mark.parametrize("shape", _HYGON_SHAPES)
@pytest.mark.parametrize("replacements", _HYGON_REPLACEMENTS)
def test_nan_to_num_hygon_special_values(shape, replacements):
    cpu_inp = _hygon_nan_to_num_input(shape)
    inp = cpu_inp.to(device=flag_gems.device)
    provider = inspect.getmodule(flag_gems.nan_to_num)
    assert provider._can_use_contiguous_path(inp)
    assert provider._normalize_replacements(*replacements) is not None
    result = flag_gems.nan_to_num(inp, *replacements)
    reference = torch.nan_to_num(cpu_inp, *replacements)
    _assert_hygon_nan_to_num_bits(result, reference)
    assert result.shape == inp.shape and result.dtype == inp.dtype
    assert result.device == inp.device and result.data_ptr() != inp.data_ptr()
    utils.gems_assert_equal(inp.cpu().view(torch.int32), cpu_inp.view(torch.int32))


@pytest.mark.nan_to_num
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon offset coverage")
def test_nan_to_num_hygon_storage_offset():
    cpu_base = _hygon_nan_to_num_input((514,))
    base = cpu_base.to(device=flag_gems.device)
    inp = base[1:513]
    provider = inspect.getmodule(flag_gems.nan_to_num)
    assert inp.storage_offset() == 1 and provider._can_use_contiguous_path(inp)
    result = flag_gems.nan_to_num(
        inp, nan=-0.0, posinf=-float("inf"), neginf=float("nan")
    )
    reference = torch.nan_to_num(
        cpu_base[1:513], nan=-0.0, posinf=-float("inf"), neginf=float("nan")
    )
    _assert_hygon_nan_to_num_bits(result, reference)
    utils.gems_assert_equal(base.cpu().view(torch.int32), cpu_base.view(torch.int32))


@pytest.mark.nan_to_num
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon tensor fallback coverage"
)
@pytest.mark.parametrize(
    "kind", ["transpose", "slice", "fp16", "bf16", "empty", "requires_grad"]
)
def test_nan_to_num_hygon_fallback(kind, monkeypatch):
    cpu_inp = _hygon_nan_to_num_input((6, 8))
    inp = cpu_inp.to(device=flag_gems.device)
    if kind == "transpose":
        inp, cpu_inp = inp.T, cpu_inp.T
    elif kind == "slice":
        inp, cpu_inp = inp[:, ::2], cpu_inp[:, ::2]
    elif kind in ("fp16", "bf16"):
        dtype = torch.float16 if kind == "fp16" else torch.bfloat16
        inp, cpu_inp = inp.to(dtype=dtype), cpu_inp.to(dtype=dtype)
    elif kind == "empty":
        inp, cpu_inp = inp[:0], cpu_inp[:0]
    else:
        inp.requires_grad_(True)
    provider = inspect.getmodule(flag_gems.nan_to_num)
    assert not provider._can_use_contiguous_path(inp)
    generic = provider._generic_nan_to_num
    calls = []

    def delegate(A, **kwargs):
        calls.append((A, kwargs))
        return generic(A, **kwargs)

    monkeypatch.setattr(provider, "_generic_nan_to_num", delegate)
    result = flag_gems.nan_to_num(inp, nan=-0.0, posinf=123.0, neginf=-321.0)
    assert len(calls) == 1 and calls[0][0] is inp
    assert calls[0][1] == {"nan": -0.0, "posinf": 123.0, "neginf": -321.0}
    reference = torch.nan_to_num(cpu_inp, nan=-0.0, posinf=123.0, neginf=-321.0)
    utils.gems_assert_equal(result.cpu(), reference, equal_nan=True)
    utils.gems_assert_equal(inp.cpu(), cpu_inp, equal_nan=True)


@pytest.mark.nan_to_num
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon scalar guard coverage"
)
@pytest.mark.parametrize("name", ["nan", "posinf", "neginf"])
@pytest.mark.parametrize("value", [True, Decimal("1.25"), 1.0e39, -1.0e39, 10**1000])
def test_nan_to_num_hygon_scalar_delegates(name, value, monkeypatch):
    provider = inspect.getmodule(flag_gems.nan_to_num)
    inp = torch.ones((512,), dtype=torch.float32, device=flag_gems.device)
    kwargs = {"nan": None, "posinf": None, "neginf": None}
    kwargs[name] = value
    calls = []

    def delegate(A, **received):
        calls.append((A, received))
        return torch.empty_like(A)

    monkeypatch.setattr(provider, "_generic_nan_to_num", delegate)
    assert provider._normalize_replacements(**kwargs) is None
    flag_gems.nan_to_num(inp, **kwargs)
    assert len(calls) == 1 and calls[0][0] is inp
    assert calls[0][1][name] is value


@pytest.mark.nan_to_num
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon AD and view guards")
@pytest.mark.parametrize("kind", ["negative_view", "forward_ad"])
def test_nan_to_num_hygon_metadata_delegates(kind, monkeypatch):
    provider = inspect.getmodule(flag_gems.nan_to_num)
    primal = torch.ones((512,), dtype=torch.float32, device=flag_gems.device)
    calls = []

    def delegate(A, **kwargs):
        calls.append(A)
        return torch.empty_like(A)

    monkeypatch.setattr(provider, "_generic_nan_to_num", delegate)
    with torch.autograd.forward_ad.dual_level():
        inp = (
            torch._neg_view(primal)
            if kind == "negative_view"
            else torch.autograd.forward_ad.make_dual(primal, torch.ones_like(primal))
        )
        assert not provider._can_use_contiguous_path(inp)
        flag_gems.nan_to_num(inp)
        assert len(calls) == 1 and calls[0] is inp


_MISSING_REGISTRAR = object()

GENERIC_NAN_TO_NUM = pytest.mark.skipif(
    flag_gems.nan_to_num is not flag_gems.ops.nan_to_num,
    reason="requires the generic nan_to_num implementation",
)

INDUCTOR_BACKEND = pytest.param(
    "inductor",
    marks=pytest.mark.skipif(
        flag_gems.vendor_name != "nvidia",
        reason="Inductor integration regression is tested on NVIDIA",
    ),
)


@pytest.fixture
def nan_to_num_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def forbid_pointer(self):
        raise AssertionError("nan_to_num tracing must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    previous = getattr(flag_gems, "current_work_registrar", _MISSING_REGISTRAR)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["nan_to_num"])
        yield
    finally:
        lib._destroy()
        if previous is _MISSING_REGISTRAR:
            if hasattr(flag_gems, "current_work_registrar"):
                delattr(flag_gems, "current_work_registrar")
        else:
            flag_gems.current_work_registrar = previous


def _forbid_nan_to_num_launch(monkeypatch):
    module = importlib.import_module("flag_gems.ops.nan_to_num")

    def forbid_launch(*args, **kwargs):
        raise AssertionError("abstract nan_to_num must not launch device code")

    monkeypatch.setattr(module, "nan_to_num_func", forbid_launch)
    monkeypatch.setattr(module, "nan_to_num_backward_kernel", forbid_launch)
    monkeypatch.setattr(module, "_nan_to_num_dense_backward", forbid_launch)


def _track_nan_to_num_triton(monkeypatch):
    module = importlib.import_module("flag_gems.ops.nan_to_num")
    calls = {"forward": 0, "backward": 0}
    orig_forward = module.nan_to_num_func
    orig_backward = module._nan_to_num_backward_impl

    def tracked_forward(*args, **kwargs):
        calls["forward"] += 1
        return orig_forward(*args, **kwargs)

    def tracked_backward(*args, **kwargs):
        calls["backward"] += 1
        return orig_backward(*args, **kwargs)

    monkeypatch.setattr(module, "nan_to_num_func", tracked_forward)
    monkeypatch.setattr(module, "_nan_to_num_backward_impl", tracked_backward)
    return calls


@pytest.mark.nan_to_num
@pytest.mark.nan_to_num_backward
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
@pytest.mark.parametrize("mode", ["grad", "grad_requires_grad", "no_grad", "inference"])
@pytest.mark.parametrize("replacements", [(None, None, None), (2.3, 999.0, -999.0)])
def test_nan_to_num_fake_tensor_dispatch(
    nan_to_num_registration, monkeypatch, shape, mode, replacements, caplog
):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake

    _forbid_nan_to_num_launch(monkeypatch)
    nan, posinf, neginf = replacements
    requires_grad = mode == "grad_requires_grad"
    if mode == "no_grad":
        grad_ctx = torch.no_grad()
    elif mode == "inference":
        grad_ctx = torch.inference_mode()
    else:
        grad_ctx = torch.enable_grad()
    with FakeTensorMode() as fake_mode:
        x = fake_mode.from_tensor(
            torch.empty(shape, device=flag_gems.device, requires_grad=requires_grad)
        )
        with (
            grad_ctx,
            caplog.at_level(
                "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
            ),
        ):
            out = torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)
            if requires_grad:
                (grad,) = torch.autograd.grad(out, x, torch.ones_like(out))
            if mode == "inference":
                direct_out = flag_gems.nan_to_num(
                    x, nan=nan, posinf=posinf, neginf=neginf
                )
    assert isinstance(out, FakeTensor)
    assert is_fake(out)
    assert out.shape == x.shape
    assert out.stride() == x.stride()
    assert out.dtype == x.dtype
    assert out.device == x.device
    if requires_grad:
        assert is_fake(grad)
        assert grad.shape == x.shape
        assert grad.dtype == x.dtype
        assert grad.device == x.device
    if mode == "inference":
        assert isinstance(direct_out, FakeTensor)
        assert direct_out.shape == x.shape
        assert direct_out.dtype == x.dtype
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("replacements", [(None, None, None), (2.0, 100.0, -100.0)])
def test_nan_to_num_fake_tensor_integer_dtypes(
    nan_to_num_registration, monkeypatch, dtype, replacements, caplog
):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    _forbid_nan_to_num_launch(monkeypatch)
    nan, posinf, neginf = replacements
    with FakeTensorMode():
        x = torch.empty((4, 8), device=flag_gems.device, dtype=dtype)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)
    assert isinstance(out, FakeTensor)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@GENERIC_NAN_TO_NUM
def test_nan_to_num_fake_dynamic_shape(nan_to_num_registration, monkeypatch, caplog):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    _forbid_nan_to_num_launch(monkeypatch)
    with FakeTensorMode():
        x = torch.empty((4, 8), device=flag_gems.device)
        torch._dynamo.mark_dynamic(x, 0)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = torch.nan_to_num(x)
    assert isinstance(out, FakeTensor)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@GENERIC_NAN_TO_NUM
def test_nan_to_num_functional_fake_tensor(
    nan_to_num_registration, monkeypatch, caplog
):
    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    _forbid_nan_to_num_launch(monkeypatch)
    with FakeTensorMode(), FunctionalTensorMode():
        x = torch.empty((4, 8), device=flag_gems.device)
        assert isinstance(x, FunctionalTensor)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = torch.nan_to_num(x)
    assert is_fake(out)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_nan_to_num_meta_tensor(nan_to_num_registration, shape, dtype, caplog):
    x = torch.empty(shape, device="meta", dtype=dtype)
    aten_out = torch.nan_to_num(x)
    assert aten_out.is_meta
    assert aten_out.shape == x.shape
    assert aten_out.dtype == x.dtype
    assert aten_out.device == x.device
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)):
        direct_out = flag_gems.nan_to_num(x)
    assert direct_out.is_meta
    assert direct_out.shape == x.shape
    assert direct_out.dtype == x.dtype
    assert direct_out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@pytest.mark.nan_to_num_backward
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("mode", ["grad", "grad_requires_grad", "no_grad", "inference"])
def test_nan_to_num_fake_tensor_noncontiguous(
    nan_to_num_registration, monkeypatch, mode, caplog
):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake

    _forbid_nan_to_num_launch(monkeypatch)
    requires_grad = mode == "grad_requires_grad"
    if mode == "no_grad":
        grad_ctx = torch.no_grad()
    elif mode == "inference":
        grad_ctx = torch.inference_mode()
    else:
        grad_ctx = torch.enable_grad()
    with FakeTensorMode():
        x = torch.empty(
            (5, 3), device=flag_gems.device, requires_grad=requires_grad
        ).t()
        assert not x.is_contiguous()
        with (
            grad_ctx,
            caplog.at_level(
                "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
            ),
        ):
            out = torch.nan_to_num(x)
            if requires_grad:
                grad_output = torch.ones(
                    out.shape, device=flag_gems.device, dtype=out.dtype
                )
                (grad,) = torch.autograd.grad(out, x, grad_output)
            if mode == "inference":
                direct_out = flag_gems.nan_to_num(x)
    assert isinstance(out, FakeTensor)
    assert is_fake(out)
    assert out.shape == x.shape
    assert out.stride() == x.stride()
    assert out.dtype == x.dtype
    assert out.device == x.device
    if requires_grad:
        assert is_fake(grad)
        assert grad.shape == x.shape
        assert grad.dtype == x.dtype
        assert grad.device == x.device
    if mode == "inference":
        assert isinstance(direct_out, FakeTensor)
        assert direct_out.stride() == x.stride()
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@pytest.mark.nan_to_num_backward
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("backend", ["eager", "aot_eager", INDUCTOR_BACKEND])
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("replacements", [(None, None, None), (2.3, 999.0, -999.0)])
def test_nan_to_num_under_torch_compile(
    nan_to_num_registration,
    monkeypatch,
    backend,
    requires_grad,
    dynamic,
    replacements,
    caplog,
):
    calls = _track_nan_to_num_triton(monkeypatch)
    nan, posinf, neginf = replacements
    inp = torch.randn((4, 8), device=flag_gems.device, dtype=torch.float32)
    inp.view(-1)[0] = float("nan")
    inp.view(-1)[1] = float("inf")
    inp.view(-1)[2] = float("-inf")
    if requires_grad:
        inp.requires_grad_(True)
    ref_inp = inp.detach().cpu().requires_grad_(requires_grad)
    ref_out = torch.nan_to_num(ref_inp, nan=nan, posinf=posinf, neginf=neginf) * 2.0

    def fn(x):
        return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf) * 2.0

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = compiled(inp)
            utils.gems_assert_close(out, ref_out, inp.dtype)
            if requires_grad:
                (ref_grad,) = torch.autograd.grad(
                    ref_out, ref_inp, torch.ones_like(ref_out)
                )
                (grad,) = torch.autograd.grad(out, inp, torch.ones_like(out))
                utils.gems_assert_close(grad, ref_grad, inp.dtype)
    finally:
        torch._dynamo.reset()
    assert calls["forward"] > 0
    if requires_grad:
        assert calls["backward"] > 0
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@pytest.mark.nan_to_num_backward
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("backend", ["eager", "aot_eager", INDUCTOR_BACKEND])
@pytest.mark.parametrize("dynamic", [False, True])
def test_nan_to_num_under_torch_compile_noncontiguous(
    nan_to_num_registration, monkeypatch, backend, dynamic, caplog
):
    calls = _track_nan_to_num_triton(monkeypatch)
    inp = torch.randn(
        (8, 4),
        device=flag_gems.device,
        dtype=torch.float32,
        requires_grad=True,
    ).t()
    assert not inp.is_contiguous()
    ref_inp = inp.detach().cpu().requires_grad_(True)
    ref_out = torch.nan_to_num(ref_inp) * 2.0

    def fn(x):
        return torch.nan_to_num(x) * 2.0

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = compiled(inp)
            utils.gems_assert_close(out, ref_out, inp.dtype)
            (ref_grad,) = torch.autograd.grad(
                ref_out, ref_inp, torch.ones_like(ref_out)
            )
            grad_output = torch.ones(
                out.shape, device=flag_gems.device, dtype=inp.dtype
            )
            (grad,) = torch.autograd.grad(out, inp, grad_output)
            utils.gems_assert_close(grad, ref_grad, inp.dtype)
    finally:
        torch._dynamo.reset()
    assert calls["forward"] > 0
    assert calls["backward"] > 0
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@GENERIC_NAN_TO_NUM
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_nan_to_num_under_torch_compile_integer_dtype(
    nan_to_num_registration, monkeypatch, dtype, caplog
):
    calls = _track_nan_to_num_triton(monkeypatch)
    inp = torch.arange(-4, 12, device=flag_gems.device, dtype=dtype).reshape(4, 4)
    ref_out = torch.nan_to_num(inp.cpu(), nan=2.0, posinf=10.0, neginf=-10.0)

    def fn(x):
        return torch.nan_to_num(x, nan=2.0, posinf=10.0, neginf=-10.0)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            out = compiled(inp)
            utils.gems_assert_equal(out, ref_out)
    finally:
        torch._dynamo.reset()
    assert calls["forward"] > 0
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text


@pytest.mark.nan_to_num
@pytest.mark.nan_to_num_backward
@GENERIC_NAN_TO_NUM
@pytest.mark.skipif(
    not utils.complex_is_supported,
    reason="Complex allocation is not supported on this backend",
)
def test_nan_to_num_fake_tensor_complex_autograd_rejected(
    nan_to_num_registration, monkeypatch, caplog
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _forbid_nan_to_num_launch(monkeypatch)
    with FakeTensorMode():
        x = torch.empty(
            (3,), dtype=torch.complex64, device=flag_gems.device, requires_grad=True
        )
        with caplog.at_level(
            "DEBUG", logger=utils.gems_log_logger(flag_gems.nan_to_num)
        ):
            with pytest.raises(
                RuntimeError, match="does not support automatic differentiation"
            ):
                torch.nan_to_num(x)
    assert f"{utils.gems_log_prefix(flag_gems.nan_to_num)} NAN_TO_NUM" in caplog.text
