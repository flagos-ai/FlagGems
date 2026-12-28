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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

METAX_SILU_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
METAX_SILU_GRID_BALANCE_SHAPES = (
    (1024, 131073),
    (64, 64, 40961),
    (1024, 262145),
    (64, 64, 81921),
    (1024, 393217),
    (64, 64, 131073),
)
METAX_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "metax", reason="MetaX override"
)


SILU_ASCEND_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
SILU_EDGE_CASES = ["tail", "non_contiguous", "empty", "special_values"]
ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend-only SiLU coverage"
)


def _make_silu_edge_input(case, dtype):
    if case == "tail":
        return torch.linspace(
            -8.0,
            8.0,
            4097,
            dtype=torch.float32,
            device=flag_gems.device,
        ).to(dtype)
    if case == "non_contiguous":
        return torch.randn((257, 259), dtype=dtype, device=flag_gems.device).transpose(
            0, 1
        )
    if case == "empty":
        return torch.empty((0, 17), dtype=dtype, device=flag_gems.device)
    if case == "special_values":
        return torch.tensor(
            [
                float("-inf"),
                -20.0,
                -1.0,
                -0.0,
                0.0,
                1.0,
                20.0,
                float("inf"),
                float("nan"),
            ],
            dtype=dtype,
            device=flag_gems.device,
        )
    raise AssertionError(f"unsupported SiLU edge case: {case}")


@pytest.mark.silu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_silu(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.silu(ref_inp)
    res_out = flag_gems.silu(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.silu
@pytest.mark.silu_
@ASCEND_ONLY
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("case", SILU_EDGE_CASES)
@pytest.mark.parametrize("dtype", SILU_ASCEND_DTYPES)
def test_silu_edge_cases(case, dtype, inplace):
    res_inp = _make_silu_edge_input(case, dtype)
    ref_inp = utils.to_reference(res_inp.clone(), True)
    original_stride = res_inp.stride()
    original_storage_ptr = res_inp.untyped_storage().data_ptr()
    native_out = None
    if case == "non_contiguous" and not inplace:
        native_out = torch.nn.functional.silu(res_inp)

    ref_out = torch.nn.functional.silu(ref_inp, inplace=inplace)
    if inplace:
        res_out = flag_gems.silu_(res_inp)
    else:
        res_out = flag_gems.silu(res_inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    if native_out is not None:
        assert res_out.layout == native_out.layout
        assert res_out.stride() == native_out.stride()
        assert res_out.is_contiguous() == native_out.is_contiguous()
    if inplace:
        assert res_out.untyped_storage().data_ptr() == original_storage_ptr
        assert res_out.stride() == original_stride


@pytest.mark.silu
@pytest.mark.silu_backward
@ASCEND_ONLY
@pytest.mark.parametrize("dtype", SILU_ASCEND_DTYPES)
def test_silu_forward_backward_edge(dtype):
    res_inp = torch.linspace(
        -4.0,
        4.0,
        4097,
        dtype=torch.float32,
        device=flag_gems.device,
    ).to(dtype)
    res_grad_out = torch.linspace(
        0.25,
        1.25,
        4097,
        dtype=torch.float32,
        device=flag_gems.device,
    ).to(dtype)
    ref_inp = utils.to_reference(res_inp, True)
    ref_grad_out = utils.to_reference(res_grad_out, True)

    ref_out = torch.nn.functional.silu(ref_inp)
    ref_grad = torch.ops.aten.silu_backward(ref_grad_out, ref_inp)
    res_out = flag_gems.silu(res_inp)
    res_grad = flag_gems.silu_backward(res_grad_out, res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.silu_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_silu_(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp.clone(), True)

    ref_out = torch.nn.functional.silu(ref_inp, inplace=True)
    res_out = flag_gems.silu_(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.silu_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_silu_backward(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_grad = torch.randn_like(res_inp)

    ref_inp = utils.to_reference(res_inp, True)
    ref_grad = utils.to_reference(res_grad, True)

    ref_in_grad = torch.ops.aten.silu_backward(ref_grad, ref_inp)
    res_in_grad = flag_gems.silu_backward(res_grad, res_inp)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.silu
@METAX_ONLY
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_forward_contract(dtype):
    inp = torch.randn((2, 19, 7), dtype=dtype, device=flag_gems.device)
    original = inp.clone()
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))

    actual = flag_gems.silu(inp)

    utils.gems_assert_close(actual, reference, dtype)
    assert actual.shape == inp.shape
    assert actual.dtype == inp.dtype
    torch.testing.assert_close(inp, original)


@pytest.mark.silu
@METAX_ONLY
@pytest.mark.parametrize("shape", METAX_SILU_GRID_BALANCE_SHAPES)
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_grid_balance_shapes(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))

    actual = flag_gems.silu(inp)

    utils.gems_assert_close(actual, reference, dtype)


@pytest.mark.silu
@METAX_ONLY
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_empty(dtype):
    inp = torch.empty((0, 19, 7), dtype=dtype, device=flag_gems.device)
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))

    actual = flag_gems.silu(inp)

    utils.gems_assert_close(actual, reference, dtype)
    assert actual.shape == inp.shape
    assert actual.dtype == inp.dtype


@pytest.mark.silu
@METAX_ONLY
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_special_values(dtype):
    inp = torch.tensor(
        [
            float("-inf"),
            -17.0,
            -0.0,
            0.0,
            17.0,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))

    actual = flag_gems.silu(inp)

    utils.gems_assert_close(actual, reference, dtype, equal_nan=True)


@pytest.mark.silu
@METAX_ONLY
def test_metax_silu_noncontiguous_uses_common_fallback(monkeypatch):
    module = importlib.import_module("_metax.ops.silu")
    real_generic_silu = module._generic_silu
    calls = []

    def tracked_generic_silu(inp):
        calls.append((inp.shape, inp.stride(), inp.dtype))
        return real_generic_silu(inp)

    monkeypatch.setattr(module, "_generic_silu", tracked_generic_silu)
    inp = torch.randn((19, 7), dtype=torch.float32, device=flag_gems.device).t()
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))

    actual = flag_gems.silu(inp)

    assert calls == [(inp.shape, inp.stride(), inp.dtype)]
    utils.gems_assert_close(actual, reference, inp.dtype)


@pytest.mark.silu
@METAX_ONLY
def test_metax_silu_public_path_record(tmp_path):
    record_path = tmp_path / "metax_silu.log"
    contiguous = torch.randn((2, 19, 7), dtype=torch.float32, device=flag_gems.device)
    noncontiguous = torch.randn(
        (19, 7), dtype=torch.float32, device=flag_gems.device
    ).t()

    flag_gems.setup_flaggems_logging(path=record_path, record=True)
    try:
        contiguous_out = flag_gems.silu(contiguous)
        noncontiguous_out = flag_gems.silu(noncontiguous)
    finally:
        flag_gems.teardown_flaggems_logging()

    assert contiguous_out.shape == contiguous.shape
    assert noncontiguous_out.shape == noncontiguous.shape
    assert record_path.exists()
    log_content = record_path.read_text()
    assert log_content.count("GEMS_METAX SILU") == 1
    assert log_content.count("GEMS SILU_FORWARD") == 1
    assert log_content.index("GEMS_METAX SILU") < log_content.index("GEMS SILU_FORWARD")


@pytest.mark.silu_
@METAX_ONLY
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_inplace_keeps_alias(dtype):
    inp = torch.randn((2, 19, 7), dtype=dtype, device=flag_gems.device)
    reference = torch.nn.functional.silu(utils.to_reference(inp, True))
    original_data_ptr = inp.data_ptr()

    actual = flag_gems.silu_(inp)

    assert actual.data_ptr() == original_data_ptr
    assert inp.data_ptr() == original_data_ptr
    utils.gems_assert_close(actual, reference, dtype)


@pytest.mark.silu_backward
@METAX_ONLY
@pytest.mark.parametrize("dtype", METAX_SILU_DTYPES)
def test_metax_silu_direct_backward_stays_common(dtype):
    inp = torch.randn((2, 19, 7), dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(inp)
    reference = torch.ops.aten.silu_backward(
        utils.to_reference(grad, True), utils.to_reference(inp, True)
    )

    actual = flag_gems.silu_backward(grad, inp)

    utils.gems_assert_close(actual, reference, dtype)


@pytest.mark.silu
@METAX_ONLY
def test_metax_silu_registrar_scope():
    common_module = importlib.import_module("flag_gems.ops.silu")

    assert flag_gems.silu.__module__ == "_metax.ops.silu"
    metax_module = importlib.import_module(flag_gems.silu.__module__)
    assert flag_gems.silu is metax_module.silu
    assert flag_gems.silu_ is common_module.silu_
    assert flag_gems.silu_backward is common_module.silu_backward


@pytest.mark.silu
@METAX_ONLY
@pytest.mark.parametrize(
    ("dtype", "numel"),
    (
        (torch.float16, (1 << 24) - 1),
        (torch.float16, 1 << 24),
        (torch.float16, (1 << 24) + 1),
        (torch.bfloat16, (1 << 24) - 1),
        (torch.bfloat16, 1 << 24),
        (torch.bfloat16, (1 << 24) + 1),
        (torch.float32, (1 << 24) - 1),
        (torch.float32, 1 << 24),
        (torch.float32, (1 << 24) + 1),
    ),
)
def test_metax_silu_supported_contiguous_uses_single_route(dtype, numel, monkeypatch):
    module = importlib.import_module("_metax.ops.silu")
    routes = []

    def tracked_forward(inp):
        routes.append("balanced")
        return inp

    def forbidden_large_route(_):
        pytest.fail("supported contiguous SiLU must not use a dtype/size tier")

    monkeypatch.setattr(module, "silu_forward", tracked_forward)
    if hasattr(module, "silu_forward_large"):
        monkeypatch.setattr(module, "silu_forward_large", forbidden_large_route)
    inp = torch.empty(numel, dtype=dtype, device=flag_gems.device)
    assert inp.is_contiguous()

    actual = flag_gems.silu(inp)

    assert actual is inp
    assert routes == ["balanced"]


@pytest.mark.silu
@METAX_ONLY
def test_metax_silu_large_noncontiguous_uses_generic_fallback(monkeypatch):
    module = importlib.import_module("_metax.ops.silu")
    routes = []

    def tracked_supported(inp):
        routes.append("balanced")
        return inp

    def tracked_generic(inp):
        routes.append("generic")
        return inp

    monkeypatch.setattr(module, "silu_forward", tracked_supported)
    monkeypatch.setattr(module, "_generic_silu", tracked_generic)
    inp = torch.empty(
        (2, (1 << 24) // 2),
        dtype=torch.float16,
        device=flag_gems.device,
    ).t()

    actual = flag_gems.silu(inp)

    assert actual is inp
    assert not inp.is_contiguous()
    assert inp.numel() == 1 << 24
    assert routes == ["generic"]


_MISSING_REGISTRAR = object()

GENERIC_SILU = pytest.mark.skipif(
    flag_gems.silu is not flag_gems.ops.silu,
    reason="requires the generic silu implementation",
)

INDUCTOR_BACKEND = pytest.param(
    "inductor",
    marks=pytest.mark.skipif(
        flag_gems.vendor_name != "nvidia",
        reason="Inductor integration regression is tested on NVIDIA",
    ),
)


@pytest.fixture
def silu_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def forbid_pointer(self):
        raise AssertionError("silu tracing must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    previous = getattr(flag_gems, "current_work_registrar", _MISSING_REGISTRAR)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["silu"])
        yield
    finally:
        lib._destroy()
        if previous is _MISSING_REGISTRAR:
            if hasattr(flag_gems, "current_work_registrar"):
                delattr(flag_gems, "current_work_registrar")
        else:
            flag_gems.current_work_registrar = previous


def _forbid_silu_launch(monkeypatch):
    module = importlib.import_module("flag_gems.ops.silu")

    def forbid_launch(*args, **kwargs):
        raise AssertionError("abstract silu must not launch device code")

    monkeypatch.setattr(module, "silu_forward", forbid_launch)
    monkeypatch.setattr(module, "_silu_pointwise_silu_backward", forbid_launch)


@pytest.mark.silu
@pytest.mark.silu_backward
@GENERIC_SILU
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
@pytest.mark.parametrize("mode", ["grad", "grad_requires_grad", "no_grad", "inference"])
def test_silu_fake_tensor_dispatch(silu_registration, monkeypatch, shape, mode, caplog):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake

    _forbid_silu_launch(monkeypatch)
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
            caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)),
        ):
            out = torch.nn.functional.silu(x)
            if requires_grad:
                (grad,) = torch.autograd.grad(out, x, torch.ones_like(out))
            if mode == "inference":
                # inference_mode bypasses the Autograd key, so also exercise
                # the direct wrapper that owns the tracing guard.
                direct_out = flag_gems.silu(x)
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
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@GENERIC_SILU
def test_silu_fake_dynamic_shape(silu_registration, monkeypatch, caplog):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    _forbid_silu_launch(monkeypatch)
    with FakeTensorMode():
        x = torch.empty((4, 8), device=flag_gems.device)
        torch._dynamo.mark_dynamic(x, 0)
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
            out = torch.nn.functional.silu(x)
    assert isinstance(out, FakeTensor)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@GENERIC_SILU
def test_silu_functional_fake_tensor(silu_registration, monkeypatch, caplog):
    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    _forbid_silu_launch(monkeypatch)
    with FakeTensorMode(), FunctionalTensorMode():
        x = torch.empty((4, 8), device=flag_gems.device)
        assert isinstance(x, FunctionalTensor)
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
            out = torch.nn.functional.silu(x)
    assert is_fake(out)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@GENERIC_SILU
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
def test_silu_meta_tensor(silu_registration, shape, caplog):
    x = torch.empty(shape, device="meta")
    aten_out = torch.nn.functional.silu(x)
    assert aten_out.is_meta
    assert aten_out.shape == x.shape
    assert aten_out.dtype == x.dtype
    assert aten_out.device == x.device
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
        direct_out = flag_gems.silu(x)
    assert direct_out.is_meta
    assert direct_out.shape == x.shape
    assert direct_out.dtype == x.dtype
    assert direct_out.device == x.device
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


def _track_silu_triton(monkeypatch):
    module = importlib.import_module("flag_gems.ops.silu")
    calls = {"forward": 0, "backward": 0}
    orig_forward = module.silu_forward
    orig_backward = module._silu_pointwise_silu_backward

    def tracked_forward(*args, **kwargs):
        calls["forward"] += 1
        return orig_forward(*args, **kwargs)

    def tracked_backward(*args, **kwargs):
        calls["backward"] += 1
        return orig_backward(*args, **kwargs)

    monkeypatch.setattr(module, "silu_forward", tracked_forward)
    monkeypatch.setattr(module, "_silu_pointwise_silu_backward", tracked_backward)
    return calls


@pytest.mark.silu
@pytest.mark.silu_backward
@GENERIC_SILU
@pytest.mark.parametrize("backend", ["eager", "aot_eager", INDUCTOR_BACKEND])
@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_silu_under_torch_compile(
    silu_registration, monkeypatch, backend, requires_grad, dynamic, caplog
):
    calls = _track_silu_triton(monkeypatch)
    inp = torch.randn(
        (4, 8),
        device=flag_gems.device,
        dtype=torch.float32,
        requires_grad=requires_grad,
    )
    ref_inp = inp.detach().cpu().requires_grad_(requires_grad)
    ref_out = torch.nn.functional.silu(ref_inp) * 2.0

    def fn(x):
        return torch.nn.functional.silu(x) * 2.0

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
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
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@GENERIC_SILU
@pytest.mark.parametrize("backend", ["eager", INDUCTOR_BACKEND])
@pytest.mark.parametrize("mode", ["no_grad", "inference"])
def test_silu_under_torch_compile_no_grad_modes(
    silu_registration, monkeypatch, backend, mode, caplog
):
    calls = _track_silu_triton(monkeypatch)
    inp = torch.randn((4, 8), device=flag_gems.device, dtype=torch.float32)
    ref_out = torch.nn.functional.silu(inp.detach().cpu())

    def fn(x):
        return torch.nn.functional.silu(x)

    grad_ctx = torch.no_grad() if mode == "no_grad" else torch.inference_mode()
    torch._dynamo.reset()
    try:
        with grad_ctx:
            compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=True)
            with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
                out = compiled(inp)
            utils.gems_assert_close(out, ref_out, inp.dtype)
    finally:
        torch._dynamo.reset()
    assert calls["forward"] > 0
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@pytest.mark.silu_backward
@GENERIC_SILU
@pytest.mark.parametrize("mode", ["grad", "grad_requires_grad", "no_grad", "inference"])
def test_silu_fake_tensor_noncontiguous(silu_registration, monkeypatch, mode, caplog):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake

    _forbid_silu_launch(monkeypatch)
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
            caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)),
        ):
            out = torch.nn.functional.silu(x)
            if requires_grad:
                grad_output = torch.ones(
                    out.shape, device=flag_gems.device, dtype=out.dtype
                )
                (grad,) = torch.autograd.grad(out, x, grad_output)
            if mode == "inference":
                # inference_mode bypasses the Autograd key, so also exercise
                # the direct wrapper that owns the tracing guard.
                direct_out = flag_gems.silu(x)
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
        assert grad.stride() == grad_output.stride()
    if mode == "inference":
        assert isinstance(direct_out, FakeTensor)
        assert direct_out.stride() == x.stride()
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text


@pytest.mark.silu
@pytest.mark.silu_backward
@GENERIC_SILU
@pytest.mark.parametrize("backend", ["eager", "aot_eager", INDUCTOR_BACKEND])
@pytest.mark.parametrize("dynamic", [False, True])
def test_silu_under_torch_compile_noncontiguous(
    silu_registration, monkeypatch, backend, dynamic, caplog
):
    calls = _track_silu_triton(monkeypatch)
    inp = torch.randn(
        (8, 4),
        device=flag_gems.device,
        dtype=torch.float32,
        requires_grad=True,
    ).t()
    assert not inp.is_contiguous()
    ref_inp = inp.detach().cpu().requires_grad_(True)
    ref_out = torch.nn.functional.silu(ref_inp) * 2.0

    def fn(x):
        return torch.nn.functional.silu(x) * 2.0

    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=True)
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.silu)):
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
    assert f"{utils.gems_log_prefix(flag_gems.silu)} SILU" in caplog.text
