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
from torch.utils._python_dispatch import TorchDispatchMode

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.sin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sin(ref_inp)
    res_out = flag_gems.sin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.sin_(ref_inp)
    res_out = flag_gems.sin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


class _DispatchRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func._schema).split("(")[0])
        return func(*args, **(kwargs or {}))


@pytest.fixture
def sin_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def forbid_pointer(self):
        raise AssertionError("sin tracing must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    previous = flag_gems.current_work_registrar
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sin"])
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous


def _sin_input(shape, dtype, requires_grad=False):
    x = torch.randn(
        shape, device=flag_gems.device, dtype=dtype, requires_grad=requires_grad
    )
    # The reference runs in float64 on the CPU, where ATen answers the call.
    ref = x.detach().to("cpu", torch.float64).requires_grad_(requires_grad)
    return x, ref


def _reference_gradient(grad):
    return grad.detach().to("cpu", torch.float64)


INDUCTOR_BACKEND = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="Inductor CUDA regression"
)


@pytest.mark.sin
@pytest.mark.parametrize(
    "backend",
    ["eager", "aot_eager", pytest.param("inductor", marks=INDUCTOR_BACKEND)],
)
@pytest.mark.parametrize("dynamic", [True, False])
def test_sin_torch_compile(sin_registration, backend, dynamic):
    # The script of issue #13063.
    compiled = torch.compile(
        lambda x: x.sin(), backend=backend, dynamic=dynamic, fullgraph=True
    )
    try:
        for shape in [(3, 5), (5, 7)]:
            x, ref = _sin_input(shape, torch.float32)
            actual = compiled(x)
            utils.gems_assert_close(actual, torch.sin(ref), torch.float32)
    finally:
        torch._dynamo.reset()


@pytest.mark.sin
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin_torch_compile_training(sin_registration, backend, dtype):
    compiled = torch.compile(
        lambda x: torch.sin(x) * 2.0 + 3.0 * x,
        backend=backend,
        dynamic=True,
        fullgraph=True,
    )
    try:
        x, ref = _sin_input((5, 7), dtype, requires_grad=True)
        grad = torch.randn((5, 7), device=flag_gems.device, dtype=dtype)
        expected = torch.sin(ref) * 2.0 + 3.0 * ref
        actual = compiled(x)
        utils.gems_assert_close(actual, expected, dtype)
        expected_grad = torch.autograd.grad(expected, ref, _reference_gradient(grad))
        actual_grad = torch.autograd.grad(actual, x, grad)
        # cos(x), its product, 3 * grad and the sum are each rounded to the dtype,
        # and the sum can be as small as grad: six roundings of a 16-bit gradient.
        rtol = 3 * torch.finfo(dtype).eps if dtype != torch.float32 else None
        utils.gems_assert_close(actual_grad[0], expected_grad[0], dtype, rtol=rtol)
    finally:
        torch._dynamo.reset()


@pytest.mark.sin
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_sin_torch_compile_inference_mode(sin_registration, backend):
    compiled = torch.compile(
        lambda x: x.sin(), backend=backend, dynamic=True, fullgraph=True
    )
    try:
        with torch.inference_mode():
            x, ref = _sin_input((3, 5), torch.float32)
            actual = compiled(x)
            expected = torch.sin(ref)
            assert actual.is_inference()
        utils.gems_assert_close(actual, expected, torch.float32)
    finally:
        torch._dynamo.reset()


@pytest.mark.sin
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_sin_torch_compile_dispatches_gems_kernel(sin_registration, caplog, backend):
    compiled = torch.compile(
        lambda x: x.sin(), backend=backend, dynamic=True, fullgraph=True
    )
    try:
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sin)):
            for shape in [(3, 5), (5, 7)]:
                x, _ = _sin_input(shape, torch.float32)
                compiled(x)
        assert caplog.text.count(f"{utils.gems_log_prefix(flag_gems.sin)} SIN") >= 2
    finally:
        torch._dynamo.reset()


@pytest.mark.sin
@pytest.mark.parametrize("kind", ["fake", "functional_fake", "meta"])
@pytest.mark.parametrize("shape", [(), (0,), (3, 5)])
@pytest.mark.parametrize("direct", [False, True])
def test_sin_abstract_never_launches(
    sin_registration, monkeypatch, kind, shape, direct
):
    from contextlib import ExitStack
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    def forbid_launch(*args, **kwargs):
        raise AssertionError("abstract sin must not launch device code")

    monkeypatch.setattr(import_module("flag_gems.ops.sin"), "sin_func", forbid_launch)
    with ExitStack() as stack:
        if kind != "meta":
            stack.enter_context(FakeTensorMode())
        if kind == "functional_fake":
            stack.enter_context(FunctionalTensorMode())
        x = torch.empty(shape, device="meta" if kind == "meta" else flag_gems.device)
        if len(shape) == 2:
            x = x.t()
        if kind == "functional_fake":
            assert isinstance(x, FunctionalTensor)
        actual = flag_gems.sin(x) if direct else torch.sin(x)
        assert actual.shape == x.shape
        assert actual.stride() == x.stride()
        assert actual.dtype == x.dtype
        assert actual.device == x.device
        assert actual.is_meta if kind == "meta" else is_fake(actual)


@pytest.mark.sin
@pytest.mark.parametrize("direct", [False, True])
def test_sin_fake_backward_never_launches(sin_registration, monkeypatch, direct):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode

    def forbid_launch(*args, **kwargs):
        raise AssertionError("fake backward must not enter the real kernels")

    module = import_module("flag_gems.ops.sin")
    monkeypatch.setattr(module, "sin_func", forbid_launch)
    monkeypatch.setattr(module, "sin_backward", forbid_launch)
    monkeypatch.setattr(module, "_run", forbid_launch)
    with FakeTensorMode():
        x = torch.empty((3, 5), device=flag_gems.device, requires_grad=True)
        result = flag_gems.sin(x) if direct else torch.sin(x)
        grad = torch.autograd.grad(result, x, torch.ones_like(result))[0]
        assert grad.shape == x.shape
        assert grad.dtype == x.dtype
        assert grad.device == x.device


def _layout(shape, kind, dtype):
    if kind == "transposed":
        return torch.empty(shape[::-1], device=flag_gems.device, dtype=dtype).t()
    if kind == "strided":
        return torch.empty((*shape, 2), device=flag_gems.device, dtype=dtype)[..., 1]
    if kind == "expanded":
        return torch.empty((shape[0], 1), device=flag_gems.device, dtype=dtype).expand(
            shape
        )
    return torch.empty(shape, device=flag_gems.device, dtype=dtype)


@pytest.mark.sin
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "strided", "expanded"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_sin_meta_matches_kernel(sin_registration, layout, dtype):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # A traced graph relies on the abstract result for the layout of the real one.
    actual = torch.sin(_layout((5, 7), layout, dtype))
    with FakeTensorMode():
        traced = torch.sin(_layout((5, 7), layout, dtype))
    assert traced.shape == actual.shape
    assert traced.stride() == actual.stride()
    assert traced.dtype == actual.dtype


@pytest.mark.sin
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_sin_graph_ops_match_eager_gradients(sin_registration, dtype, strided):
    values = torch.linspace(
        -0.75, 0.75, 15, device=flag_gems.device, dtype=dtype
    ).reshape(3, 5)

    def input():
        if not strided:
            return values.clone().requires_grad_()
        storage = torch.empty((3, 5, 2), device=values.device, dtype=dtype)
        storage[..., 1] = values
        return storage[..., 1].requires_grad_()

    eager_x, graph_x = input(), input()
    # eager keeps the registered path; a compiled graph calls the opaque operator.
    eager = flag_gems.sin(eager_x)
    graph = torch.ops.flag_gems._sin_graph_v1.default(graph_x)
    utils.gems_assert_equal(graph, utils.to_reference(eager), equal_nan=True)
    grad = torch.full_like(eager, 0.7)
    for _ in range(3):
        (eager,) = torch.autograd.grad(eager, eager_x, grad, create_graph=True)
        (graph,) = torch.autograd.grad(graph, graph_x, grad, create_graph=True)
        utils.gems_assert_equal(graph, utils.to_reference(eager), equal_nan=True)


@pytest.mark.sin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sin_real_tensors_keep_triton(sin_registration, dtype):
    from importlib import import_module

    assert flag_gems.sin is import_module("flag_gems.ops.sin").sin
    x = torch.randn((7, 5), device=flag_gems.device, dtype=dtype).t().requires_grad_()
    grad = torch.randn((5, 7), device=flag_gems.device, dtype=dtype)
    recorder = _DispatchRecorder()
    with recorder:
        actual = torch.sin(x)
        assert type(actual.grad_fn).__name__ == "PointwiseBackwardFunctionBackward"
        actual_grad = torch.autograd.grad(actual, x, grad)[0]
    assert not [name for name in recorder.names if name.startswith("flag_gems::")]
    ref = x.detach().to("cpu", torch.float64).requires_grad_()
    expected = torch.sin(ref)
    utils.gems_assert_close(actual, expected, dtype)
    expected_grad = torch.autograd.grad(expected, ref, _reference_gradient(grad))[0]
    utils.gems_assert_close(actual_grad, expected_grad, dtype)
