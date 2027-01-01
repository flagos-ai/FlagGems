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


def _pow_reference(base, exponent, *, inplace=False):
    """Exact pow reference at the widest precision available.

    Ascend has no fp64 datapath, so ``to_reference(upcast=True)`` falls back to
    fp32 and the native NPU pow deviates up to ~2.5e-6 from the exact result,
    already past the fp32 tolerance (1.3e-6).  Evaluate the reference in fp64
    on CPU there, matching the ``--ref cpu`` lane and fp64-capable backends.
    """
    if flag_gems.vendor_name == "ascend":
        base = base.cpu().to(torch.float64) if isinstance(base, torch.Tensor) else base
        exponent = (
            exponent.cpu().to(torch.float64)
            if isinstance(exponent, torch.Tensor)
            else exponent
        )
        return torch.pow(base, exponent)
    if inplace:
        base = base.clone()
    ref_base = (
        utils.to_reference(base, True) if isinstance(base, torch.Tensor) else base
    )
    ref_exp = (
        utils.to_reference(exponent, True)
        if isinstance(exponent, torch.Tensor)
        else exponent
    )
    if inplace:
        return ref_base.pow_(ref_exp)
    return torch.pow(ref_base, ref_exp)


@pytest.mark.pow
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_tensor(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")

    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Issue #2841
    # Issue #2842
    if flag_gems.vendor_name == "kunlunxin":
        inp1 = inp1.uniform_(-1, 1)
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_tensor_tensor(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_
@pytest.mark.pow_tensor_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_tensor_(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        inp1 = inp1.uniform_(-1, 1)
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2, inplace=True)
    res_out = flag_gems.pow_tensor_tensor_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_tensor_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "scalar",
    utils.SCALARS
    + ([1, 2, 3, 4, 5, 8] if flag_gems.vendor_name == "cambricon" else []),
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_scalar(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar

    if flag_gems.vendor_name == "kunlunxin":
        if scalar == -0.999:
            inp1 = inp1.uniform_(-1, 1)
        elif scalar == -111.999 and dtype == torch.float16:
            inp1 = inp1.uniform_(-1, 1)
        else:
            inp1 = inp1.uniform_(-0.1, 0.1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_tensor_scalar(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_tensor_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_scalar_(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar

    if flag_gems.vendor_name == "kunlunxin":
        if scalar == -0.999:
            inp1 = inp1.uniform_(-1, 1)
        elif scalar == -111.999 and dtype == torch.float16:
            inp1 = inp1.uniform_(-1, 1)
        else:
            inp1 = inp1.uniform_(-0.1, 0.1)

    ref_out = _pow_reference(inp1, inp2, inplace=True)
    res_out = flag_gems.pow_tensor_scalar_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_scalar(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_scalar(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


_POW_OVERLOADS = ("Scalar", "Tensor_Scalar", "Tensor_Tensor")
_POW_FUNCTIONS = {
    "Scalar": lambda x: torch.pow(2.0, x),
    "Tensor_Scalar": lambda x: torch.pow(x, 2.0),
    "Tensor_Tensor": lambda x, e: torch.pow(x, e),
}
_POW_ENTRIES = {
    "Scalar": "pow_scalar",
    "Tensor_Scalar": "pow_tensor_scalar",
    "Tensor_Tensor": "pow_tensor_tensor",
}
_POW_GRAPH_OPERATORS = {
    "Scalar": "_pow_scalar_graph_v1",
    "Tensor_Scalar": "_pow_tensor_scalar_graph_v1",
    "Tensor_Tensor": "_pow_tensor_tensor_graph_v1",
}
_POW_EAGER_BACKWARD = {
    "Scalar": "_PowScalarTensorBackward",
    "Tensor_Scalar": "_PowTensorScalarBackward",
    "Tensor_Tensor": "_PowTensorTensorBackward",
}


class _DispatchRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func._schema).split("(")[0])
        return func(*args, **(kwargs or {}))


@pytest.fixture
def pow_registration(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor

    def forbid_pointer(self):
        raise AssertionError("pow tracing must not access FakeTensor.data_ptr()")

    monkeypatch.setattr(FakeTensor, "data_ptr", forbid_pointer)
    previous = flag_gems.current_work_registrar
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=list(_POW_ENTRIES.values()))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous


INDUCTOR_BACKEND = pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="Inductor CUDA regression"
)

# 64 bases share one exponent, so the exponent gradient sums 64 rounded products.
_GRADIENT_SHAPE = (64, 7)


def _reference(tensor, requires_grad=False):
    # The reference runs in float64 on the CPU, where ATen answers the call.
    return tensor.detach().to("cpu", torch.float64).requires_grad_(requires_grad)


def _pow_inputs(overload, dtype, needs=(), shape=(5, 7)):
    """Arguments of one pow overload and their float64 CPU counterparts. Bases
    stay above 1 so powers are finite and log(x) does not cancel across reduced
    bfloat16 sums; ``needs`` lists the tensor arguments that require a gradient
    (0 is the base, 1 the exponent)."""
    x = torch.rand(shape, device=flag_gems.device, dtype=dtype) + 1.1
    e = torch.rand((shape[-1],), device=flag_gems.device, dtype=dtype) + 0.5
    x.requires_grad_(0 in needs)
    e.requires_grad_(1 in needs)
    if overload == "Scalar":
        return (2.0, x), (2.0, _reference(x, x.requires_grad))
    if overload == "Tensor_Scalar":
        return (x, 2.0), (_reference(x, x.requires_grad), 2.0)
    return (x, e), (_reference(x, x.requires_grad), _reference(e, e.requires_grad))


def _tensor_args(args):
    return tuple(a for a in args if isinstance(a, torch.Tensor))


def _live(args):
    return [a for a in args if isinstance(a, torch.Tensor) and a.requires_grad]


def _tensor_shape(args):
    return next(a.shape for a in args if isinstance(a, torch.Tensor))


def _check_training(actual, args, refs, grad):
    expected = torch.pow(*refs)
    utils.gems_assert_close(actual, expected, actual.dtype, equal_nan=True)
    live = _live(args)
    expected_grads = torch.autograd.grad(
        expected, _live(refs), grad.detach().to("cpu", torch.float64)
    )
    actual_grads = torch.autograd.grad(actual, live, grad)
    for got, want, arg in zip(actual_grads, expected_grads, live):
        # A float16 or bfloat16 gradient that is summed over a broadcast operand
        # carries one rounding of the tensor dtype per summed element.
        summed = actual.numel() // arg.numel()
        reduce_dim = summed if actual.dtype in (torch.float16, torch.bfloat16) else 1
        # ATen and these kernels round each factor of the derivative to the tensor
        # dtype, the log of the base included on the NPU. 1e-3 is below three
        # float16 roundings; 2e-3 covers four.
        rtol = (
            2 * torch.finfo(torch.float16).eps
            if actual.dtype == torch.float16
            else None
        )
        utils.gems_assert_close(
            got, want, actual.dtype, equal_nan=True, reduce_dim=reduce_dim, rtol=rtol
        )


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize(
    "backend",
    ["eager", "aot_eager", pytest.param("inductor", marks=INDUCTOR_BACKEND)],
)
@pytest.mark.parametrize("dynamic", [True, False])
def test_pow_torch_compile(pow_registration, overload, backend, dynamic):
    # The script of issue #13063 is the Scalar overload: torch.pow(2.0, x).
    compiled = torch.compile(
        _POW_FUNCTIONS[overload], backend=backend, dynamic=dynamic, fullgraph=True
    )
    try:
        for shape in [(3, 5), (5, 7)]:
            args, refs = _pow_inputs(overload, torch.float32, shape=shape)
            actual = compiled(*_tensor_args(args))
            utils.gems_assert_close(
                actual, torch.pow(*refs), torch.float32, equal_nan=True
            )
    finally:
        torch._dynamo.reset()


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_torch_compile_training(pow_registration, overload, backend, dtype):
    needs = {"Scalar": (0,), "Tensor_Scalar": (0,), "Tensor_Tensor": (0, 1)}[overload]
    compiled = torch.compile(
        _POW_FUNCTIONS[overload], backend=backend, dynamic=True, fullgraph=True
    )
    try:
        args, refs = _pow_inputs(overload, dtype, needs, shape=_GRADIENT_SHAPE)
        grad = (
            torch.rand(_tensor_shape(args), device=flag_gems.device, dtype=dtype) + 0.5
        )
        _check_training(compiled(*_tensor_args(args)), args, refs, grad)
    finally:
        torch._dynamo.reset()


@pytest.mark.pow
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("needs", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_pow_torch_compile_tensor_tensor_frozen_operand(
    pow_registration, needs, backend
):
    # A frozen operand gets no gradient and, under tracing, no backward operator.
    compiled = torch.compile(
        _POW_FUNCTIONS["Tensor_Tensor"], backend=backend, dynamic=True, fullgraph=True
    )
    try:
        args, refs = _pow_inputs("Tensor_Tensor", torch.float32, needs)
        grad = torch.rand((5, 7), device=flag_gems.device) + 0.5
        actual = compiled(*args)
        recorder = _DispatchRecorder()
        with recorder:
            _check_training(actual, args, refs, grad)
    finally:
        torch._dynamo.reset()
    parts = ("base", "exponent")
    recorded = sorted(name for name in recorder.names if name.startswith("flag_gems::"))
    if backend == "aot_eager":
        assert recorded == sorted(
            f"flag_gems::_pow_tensor_tensor_{parts[i]}_backward_graph_v1" for i in needs
        )
    else:
        # Dynamo's eager backend runs runtime ops outside tracing, so eager autograd handles backward.
        assert recorded == []
        assert type(actual.grad_fn).__name__ == _POW_EAGER_BACKWARD["Tensor_Tensor"]


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_pow_torch_compile_inference_mode(pow_registration, backend):
    compiled = torch.compile(
        _POW_FUNCTIONS["Scalar"], backend=backend, dynamic=True, fullgraph=True
    )
    try:
        with torch.inference_mode():
            args, refs = _pow_inputs("Scalar", torch.float32)
            actual = compiled(*_tensor_args(args))
            expected = torch.pow(*refs)
            assert actual.is_inference()
        utils.gems_assert_close(actual, expected, torch.float32, equal_nan=True)
    finally:
        torch._dynamo.reset()


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_pow_torch_compile_dispatches_gems_kernel(pow_registration, caplog, backend):
    fn = flag_gems.pow_scalar
    compiled = torch.compile(
        _POW_FUNCTIONS["Scalar"], backend=backend, dynamic=True, fullgraph=True
    )
    try:
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(fn)):
            for shape in [(3, 5), (5, 7)]:
                args, _ = _pow_inputs("Scalar", torch.float32, shape=shape)
                compiled(*_tensor_args(args))
        assert caplog.text.count(f"{utils.gems_log_prefix(fn)} POW_SCALAR") >= 2
    finally:
        torch._dynamo.reset()


def _forbid_launch(monkeypatch):
    from importlib import import_module

    class _ForbidCall:
        def __init__(self, target):
            self._target = target

        def __getattr__(self, item):
            return getattr(self._target, item)

        def __call__(self, *args, **kwargs):
            raise AssertionError("abstract pow must not launch device code")

    module = import_module("flag_gems.ops.pow")
    for name in (
        "pow_func",
        "pow_func_tensor_scalar",
        "pow_func_scalar_tensor",
        "tensor_tensor_gradient",
        "tensor_tensor_base_gradient",
        "tensor_tensor_exponent_gradient",
        "tensor_scalar_gradient",
        "scalar_tensor_gradient",
        "sum_to_shape",
    ):
        monkeypatch.setattr(module, name, _ForbidCall(getattr(module, name)))


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize("kind", ["fake", "functional_fake", "meta"])
@pytest.mark.parametrize("direct", [False, True])
def test_pow_abstract_never_launches(
    pow_registration, monkeypatch, overload, kind, direct
):
    from contextlib import ExitStack
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    from torch._subclasses.functional_tensor import (
        FunctionalTensor,
        FunctionalTensorMode,
    )

    _forbid_launch(monkeypatch)
    entry = getattr(import_module("flag_gems.ops.pow"), _POW_ENTRIES[overload])
    with ExitStack() as stack:
        if kind != "meta":
            stack.enter_context(FakeTensorMode())
        if kind == "functional_fake":
            stack.enter_context(FunctionalTensorMode())
        device = "meta" if kind == "meta" else flag_gems.device
        x = torch.empty((5, 3), device=device).t()
        e = torch.empty((5,), device=device)
        if kind == "functional_fake":
            assert isinstance(x, FunctionalTensor)
        args = {"Scalar": (2.0, x), "Tensor_Scalar": (x, 2.0), "Tensor_Tensor": (x, e)}[
            overload
        ]
        actual = entry(*args) if direct else torch.pow(*args)
        # One operand decides the layout; with two, it is the one with the full shape.
        like = x
        assert actual.shape == like.shape
        assert actual.stride() == like.stride()
        assert actual.dtype == like.dtype
        assert actual.device == like.device
        assert actual.is_meta if kind == "meta" else is_fake(actual)


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize("direct", [False, True])
def test_pow_fake_backward_never_launches(
    pow_registration, monkeypatch, overload, direct
):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode

    _forbid_launch(monkeypatch)
    entry = getattr(import_module("flag_gems.ops.pow"), _POW_ENTRIES[overload])
    shapes = {
        "Scalar": [(3, 5), None],
        "Tensor_Scalar": [(3, 5), None],
        "Tensor_Tensor": [(3, 5), (5,)],
    }[overload]
    with FakeTensorMode():
        x = torch.empty((3, 5), device=flag_gems.device, requires_grad=True)
        e = torch.empty((5,), device=flag_gems.device, requires_grad=True)
        args = {"Scalar": (2.0, x), "Tensor_Scalar": (x, 2.0), "Tensor_Tensor": (x, e)}[
            overload
        ]
        result = entry(*args) if direct else torch.pow(*args)
        grads = torch.autograd.grad(
            result, [x, e], torch.ones_like(result), allow_unused=True
        )
    assert [None if g is None else tuple(g.shape) for g in grads] == shapes


def _layout(shape, kind):
    if kind == "transposed":
        return torch.empty(shape[::-1], device=flag_gems.device).t()
    if kind == "strided":
        return torch.empty((*shape, 2), device=flag_gems.device)[..., 1]
    if kind == "expanded":
        return torch.empty((shape[0], 1), device=flag_gems.device).expand(shape)
    return torch.empty(shape, device=flag_gems.device)


def _layout_arguments(overload, layout):
    # ``column`` keeps the base at shape (5, 1) against the exponent (7,).
    if overload == "Scalar":
        return 2.0, _layout((7,), layout)
    x = _layout((5, 1) if layout == "column" else (5, 7), layout)
    if overload == "Tensor_Scalar":
        return x, 2.0
    return x, torch.empty((7,), device=flag_gems.device)


_META_LAYOUTS = ("contiguous", "strided", "transposed", "expanded", "column")
_META_CASES = [
    (overload, layout)
    for overload in _POW_OVERLOADS
    for layout in _META_LAYOUTS
    if overload != "Scalar" or layout in ("contiguous", "strided")
]


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload, layout", _META_CASES)
def test_pow_meta_matches_kernel(pow_registration, overload, layout):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # A traced graph relies on the abstract result for the layout of the real one.
    actual = torch.pow(*_layout_arguments(overload, layout))
    with FakeTensorMode():
        traced = torch.pow(*_layout_arguments(overload, layout))
    assert traced.shape == actual.shape
    assert traced.stride() == actual.stride()
    assert traced.dtype == actual.dtype


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend output layout")
def test_pow_transposed_output_values(pow_registration, overload):
    base = (
        torch.arange(1, 36, dtype=torch.float32, device=flag_gems.device).view(7, 5).t()
    )
    operands = {
        "Scalar": (2.0, base),
        "Tensor_Scalar": (base, 2.0),
        "Tensor_Tensor": (base, torch.full((7,), 2.0, device=base.device)),
    }[overload]
    actual = torch.pow(*operands)
    reference = torch.pow(
        *(t.cpu() if isinstance(t, torch.Tensor) else t for t in operands)
    )
    assert actual.stride() == base.stride()
    torch.testing.assert_close(actual.cpu(), reference)


@pytest.mark.pow
@pytest.mark.pow_tensor_scalar
@pytest.mark.parametrize("exponent", [3, 3.0])
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_pow_integer_base_keeps_its_result_type(pow_registration, exponent, backend):
    # The type of the Python scalar decides the result dtype of an integer base.
    x = torch.randint(-4, 5, (3, 5), device=flag_gems.device)
    compiled = torch.compile(
        lambda t: torch.pow(t, exponent), backend=backend, dynamic=True, fullgraph=True
    )
    try:
        actual = compiled(x)
    finally:
        torch._dynamo.reset()
    expected = torch.pow(x.cpu(), exponent)
    assert actual.dtype == expected.dtype
    utils.gems_assert_equal(actual, expected)


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_graph_ops_match_eager_gradients(pow_registration, overload, dtype):
    # A compiled graph calls the opaque operators; eager keeps the registered path.
    needs = (0, 1) if overload == "Tensor_Tensor" else (0,)
    eager_args, _ = _pow_inputs(overload, dtype, needs, shape=_GRADIENT_SHAPE)
    graph_args = tuple(
        (
            a.detach().clone().requires_grad_(a.requires_grad)
            if isinstance(a, torch.Tensor)
            else a
        )
        for a in eager_args
    )
    eager = torch.pow(*eager_args)
    graph = getattr(torch.ops.flag_gems, _POW_GRAPH_OPERATORS[overload]).default(
        *graph_args
    )
    utils.gems_assert_equal(graph, utils.to_reference(eager), equal_nan=True)
    grad = (
        torch.rand(_tensor_shape(eager_args), device=flag_gems.device, dtype=dtype)
        + 0.5
    )
    eager_grads = torch.autograd.grad(eager, _live(eager_args), grad)
    graph_grads = torch.autograd.grad(graph, _live(graph_args), grad)
    for got, want in zip(graph_grads, eager_grads):
        utils.gems_assert_close(got, utils.to_reference(want), dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_scalar
@pytest.mark.pow_tensor_scalar
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("overload", _POW_OVERLOADS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_real_tensors_keep_triton(pow_registration, overload, dtype):
    from importlib import import_module

    assert flag_gems.pow_scalar is import_module("flag_gems.ops.pow").pow_scalar
    needs = (0, 1) if overload == "Tensor_Tensor" else (0,)
    args, refs = _pow_inputs(overload, dtype, needs, shape=_GRADIENT_SHAPE)
    grad = torch.rand(_tensor_shape(args), device=flag_gems.device, dtype=dtype) + 0.5
    recorder = _DispatchRecorder()
    with recorder:
        actual = torch.pow(*args)
        assert type(actual.grad_fn).__name__ == _POW_EAGER_BACKWARD[overload]
    _check_training(actual, args, refs, grad)
    assert not [name for name in recorder.names if name.startswith("flag_gems::")]
