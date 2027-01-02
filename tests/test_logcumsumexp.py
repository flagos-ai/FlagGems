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
import math
from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _reference(inp, upcast=True):
    """``utils.to_reference`` input for the same-interface reference.

    Native Kunlunxin ``logcumsumexp`` mis-indexes negative dims (and overflows
    for wide ranges), so on that backend the reference is evaluated from a CPU
    tensor with the same values.  The candidate still runs on device and every
    assertion is unchanged; other vendors keep the device reference.
    """
    ref = utils.to_reference(inp, upcast)
    if flag_gems.vendor_name == "kunlunxin" and ref.device.type != "cpu":
        ref = ref.cpu()
    return ref


LOGCUMSUMEXP_SHAPES = (
    [(2, 32)]
    if utils.QUICK_MODE
    else utils.REDUCTION_SHAPES + [(2637,), (16, 1025, 255)]
)


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.logcumsumexp
@pytest.mark.parametrize("shape", LOGCUMSUMEXP_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_logcumsumexp(shape, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference(inp, True)

    ref_out = torch.logcumsumexp(ref_inp, dim=dim)
    res_out = flag_gems.logcumsumexp(inp, dim=dim)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_out
@pytest.mark.parametrize("shape", LOGCUMSUMEXP_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_logcumsumexp_out(shape, dtype):
    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = _reference(inp, True)

    ref_out_buf = torch.empty_like(ref_inp)
    ref_out = torch.ops.aten.logcumsumexp.out(ref_inp, dim, out=ref_out_buf)

    res_out_buf = torch.empty_like(inp)
    res_out = flag_gems.logcumsumexp_out(inp, dim, out=res_out_buf)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])


BACKWARD_CASES = (
    [((2, 32), -1)]
    if utils.QUICK_MODE
    else [
        ((2, 32), -1),
        ((64, 64), 1),
        ((4096, 256), 1),
        ((200, 1025, 3), 1),
        ((2637,), -1),
    ]
)


def _alternating_grad(shape, dim, dtype):
    """Upstream gradient with alternating signs along the scanned axis.

    The backward of ``logcumsumexp`` accumulates along ``dim``; an all-positive
    gradient cannot distinguish the correct reverse scan from a wrong
    ``exp(x - y) * reverse_cumsum(g)`` factorization, while alternating signs
    can.
    """
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pattern = torch.ones(shape[dim], dtype=dtype, device=flag_gems.device)
    pattern[1::2] = -1.0
    view = [1] * len(shape)
    view[dim] = shape[dim]
    return grad * pattern.view(view)


def _cpu_fp64(tensor):
    return tensor.detach().cpu().to(torch.float64)


def _native_backward_fp64(grad_output, inp, out, dim):
    """float64 evaluation of ``torch/csrc/autograd/FunctionsManual.cpp``.

    ``logcumsumexp_backward(grad, self, result, dim)`` splits the upstream
    gradient by sign, reverse-logcumsumexps both parts in log space and subtracts
    them, which is exactly ``sum_{j >= i} g_j * exp(x_i - y_j)``.
    """
    grad = _cpu_fp64(grad_output)
    if grad.ndim == 0 or grad.numel() == 0:
        return grad.clone()
    inp = _cpu_fp64(inp)
    out = _cpu_fp64(out)
    dim %= inp.ndim
    grad_min = torch.scalar_tensor(
        torch.finfo(grad.dtype).min, dtype=grad.dtype, device=grad.device
    )
    log_abs_grad = grad.abs().log()
    log_grad_positive = torch.where(grad > 0, log_abs_grad, grad_min)
    log_grad_negative = torch.where(grad < 0, log_abs_grad, grad_min)

    def reverse_logcumsumexp(x):
        return torch.flip(torch.logcumsumexp(torch.flip(x, [dim]), dim), [dim])

    positive = (reverse_logcumsumexp(log_grad_positive - out) + inp).exp()
    negative = (reverse_logcumsumexp(log_grad_negative - out) + inp).exp()
    return positive - negative


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("shape, dim", BACKWARD_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_logcumsumexp_backward(shape, dim, dtype):
    """Gradient of ``flag_gems.logcumsumexp`` against the native formula.

    The reference is evaluated in float64 from the *candidate's* forward result
    when the backward saves the rounded forward output, and from the float64
    forward result for bf16 on the generic implementation (which retains fp32
    prefixes for backward). End-to-end float64 comparison is covered by
    ``test_logcumsumexp_backward_autograd_chain``.
    """
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_out = _alternating_grad(shape, dim, dtype)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    ref_inp = _cpu_fp64(inp)
    ref_out = torch.logcumsumexp(ref_inp, dim)
    uses_fp32_prefix = (
        dtype == torch.bfloat16
        and flag_gems.logcumsumexp.__module__ == "flag_gems.ops.logcumsumexp"
    )
    ref_grad = _native_backward_fp64(
        grad_out, inp, ref_out if uses_fp32_prefix else res_out, dim
    )

    assert res_out.grad_fn is not None
    assert "LogcumsumexpFunction" in type(res_out.grad_fn).__name__

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])
    utils.gems_assert_close(res_grad, ref_grad.to(dtype), dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_backward
def test_logcumsumexp_backward_bf16_shared_offset():
    """BF16 backward retains FP32 prefixes so shared offsets stay shift-invariant."""
    if (
        torch.bfloat16 not in utils.FLOAT_DTYPES
        or flag_gems.logcumsumexp.__module__ != "flag_gems.ops.logcumsumexp"
    ):
        pytest.skip("generic bf16 FP32-prefix backward path not active")
    inp = torch.tensor(
        [[64.0, 64.0], [0.0, 0.0]], dtype=torch.bfloat16, device=flag_gems.device
    )
    grad_out = torch.tensor(
        [[0.0, 1.0], [0.0, 1.0]], dtype=torch.bfloat16, device=flag_gems.device
    )

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, 1)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    ref_inp = _cpu_fp64(inp).requires_grad_(True)
    ref_out = torch.logcumsumexp(ref_inp, 1)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _cpu_fp64(grad_out))

    assert res_out.dtype == torch.bfloat16
    assert res_grad.dtype == torch.bfloat16
    utils.gems_assert_close(res_out, ref_out, torch.bfloat16, reduce_dim=2)
    utils.gems_assert_close(
        res_grad, ref_grad.to(torch.bfloat16), torch.bfloat16, reduce_dim=2
    )
    utils.gems_assert_close(
        res_grad.float().sum(dim=1),
        ref_grad.float().sum(dim=1),
        torch.float32,
        reduce_dim=2,
    )


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("dim", [1, -1])
def test_logcumsumexp_backward_autograd_chain(dim):
    """End-to-end float32 autograd chain against the float64 torch chain."""
    shape = (128, 257)
    dtype = torch.float32
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_out = _alternating_grad(shape, dim, dtype)

    ref_inp = _cpu_fp64(inp).requires_grad_(True)
    ref_grad_out = _cpu_fp64(grad_out)
    ref_out = torch.logcumsumexp(ref_inp, dim)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad_out)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])
    utils.gems_assert_close(res_grad, ref_grad.to(dtype), dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_logcumsumexp_backward_non_contiguous(dtype):
    base = torch.randn((48, 64), dtype=dtype, device=flag_gems.device)
    inp = base.t()
    dim = -1
    grad_out = _alternating_grad(inp.shape, dim, dtype)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    ref_out = torch.logcumsumexp(_cpu_fp64(inp), dim)
    uses_fp32_prefix = (
        dtype == torch.bfloat16
        and flag_gems.logcumsumexp.__module__ == "flag_gems.ops.logcumsumexp"
    )
    ref_grad = _native_backward_fp64(
        grad_out, inp, ref_out if uses_fp32_prefix else res_out, dim
    )

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.shape[dim])
    utils.gems_assert_close(
        res_grad, ref_grad.to(dtype), dtype, reduce_dim=inp.shape[dim]
    )


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("dim", [0, 1, -2])
def test_logcumsumexp_backward_negative_and_middle_dim(dim):
    shape = (4, 8, 16)
    dtype = torch.float32
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_out = _alternating_grad(shape, dim, dtype)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    ref_grad = _native_backward_fp64(grad_out, inp, res_out, dim)
    utils.gems_assert_close(res_grad, ref_grad.to(dtype), dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_logcumsumexp_backward_wide_range(dtype, monkeypatch):
    """Rows spanning ~2000 must stay finite.

    The native backward needs this: ``result`` can exceed the fp32 exponent
    range, so a whole-row ``exp(x - result)`` would overflow. The kernel's
    factored recurrence keeps every multiplier <= 1. Inject a CPU FP64 forward
    rounded to the device output dtype to isolate the backward kernel.
    """
    if flag_gems.vendor_name == "enflame":
        # This case injects the native forward result on purpose, and the GCU
        # native ``logcumsumexp`` itself overflows for this input: measured on
        # (8, 4096) with a ~2000 spread it returns both +inf and -inf, so every
        # exp(x - y) below becomes 0 or nan regardless of the backward kernel.
        # Forward-side platform limitation, not a backward defect.
        pytest.skip(
            "enflame GCU: native logcumsumexp returns +-inf for a ~2000 spread, "
            "so the injected forward result cannot exercise the backward"
        )
    torch.manual_seed(7)
    shape = (8, 4096)
    dim = -1
    inp = (torch.rand(shape, dtype=dtype, device=flag_gems.device) - 0.5) * 2000.0
    grad_out = _alternating_grad(shape, dim, dtype)
    out = torch.logcumsumexp(_cpu_fp64(inp), dim).to(dtype).to(inp.device)

    # Inject the CPU forward result to isolate the wide-range backward
    # while still exercising the public FlagGems autograd entry.
    module = importlib.import_module(flag_gems.logcumsumexp.__module__)
    monkeypatch.setattr(module, "logcumsumexp_wrapper", lambda *args: out)
    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)
    ref_grad = _native_backward_fp64(grad_out, inp, out, dim)

    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(res_grad, ref_grad.to(dtype), dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_backward
@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (3, 0, 7)])
def test_logcumsumexp_backward_zero_length(shape):
    dim = 1
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    grad_out = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)

    ref_inp = _cpu_fp64(inp).requires_grad_(True)
    ref_grad_out = _cpu_fp64(grad_out)
    ref_out = torch.logcumsumexp(ref_inp, dim)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad_out)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    assert res_grad.shape == inp.shape
    assert res_grad.dtype == inp.dtype
    assert res_grad.numel() == 0
    assert ref_grad.numel() == 0


@pytest.mark.logcumsumexp_backward
def test_logcumsumexp_backward_scalar_input():
    inp = torch.tensor(2.5, dtype=torch.float32, device=flag_gems.device)
    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, 0)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, torch.ones_like(res_out))

    ref_inp = _cpu_fp64(inp).requires_grad_(True)
    ref_out = torch.logcumsumexp(ref_inp, 0)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, torch.ones_like(ref_out))

    assert res_out.detach().item() == pytest.approx(float(ref_out.detach().item()))
    assert res_grad.item() == pytest.approx(float(ref_grad.item()))


@pytest.mark.logcumsumexp_backward
def test_logcumsumexp_backward_use_gems_entry():
    """Compare the FlagGems autograd entry against native PyTorch."""
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    shape, dim, dtype = (64, 128), 1, torch.float32
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad_out = _alternating_grad(shape, dim, dtype)

    ref_inp = _cpu_fp64(inp).requires_grad_(True)
    ref_grad_out = _cpu_fp64(grad_out)
    ref_out = torch.logcumsumexp(ref_inp, dim)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad_out)

    res_inp = inp.detach().requires_grad_(True)
    res_out = flag_gems.logcumsumexp(res_inp, dim)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad_out)

    assert type(res_out.grad_fn).__name__ == "LogcumsumexpFunctionBackward"
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])
    utils.gems_assert_close(res_grad, ref_grad.to(dtype), dtype, reduce_dim=shape[dim])


@pytest.mark.logcumsumexp_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax", reason="MetaX dispatch regression"
)
@pytest.mark.parametrize(
    "shape, dim",
    [((2, 32), -1), ((0, 5), 1), ((5, 0), 1), ((3, 0, 7), 1), ((), 0), ((), -1)],
)
def test_logcumsumexp_backward_registered_metax(shape, dim):
    generator = torch.Generator().manual_seed(1234)
    source = torch.randn(shape, dtype=torch.float16, generator=generator)
    upstream = torch.randn(shape, dtype=torch.float16, generator=generator)
    ref_input = _cpu_fp64(source).requires_grad_(True)
    ref_out = torch.logcumsumexp(ref_input, dim)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_input, _cpu_fp64(upstream))

    inp = source.to(flag_gems.device).requires_grad_(True)
    with _registered_dispatch("logcumsumexp"):
        assert "logcumsumexp" in flag_gems.all_registered_keys()
        out = torch.ops.aten.logcumsumexp.default(inp, dim)
        assert type(out.grad_fn).__name__ == "LogcumsumexpFunctionBackward"
        (grad,) = torch.autograd.grad(out, inp, upstream.to(inp.device))

    assert out.shape == grad.shape == inp.shape
    assert out.device == grad.device == inp.device
    reduce_dim = max(1, shape[dim]) if shape else 1
    utils.gems_assert_close(out, ref_out, inp.dtype, reduce_dim=reduce_dim)
    utils.gems_assert_close(
        grad, ref_grad.to(inp.dtype), inp.dtype, reduce_dim=reduce_dim
    )


@pytest.mark.logcumsumexp
@pytest.mark.parametrize(
    "values",
    [
        [0.0, 1000.0],
        [-float("inf"), -float("inf"), 0.0, float("inf"), float("inf")],
        [1.0, float("nan"), 2.0],
    ],
)
@pytest.mark.parametrize("dim", [0, 1])
def test_operator_contract_logcumsumexp_stable_prefix(values, dim):
    x = torch.tensor(values, device=flag_gems.device).reshape(-1, 1).expand(-1, 2)
    if dim == 1:
        x = x.T
    expected = torch.logcumsumexp(x.cpu(), dim)
    utils.gems_assert_close(
        flag_gems.logcumsumexp(x, dim).cpu(),
        expected,
        expected.dtype,
        equal_nan=True,
        atol=1e-5,
    )


@pytest.mark.logcumsumexp
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("count", [33, 4097])
def test_operator_contract_logcumsumexp_prefix_max_across_tiles(dim, count):
    # The final giant maximum must not erase the earlier prefix. Test both
    # the innermost path and independent inner lanes, including a chunk tail.
    rows = torch.stack(
        (torch.linspace(-0.25, 0.25, count), torch.full((count,), 1000.0)), dim=0
    )
    rows[0, -1] = 1000.0
    rows[1, 0] = -float("inf")
    rows[1, -1] = float("inf")
    source = rows.T.contiguous() if dim == 0 else rows
    expected = torch.logcumsumexp(source.double(), dim)
    actual = flag_gems.logcumsumexp(source.to(flag_gems.device), dim)
    repeat = flag_gems.logcumsumexp(source.to(flag_gems.device), dim)
    utils.gems_assert_equal(actual.cpu(), repeat.cpu(), equal_nan=True)
    utils.gems_assert_close(actual.cpu(), expected, source.dtype, equal_nan=True)
    # The short early finite prefixes must not be hidden by a large
    # high-offset tail or a reduction-wide relative norm.
    if dim == 0:
        first_row = actual.cpu()[:-1, 0]
        first_gold = expected[:-1, 0]
    else:
        first_row = actual.cpu()[0, :-1]
        first_gold = expected[0, :-1]
    utils.gems_assert_close(first_row, first_gold, source.dtype, atol=1e-5)


@pytest.mark.logcumsumexp_out
def test_operator_contract_logcumsumexp_long_strided_out():
    x = torch.linspace(-1000, 1000, 17001, device=flag_gems.device)
    backing = torch.full((17001, 2), -7.0, device=flag_gems.device)
    out = backing[:, 1]
    expected = torch.logcumsumexp(x.cpu(), 0)
    actual = flag_gems.logcumsumexp_out(x, 0, out=out)
    assert actual is out
    utils.gems_assert_close(
        actual.cpu(),
        expected,
        expected.dtype,
        rtol=2e-5,
        atol=2e-4,
    )
    assert torch.all(backing[:, 0].cpu() == -7)


@pytest.mark.logcumsumexp_out
@pytest.mark.parametrize("shape", [(), (0,), (2, 3)])
def test_review_logcumsumexp_out_dtype_guard(shape, monkeypatch):
    source = torch.ones(shape, dtype=torch.float32)
    cpu_out = torch.full(shape, -7.0, dtype=torch.float16)
    with pytest.raises(RuntimeError):
        torch.ops.aten.logcumsumexp.out(source, 0, out=cpu_out)
    x = source.to(flag_gems.device)
    out = cpu_out.to(flag_gems.device)
    before = out.cpu().clone()
    original = flag_gems.logcumsumexp_out
    calls = []

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "logcumsumexp_out", observed)
    with _registered_dispatch("logcumsumexp_out"):
        assert "logcumsumexp.out" in flag_gems.all_registered_keys()
        with pytest.raises(RuntimeError):
            torch.ops.aten.logcumsumexp.out(x, 0, out=out)
    assert calls == [True]
    utils.gems_assert_equal(out.cpu(), before)


@pytest.mark.logcumsumexp_out
def test_review_logcumsumexp_public_out_stride():
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    expected = torch.ops.aten.logcumsumexp.default(source, 0)
    x = source.T.to(flag_gems.device).T
    backing = torch.full((4, 7), -17.0, device=flag_gems.device)
    out = backing[:, 1::2]
    with _registered_dispatch("logcumsumexp_out"):
        result = torch.ops.aten.logcumsumexp.out(x, 0, out=out)
    assert result is out
    utils.gems_assert_close(
        result.cpu(),
        expected,
        expected.dtype,
        atol=1e-5,
    )
    assert torch.all(backing[:, ::2].cpu() == -17)


@pytest.mark.logcumsumexp_out
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((), 0),
        ((), -1),
        ((0,), 0),
        ((0,), -1),
        ((2, 0, 3), 0),
        ((2, 0, 3), 1),
        ((2, 0, 3), -1),
    ],
)
def test_review_logcumsumexp_public_out_scalar_empty(shape, dim):
    source = torch.full(shape, 1.25, dtype=torch.float32)
    expected = torch.ops.aten.logcumsumexp.default(source, dim)
    x = source.to(flag_gems.device)
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    utils.gems_assert_equal(flag_gems.logcumsumexp(x, dim).cpu(), expected)
    with _registered_dispatch("logcumsumexp_out"):
        assert "logcumsumexp.out" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.logcumsumexp.out(x, dim, out=out)
    assert actual is out
    utils.gems_assert_close(
        actual.cpu(),
        expected,
        expected.dtype,
        atol=1e-5,
    )


@pytest.mark.logcumsumexp
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX scan tiling")
@pytest.mark.parametrize("shape", [(2, 4097), (256, 4097)])
def test_logcumsumexp_metax_cross_tile_prefix(shape):
    cpu = torch.full(shape, -1.0)
    cpu[:, 0] = -1000.0
    cpu[:, -1] = 1000.0
    expected = torch.logcumsumexp(cpu, -1)
    value = cpu.to(flag_gems.device)
    with _registered_dispatch("logcumsumexp"):
        got = torch.ops.aten.logcumsumexp.default(value, -1)
    utils.gems_assert_close(got.cpu(), expected, got.dtype, atol=1e-5)


@pytest.mark.logcumsumexp
@pytest.mark.logcumsumexp_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="XPU scalar/out layout contract"
)
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("shape", [(), (4,), (3, 5)])
def test_kunlun_logcumsumexp_out_alias_and_invalid_dim(shape, dim):
    source = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    expected = torch.logcumsumexp(source, dim)
    x = source.to(flag_gems.device)
    assert flag_gems.logcumsumexp_out(x, dim, out=x) is x
    utils.gems_assert_close(x.cpu(), expected, torch.float32, atol=1e-5)
    # Validation precedes out resize, including scalar virtual dimensions.
    out = torch.full((3,), -17.0, dtype=x.dtype, device=x.device)
    bad = max(1, len(shape))
    with pytest.raises(IndexError):
        flag_gems.logcumsumexp_out(x, bad, out=out)
    utils.gems_assert_equal(out.cpu(), torch.full((3,), -17.0))
