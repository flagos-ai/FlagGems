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

import flag_gems

from . import accuracy_utils as utils


@pytest.fixture
def registered_reciprocal():
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["reciprocal"])
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


@pytest.mark.reciprocal
def test_reciprocal_dispatch_and_autograd(caplog, registered_reciprocal):
    """Register the device kernel and the separate Autograd fallthrough pair."""
    reference = torch.tensor([-2.0, -0.5, 0.5, 2.0], requires_grad=True)
    expected = torch.reciprocal(reference)
    expected.sum().backward()
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.reciprocal)):
        result = torch.reciprocal(inp)
    assert "GEMS RECIPROCAL" in caplog.text
    result.sum().backward()
    torch.testing.assert_close(result.cpu(), expected.detach())
    torch.testing.assert_close(inp.grad.cpu(), reference.grad)


@pytest.mark.reciprocal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.reciprocal(ref_inp)
    res_out = flag_gems.reciprocal(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reciprocal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.reciprocal_(ref_inp)
    res_out = flag_gems.reciprocal_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


def _reciprocal_input(shape, dtype):
    magnitude = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.5
    sign = torch.where(torch.rand(shape, device=flag_gems.device) < 0.5, -1.0, 1.0).to(
        dtype
    )
    return magnitude * sign


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_backward(shape, dtype):
    inp = _reciprocal_input(shape, dtype)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # ReciprocalBackward uses the rounded forward result, so the reference must
    # keep the input dtype instead of recomputing the forward in float64.
    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, utils.to_reference(grad)
    )

    inp.requires_grad_()
    out = flag_gems.reciprocal(inp)
    assert "ReciprocalFunction" in type(out.grad_fn).__name__
    (result,) = torch.autograd.grad(out, inp, grad)
    utils.gems_assert_close(result, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_backward_functional(dtype):
    inp = _reciprocal_input((31, 47), dtype)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, utils.to_reference(grad)
    )

    result = flag_gems.reciprocal(inp)
    grad_input = flag_gems.reciprocal_backward(grad, result)
    utils.gems_assert_close(grad_input, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_backward_noncontiguous(dtype):
    base = _reciprocal_input((47, 31), dtype)
    inp = base.t()
    grad = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, utils.to_reference(grad)
    )

    result = flag_gems.reciprocal(base).t()
    grad_input = flag_gems.reciprocal_backward(grad, result)
    utils.gems_assert_close(grad_input, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_reciprocal_backward_single_kernel():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU profiler reports no device kernel timings "
            "(device_time_total stays 0), so launch-count assertions are unverifiable"
        )
    from torch.profiler import ProfilerActivity, profile, supported_activities

    activities = supported_activities()
    activity = getattr(ProfilerActivity, flag_gems.device.upper(), None)
    if activity not in activities:
        activity = getattr(ProfilerActivity, "PrivateUse1", None)
    if activity not in activities:
        pytest.skip(f"Device kernel profiling is unavailable on {flag_gems.device}")

    inp = _reciprocal_input((64, 129), torch.float32).requires_grad_()
    grad = torch.randn_like(inp)
    out = flag_gems.reciprocal(inp)

    # Compile the backward before counting launches in the measured call.
    torch.autograd.grad(out, inp, grad, retain_graph=True)
    flag_gems.runtime.torch_device_fn.synchronize()

    with profile(activities=[activity]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "reciprocal_backward_kernel" in item[0]]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.floor_divide
@pytest.mark.reciprocal
def test_fp64_division_keeps_input_precision():
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU400 does not support FP64 arithmetic (fp64_enabled=False); "
            "FP64 kernels fail to compile and FP32 storage cannot meet the 1e-15 tolerance"
        )
    ref = torch.tensor([16777217.0, 16777219.0], dtype=torch.float64)
    inp = ref.to(flag_gems.device)
    expected = torch.floor_divide(ref, 1)
    actual = flag_gems.floor_divide(inp, 1)
    utils.gems_assert_close(actual, expected, expected.dtype)
    # The large integral values must retain bits below FP32 resolution.
    utils.gems_assert_equal(
        actual.cpu().round().to(torch.int64),
        expected.round().to(torch.int64),
    )
    # Keep the FP64-specific relative tolerance for the small reciprocals.
    expected = torch.reciprocal(ref)
    utils.gems_assert_close(
        flag_gems.reciprocal(inp), expected, expected.dtype, rtol=1e-15, atol=0
    )


@pytest.mark.reciprocal
@pytest.mark.clamp
@pytest.mark.clamp_max
def test_fp64_pointwise_backward_and_strided_upstream_gradient():
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU400 does not support FP64 arithmetic (fp64_enabled=False); "
            "FP64 kernels fail to compile and FP32 storage cannot meet the 1e-15 tolerance"
        )
    ref = torch.tensor(
        [[1.0, 1.00000000000005, 1.0000000000002], [2.0, 3.0, 4.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    upstream = torch.arange(1.0, 7.0, dtype=torch.float64).reshape(3, 2).t()
    for native, candidate in [
        (torch.reciprocal, flag_gems.reciprocal),
        (
            lambda t: torch.clamp(t, 1.00000000000001, 1.0000000000001),
            lambda t: flag_gems.clamp(t, 1.00000000000001, 1.0000000000001),
        ),
        (
            lambda t: torch.clamp_max(t, 1.0000000000001),
            lambda t: flag_gems.clamp_max(t, 1.0000000000001),
        ),
    ]:
        ref.grad = None
        x = ref.detach().to(flag_gems.device).requires_grad_()
        native(ref).backward(upstream)
        candidate(x).backward(upstream.to(flag_gems.device))
        # The inputs distinguish scalar bounds separated by less than an
        # FP32 ULP; generic dtype tolerance would mask that ABI regression.
        utils.gems_assert_close(x.grad, ref.grad, ref.grad.dtype, rtol=1e-15, atol=0)


# complex32 is left out: ATen has no CPU kernel for the reciprocal of it.
# Cambricon, Enflame, Kunlunxin and Tsingmicro register a reciprocal of their
# own, which reads the storage of a view and takes real values only, so what the
# generic kernel does with a complex tensor or a view with a bit is not tried there.
_OWN_RECIPROCAL = pytest.mark.skipif(
    flag_gems.vendor_name in ("cambricon", "enflame", "kunlunxin", "tsingmicro"),
    reason="this backend registers a reciprocal that takes real values only",
)
COMPLEX_DTYPES = [
    pytest.param(torch.complex64, marks=[utils._SKIP_COMPLEX, _OWN_RECIPROCAL]),
    pytest.param(
        torch.complex128,
        marks=[utils._SKIP_COMPLEX, utils._SKIP_FP64, _OWN_RECIPROCAL],
    ),
]


def _complex_input(shape, dtype):
    # Away from zero: the gradient is -1 / z squared.
    pair = {torch.complex64: torch.float32, torch.complex128: torch.float64}[dtype]
    magnitude = torch.rand(shape, dtype=pair, device=flag_gems.device) + 0.5
    phase = torch.rand(shape, dtype=pair, device=flag_gems.device) * 6.283185307179586
    return torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))


def _conjugate_view(tensor):
    # ``conj`` is a FlagGems operator: registered, it returns a copy, not a view.
    view = tensor.view(tensor.shape)
    torch._C._set_conj(view, True)
    return view


@pytest.mark.reciprocal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_complex(shape, dtype):
    inp = _complex_input(shape, dtype)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.reciprocal(ref_inp)
    res_out = flag_gems.reciprocal(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.reciprocal
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_complex_zero(dtype):
    """The reciprocal of a complex zero is an infinity with an undefined phase, as for ATen."""
    pair = {torch.complex64: torch.float32, torch.complex128: torch.float64}[dtype]
    inp = torch.complex(
        torch.tensor([0.0, 1.0, 0.0, -0.5], dtype=pair, device=flag_gems.device),
        torch.tensor([0.0, 0.0, 2.0, 0.0], dtype=pair, device=flag_gems.device),
    )
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.reciprocal(ref_inp)
    res_out = flag_gems.reciprocal(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reciprocal
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_complex_zero_signs(dtype):
    """A component that is zero keeps the sign it has in ATen."""
    pair = {torch.complex64: torch.float32, torch.complex128: torch.float64}[dtype]
    real = torch.tensor(
        [2.0, -2.0, 0.0, 0.0, 1.0, -0.0, 0.5, 0.0], dtype=pair, device=flag_gems.device
    )
    imag = torch.tensor(
        [0.0, 0.0, 2.0, -2.0, -0.0, 1.0, -0.0, -0.5],
        dtype=pair,
        device=flag_gems.device,
    )
    inp = torch.complex(real, imag)
    ref_out = torch.reciprocal(utils.to_reference(inp, True))

    res_out = flag_gems.reciprocal(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
    for got, expected in zip(
        (res_out.real, res_out.imag), (ref_out.real, ref_out.imag)
    ):
        utils.gems_assert_equal(got.cpu().signbit(), expected.cpu().signbit())


@pytest.mark.reciprocal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal__complex(shape, dtype):
    inp = _complex_input(shape, dtype)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.reciprocal_(ref_inp)
    res_out = flag_gems.reciprocal_(inp)

    assert res_out is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.reciprocal_
@pytest.mark.parametrize(
    "negative", [False, True], ids=["conjugate", "conjugate-negative"]
)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal__complex_conjugate_view(dtype, negative):
    """In place, a conjugate view gets the conjugate of the reciprocal, as for ATen."""
    inp = _complex_input((37, 5), dtype)
    ref_inp = utils.to_reference(inp, True)

    res_view, ref_view = _conjugate_view(inp), _conjugate_view(ref_inp)
    if negative:
        res_view, ref_view = torch._neg_view(res_view), torch._neg_view(ref_view)
    ref_out = ref_view.reciprocal_()
    res_out = flag_gems.reciprocal_(res_view)

    assert res_out is res_view
    utils.gems_assert_close(res_view.clone(), ref_out, dtype)
    utils.gems_assert_close(inp.clone(), ref_inp, dtype)


@pytest.mark.reciprocal_
@_OWN_RECIPROCAL
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES + list(utils.FLOAT_DTYPES))
def test_reciprocal__negative_view(dtype):
    """In place, a negative view gets the negative of the reciprocal, as for ATen."""
    if dtype.is_complex:
        inp = _complex_input((37, 5), dtype)
    else:
        inp = torch.randn((37, 5), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    res_view, ref_view = torch._neg_view(inp), torch._neg_view(ref_inp)
    ref_out = ref_view.reciprocal_()
    res_out = flag_gems.reciprocal_(res_view)

    assert res_out is res_view
    utils.gems_assert_close(res_view.clone(), ref_out, dtype, equal_nan=True)


@pytest.mark.reciprocal
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_complex_registered(dtype, registered_reciprocal):
    """Through the registered operator, a complex input gets the node that keeps its gradient."""
    values = torch.tensor([1 + 2j, -3 + 0.5j, 0.25 - 0.75j, 2j], dtype=torch.complex128)
    given = torch.tensor([1 - 2j, 0.5j, 2, -1j], dtype=torch.complex128)
    reference = values.to(dtype).requires_grad_()
    expected = torch.reciprocal(reference)
    (expected_grad,) = torch.autograd.grad(expected, reference, given.to(dtype))
    inp = reference.detach().to(flag_gems.device).requires_grad_()
    result = torch.reciprocal(inp)
    assert "ReciprocalFunction" in type(result.grad_fn).__name__
    (grad,) = torch.autograd.grad(result, inp, given.to(dtype).to(flag_gems.device))
    torch.testing.assert_close(result.cpu(), expected.detach())
    torch.testing.assert_close(grad.cpu(), expected_grad)


@pytest.mark.reciprocal
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_complex_conjugate_view(dtype):
    """The reciprocal of a conjugate view is the conjugate of the reciprocal, as for ATen."""
    inp = _complex_input((37, 5), dtype)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.reciprocal(_conjugate_view(ref_inp))
    res_out = flag_gems.reciprocal(_conjugate_view(inp))

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.reciprocal
@_OWN_RECIPROCAL
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_negative_view(dtype):
    """The reciprocal of a negative view is the negative of the reciprocal, as for ATen."""
    inp = torch.randn((37, 5), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.reciprocal(-ref_inp)
    res_out = flag_gems.reciprocal(torch._neg_view(inp))

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reciprocal
@utils._SKIP_FP64
def test_reciprocal_float64_keeps_its_digits():
    # ATen computes in double. A float32 computation is off by 1e-8, and it turns
    # the reciprocal of 1e-300 into an infinity.
    inp = torch.tensor(
        [0.1, 3.0, 1e-300, -7.25, 1e300], dtype=torch.float64, device=flag_gems.device
    )

    res_out = flag_gems.reciprocal(inp)

    torch.testing.assert_close(
        res_out.cpu(), torch.reciprocal(inp.cpu()), rtol=1e-13, atol=0
    )


@pytest.mark.reciprocal
@utils._SKIP_FP64
def test_number_over_float64_tensor(registered_reciprocal):
    # ``number / tensor`` is ``tensor.reciprocal() * number`` in PyTorch.
    inp = torch.tensor([0.1, 3.0, 1e-300], dtype=torch.float64, device=flag_gems.device)

    res_out = 1.0 / inp

    torch.testing.assert_close(res_out.cpu(), 1.0 / inp.cpu(), rtol=1e-13, atol=0)


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_backward_complex(shape, dtype):
    inp = _complex_input(shape, dtype)
    grad = utils.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, utils.to_reference(grad)
    )

    inp.requires_grad_()
    out = flag_gems.reciprocal(inp)
    assert "ReciprocalFunction" in type(out.grad_fn).__name__
    (result,) = torch.autograd.grad(out, inp, grad)
    utils.gems_assert_close(result, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_backward_complex_noncontiguous(dtype):
    base = _complex_input((47, 31), dtype)
    grad = utils.randn((47, 31), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(base.t()).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, utils.to_reference(grad.t())
    )

    result = flag_gems.reciprocal(base).t()
    grad_input = flag_gems.reciprocal_backward(grad.t(), result)
    utils.gems_assert_close(grad_input, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
def test_reciprocal_backward_complex_conjugate_gradient(dtype):
    """An upstream gradient that is a conjugate view is the gradient it stands for."""
    inp = _complex_input((37, 5), dtype)
    grad = utils.randn((37, 5), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, _conjugate_view(utils.to_reference(grad))
    )

    inp.requires_grad_()
    out = flag_gems.reciprocal(inp)
    (result,) = torch.autograd.grad(out, inp, _conjugate_view(grad))
    utils.gems_assert_close(result, ref_grad, dtype)


@pytest.mark.reciprocal_backward
@_OWN_RECIPROCAL
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reciprocal_backward_negative_gradient(dtype):
    """An upstream gradient that is a negative view is the gradient it stands for."""
    inp = torch.randn((37, 5), dtype=dtype, device=flag_gems.device)
    grad = torch.randn((37, 5), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.reciprocal(ref_inp), ref_inp, -utils.to_reference(grad)
    )

    inp.requires_grad_()
    out = flag_gems.reciprocal(inp)
    (result,) = torch.autograd.grad(out, inp, torch._neg_view(grad))
    utils.gems_assert_close(result, ref_grad, dtype)
