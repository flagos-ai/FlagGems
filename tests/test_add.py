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

import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.add
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add(shape, alpha, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.add(ref_inp1, ref_inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_alpha_one(shape, dtype, caplog):
    # utils.SCALARS never contains 1.0, so without this case CI never
    # executes the alpha == 1 fast paths (e.g. the Ascend handwritten add).
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.add(ref_inp1, ref_inp2, alpha=1)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2, alpha=1)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("complex_dtype", utils.COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "other_type", ["complex", "float_tensor", "int_tensor", "int_scalar"]
)
def test_add_complex(shape, complex_dtype, other_type, caplog):
    inp1 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)

    if other_type == "complex":
        inp2 = utils.randn(shape, dtype=complex_dtype, device=flag_gems.device)
    elif other_type == "float_tensor":
        if complex_dtype == torch.complex64:
            float_dtype = torch.float32
        elif complex_dtype == torch.complex32:
            float_dtype = torch.float16
        else:
            raise ValueError(f"Unsupported complex_dtype: {complex_dtype}")
        inp2 = torch.randn(shape, dtype=float_dtype, device=flag_gems.device)
    elif other_type == "int_tensor":
        inp2 = torch.randint(10, 20, shape, device=flag_gems.device)
    elif other_type == "int_scalar":
        inp2 = 3
    else:
        raise ValueError(f"Unknown other_type: {other_type}")

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = (
        utils.to_reference(inp2, True) if isinstance(inp2, torch.Tensor) else inp2
    )

    ref_out = torch.add(ref_inp1, ref_inp2)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, complex_dtype)


@pytest.mark.add_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_(shape, alpha, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.add_(ref_inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add_)):
        res_out = flag_gems.add_(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add_)} ADD_" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_alpha_one_(shape, dtype, caplog):
    # Cover the alpha == 1 in-place fast path as utils.SCALARS never contains 1.
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.add_(ref_inp2, alpha=1)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add_)):
        res_out = flag_gems.add_(inp1, inp2, alpha=1)

    assert f"{utils.gems_log_prefix(flag_gems.add_)} ADD_" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_tensor_scalar(shape, scalar, alpha, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, True)

    ref_out = torch.add(ref_inp1, inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_tensor_scalar_(shape, scalar, alpha, dtype, caplog):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), True)

    ref_out = ref_inp1.add_(inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add_)):
        res_out = flag_gems.add_(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add_)} ADD_" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_scalar_tensor(shape, scalar, alpha, dtype, caplog):
    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.add(inp1, ref_inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_add_scalar_scalar(dtype, caplog):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random()))
        inp2 = float(np.float32(random.random()))
        alpha = float(np.float32(random.random()))
    else:
        inp1 = random.randint(0, 100)
        inp2 = random.randint(0, 100)
        alpha = random.randint(0, 100)

    ref_out = torch.add(inp1, inp2, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp1, inp2, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_backward(shape, alpha, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    ref_grad_output = utils.to_reference(grad)
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_out = torch.add(ref_inp, ref_other, alpha=alpha)
    res_out = flag_gems.add(res_inp, res_other, alpha=alpha)
    ref_grads = torch.autograd.grad(ref_out, (ref_inp, ref_other), ref_grad_output)
    res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)
    direct_grads = flag_gems.add_backward(grad, alpha)
    assert direct_grads[0].data_ptr() == grad.data_ptr()
    utils.gems_assert_close(direct_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(direct_grads[1], ref_grads[1], dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_alpha_one_backward(shape, dtype):
    # alpha == 1 with requires_grad: inference-only fast paths (e.g. the
    # Ascend handwritten add) must decline and route through the generic
    # AddFunction so gradients still flow.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    ref_grad_output = utils.to_reference(grad)
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_out = torch.add(ref_inp, ref_other, alpha=1)
    res_out = flag_gems.add(res_inp, res_other, alpha=1)
    ref_grads = torch.autograd.grad(ref_out, (ref_inp, ref_other), ref_grad_output)
    res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,other_shape",
    [((8, 7, 5), (5,)), ((8, 7, 5), (1, 7, 1)), ((1, 7, 5), (8, 1, 5))],
)
def test_add_backward_broadcast(shape, other_shape, dtype):
    # These pairs exercise both leading-dimension and singleton broadcasting.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()
    grad = torch.randn_like(res_inp + res_other)

    ref_out = torch.add(ref_inp, ref_other, alpha=-0.75)
    res_out = flag_gems.add(res_inp, res_other, alpha=-0.75)
    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_other), utils.to_reference(grad)
    )
    res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)


@pytest.mark.add_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin add override has a dedicated autograd backward path",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,other_shape,expected_second",
    [((4, 5), (4, 5), 8.0), ((4, 5), (5,), 32.0)],
)
def test_add_backward_create_graph(shape, other_shape, dtype, expected_second):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach()
    res_other = other.detach().requires_grad_()

    ref_out = torch.add(ref_inp, ref_other, alpha=2)
    res_out = flag_gems.add(res_inp, res_other, alpha=2)
    ref_first = torch.autograd.grad(
        ref_out.square().sum(), ref_other, create_graph=True
    )[0]
    res_first = torch.autograd.grad(
        res_out.square().sum(), res_other, create_graph=True
    )[0]
    assert res_first.requires_grad
    utils.gems_assert_close(res_first, ref_first, dtype)

    ref_second = torch.autograd.grad(ref_first.sum(), ref_other)[0]
    res_second = torch.autograd.grad(res_first.sum(), res_other)[0]
    utils.gems_assert_close(res_second, ref_second, dtype)
    expected = torch.full(other_shape, expected_second, dtype=torch.float32)
    utils.gems_assert_close(res_second, utils.to_reference(expected), dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_backward_registered_dispatch(dtype):
    inp = torch.randn((64, 64), dtype=dtype, device=flag_gems.device).requires_grad_()
    other = torch.randn_like(inp, requires_grad=True)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    ref_grads = torch.autograd.grad(
        torch.add(ref_inp, ref_other, alpha=0.5),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["add"])
        res_out = torch.add(inp, other, alpha=0.5)
        assert "AddFunction" in type(res_out.grad_fn).__name__
        res_grads = torch.autograd.grad(res_out, (inp, other), grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)


@pytest.mark.add_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="MUSA torch_musa lacks ComplexHalf kernels and mixed complex reference support",
)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_add_backward_complex(dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex32:
        pytest.skip(
            "Native torch_gcu complex32 add autograd reference aborts on device"
        )
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip("complex backward is not supported now on this backend")
    inp = torch.randn((64, 64), dtype=dtype, device=flag_gems.device)
    other = torch.randn_like(inp)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()
    # The existing complex add forward accepts real alpha values; backward still
    # exercises interleaved complex gradients and the conjugate-alpha formula.
    alpha = 0.5

    ref_grads = torch.autograd.grad(
        torch.add(ref_inp, ref_other, alpha=alpha),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.add(res_inp, res_other, alpha=alpha),
        (res_inp, res_other),
        grad,
    )

    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("self_requires_grad", [True, False])
def test_add_backward_single_input(dtype, self_requires_grad):
    inp = torch.randn(
        (64, 64),
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=self_requires_grad,
    )
    other = torch.randn_like(inp, requires_grad=not self_requires_grad)
    grad = torch.randn_like(inp)
    target = inp if self_requires_grad else other

    res_grad = torch.autograd.grad(flag_gems.add(inp, other, alpha=0.5), target, grad)[
        0
    ]

    ref_grad = utils.to_reference(grad)
    expected = ref_grad if self_requires_grad else ref_grad * 0.5
    utils.gems_assert_equal(res_grad, expected)


@pytest.mark.add_backward
@pytest.mark.parametrize(
    "self_dtype,other_dtype",
    [(torch.float16, torch.float32), (torch.float32, torch.float16)],
)
def test_add_backward_mixed_dtype(self_dtype, other_dtype):
    # Mixed dtypes exercise the self-gradient cast inside the same fused kernel.
    inp = torch.randn(
        (64, 64), dtype=self_dtype, device=flag_gems.device, requires_grad=True
    )
    other = torch.randn(
        (64, 64), dtype=other_dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn_like(inp + other)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.add(ref_inp, ref_other, alpha=-0.75),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.add(inp, other, alpha=-0.75), (inp, other), grad
    )

    utils.gems_assert_close(res_grads[0], ref_grads[0], self_dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], other_dtype)


@pytest.mark.add_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_backward_empty(dtype):
    inp = torch.empty((0,), dtype=dtype, device=flag_gems.device, requires_grad=True)
    other = torch.empty_like(inp, requires_grad=True)
    out = flag_gems.add(inp, other, alpha=0.5)
    grads = torch.autograd.grad(out, (inp, other), torch.empty_like(out))

    assert grads[0].shape == inp.shape
    assert grads[1].shape == other.shape
    assert grads[0].dtype == dtype
    assert grads[1].dtype == dtype


@pytest.mark.add_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_backward_fused_kernel_count(dtype):
    """Identity self-grad plus the scaled other-grad use one Triton launch."""
    if flag_gems.vendor_name == "enflame":
        pytest.skip("torch.profiler reports no device_time_total for GCU kernel events")
    from torch.profiler import ProfilerActivity, profile, supported_activities

    activities = supported_activities()
    activity = getattr(ProfilerActivity, flag_gems.device.upper(), None)
    if activity not in activities:
        activity = getattr(ProfilerActivity, "PrivateUse1", None)
    if activity not in activities:
        pytest.skip(f"Device kernel profiling is unavailable on {flag_gems.device}")

    inp = torch.randn((4096,), dtype=dtype, device=flag_gems.device).requires_grad_()
    other = torch.randn_like(inp, requires_grad=True)
    out = flag_gems.add(inp, other, alpha=0.5)
    grad = torch.randn_like(out)

    if flag_gems.vendor_name == "kunlunxin":
        # Some XMLIR wheels advertise CUDA in Kineto but emit no device
        # timing. Calibrate using an unrelated eager device operation first.
        with profile(activities=[activity]) as control:
            torch.sin(grad)
            flag_gems.runtime.torch_device_fn.synchronize()
        if not any(event.device_time_total > 0 for event in control.key_averages()):
            pytest.skip("Kineto returned no device timing for the P800 control kernel")

    with profile(activities=[activity]) as prof:
        torch.autograd.grad(out, (inp, other), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [(name, count) for name, count in launches if "add_backward" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.add
@pytest.mark.add_
@pytest.mark.parametrize("alpha", [1.0, 1.5, True, 1 + 0j])
def test_add_contract_rejects_integer_alpha_before_writes(alpha):
    a = torch.tensor([16777217, -3], dtype=torch.int64, device=flag_gems.device)
    b = torch.ones_like(a)
    original = a.cpu().clone()
    with pytest.raises(RuntimeError):
        flag_gems.add(a, b, alpha=alpha)
    with pytest.raises(RuntimeError):
        flag_gems.add_(a, b, alpha=alpha)
    utils.gems_assert_equal(a.cpu(), original)


@pytest.mark.add
def test_add_contract_uses_result_dtype_for_alpha():
    a = torch.tensor([3, 5], dtype=torch.int64)
    b = torch.tensor([1, 2], dtype=torch.float32)
    actual = flag_gems.add(a.to(flag_gems.device), b.to(flag_gems.device), alpha=0.5)
    expected = torch.add(a, b, alpha=0.5)
    utils.gems_assert_equal(actual.cpu(), expected)
    with pytest.raises(RuntimeError):
        flag_gems.add_(a.to(flag_gems.device), b.to(flag_gems.device))


@pytest.mark.add
def test_add_contract_allows_only_cpu_scalars_across_devices():
    a = torch.ones(2, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.add(a, torch.ones(2))
    value = torch.tensor(2.0)
    actual = flag_gems.add(value, a)
    utils.gems_assert_equal(actual.cpu(), torch.add(value, torch.ones(2)))


@pytest.mark.add
@pytest.mark.add_
@pytest.mark.parametrize("shape", [(), (0,), (2,)])
@pytest.mark.parametrize(
    "dtype,alpha",
    [
        (torch.uint8, -256),
        (torch.uint8, 256),
        (torch.uint8, 300),
        (torch.int8, -129),
        (torch.int8, 128),
        (torch.int16, -32769),
        (torch.int16, 32768),
        (torch.int32, 2**31),
        (torch.int64, 2**63),
    ],
)
def test_add_integral_alpha_range_before_writes(shape, dtype, alpha):
    source = torch.ones(shape, dtype=dtype)
    with pytest.raises(RuntimeError):
        torch.add(source, source, alpha=alpha)
    a = source.to(flag_gems.device)
    b = source.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="overflow"):
        flag_gems.add(a, b, alpha=alpha)
    with pytest.raises(RuntimeError, match="overflow"):
        flag_gems.add_(a, b, alpha=alpha)
    utils.gems_assert_equal(a.cpu(), source)


@pytest.mark.add
@pytest.mark.add_
@pytest.mark.parametrize(
    "dtype,alpha",
    [
        (torch.uint8, -255),
        (torch.uint8, 255),
        (torch.int8, -128),
        (torch.int8, 127),
        (torch.int16, 32767),
        (torch.int32, 2**31 - 1),
        (torch.int64, 2**53 + 1),
    ],
)
def test_add_integral_alpha_range_boundary(dtype, alpha):
    source = torch.ones((2, 6), dtype=dtype)
    expected = torch.add(source[:, ::2], source[:, ::2], alpha=alpha)
    backing = source.to(flag_gems.device)
    view = backing[:, ::2]
    result = flag_gems.add(view, view, alpha=alpha)
    utils.gems_assert_equal(result.cpu(), expected)
    actual = flag_gems.add_(view, view, alpha=alpha)
    assert actual is view
    utils.gems_assert_equal(actual.cpu(), expected)
    utils.gems_assert_equal(backing[:, 1::2].cpu(), source[:, 1::2])


@pytest.mark.add
@pytest.mark.add_
def test_add_integral_alpha_uses_promoted_dtype_for_inplace():
    a = torch.ones(2, dtype=torch.int8)
    b = torch.ones(2, dtype=torch.int16)
    expected = getattr(a.clone(), "add_")(b, alpha=300)
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    actual = flag_gems.add_(x, y, alpha=300)
    assert actual is x
    assert actual.dtype == torch.int8
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.add
@pytest.mark.add_
@pytest.mark.parametrize("shape", [(), (0,), (2,)])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.complex64])
@pytest.mark.parametrize("alpha", [-(2**63) - 1, 2**64])
def test_add_integral_alpha_scalar_abi_before_dispatch(shape, dtype, alpha):
    # CPU tensors exercise only the public entry's host guard. No kernel runs.
    source = torch.ones(shape, dtype=dtype)
    with pytest.raises(OverflowError):
        torch.add(source, source, alpha=alpha)
    with pytest.raises(OverflowError, match="ATen Scalar integer range"):
        flag_gems.add(source, source, alpha=alpha)
    with pytest.raises(OverflowError, match="ATen Scalar integer range"):
        flag_gems.add_(source, source, alpha=alpha)
    utils.gems_assert_equal(source, torch.ones_like(source))


@pytest.mark.add_
def test_add_inplace_cpu_scalar_destination_stays_on_cpu():
    destination = torch.tensor(3.0)
    other = torch.ones((), device=flag_gems.device)
    # This is the repaired host device guard, before any kernel or write.
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.add_(destination, other)
    utils.gems_assert_equal(destination, torch.tensor(3.0))


@pytest.mark.add
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.add is not flag_gems.ops.add,
    reason="requires the generic add implementation",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize(
    "shape_a, shape_b",
    [((4, 6), (4, 6)), ((3, 1, 5), (1, 4, 5)), ((), ())],
)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
@pytest.mark.parametrize(
    "other_type", ["complex", "float_tensor", "float_scalar", "int_scalar"]
)
@pytest.mark.parametrize("alpha", [1j, 0.5 + 0.5j])
def test_add_complex_alpha(shape_a, shape_b, dtype, other_type, alpha, caplog):
    inp = utils.randn(shape_a, dtype=dtype, device=flag_gems.device)
    if other_type == "complex":
        other = utils.randn(shape_b, dtype=dtype, device=flag_gems.device)
    elif other_type == "float_tensor":
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float16
        other = torch.randn(shape_b, dtype=real_dtype, device=flag_gems.device)
    elif other_type == "float_scalar":
        other = 2.5
    else:
        other = 2
    ref_inp = utils.to_reference(inp, True)
    ref_other = (
        utils.to_reference(other, True) if isinstance(other, torch.Tensor) else other
    )

    ref_out = torch.add(ref_inp, ref_other, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(inp, other, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.add is not flag_gems.ops.add,
    reason="requires the generic add implementation",
)
def test_add_rejects_complex_alpha_for_real_tensors():
    inp = torch.randn((4, 6), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="alpha must not be complex"):
        flag_gems.add(inp, inp, alpha=1j)


@pytest.mark.add_backward
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.add is not flag_gems.ops.add,
    reason="requires the generic add implementation",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Issues #3267: Ascend NPU does not support complex32 dtype",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3897: TX81 does not support complex32 dtype",
)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
@pytest.mark.parametrize("other_type", ["complex", "float_tensor"])
@pytest.mark.parametrize("alpha", [1j, 0.5 + 0.5j])
def test_add_backward_complex_alpha(dtype, other_type, alpha, caplog):
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex32:
        pytest.skip(
            "Native torch_gcu complex32 add autograd reference aborts on device"
        )
    inp = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    if other_type == "complex":
        other = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    else:
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float16
        other = torch.randn((4, 6), dtype=real_dtype, device=flag_gems.device)
    grad = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.add(ref_inp, ref_other, alpha=alpha),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = flag_gems.add(res_inp, res_other, alpha=alpha)
        res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    utils.gems_assert_close(res_grads[0], ref_grads[0], dtype)
    utils.gems_assert_close(res_grads[1], ref_grads[1], other.dtype)


@pytest.mark.add_backward
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin regression")
@pytest.mark.parametrize("transpose", [True, False])
def test_add_backward_layout_and_broadcast_precision(transpose):
    device = flag_gems.device
    if transpose:
        a = torch.ones((1, 3), device=device)
        b = torch.ones((2, 3), device=device)
        g = torch.arange(1.0, 7.0, device=device).reshape(3, 2).t()
        alpha = 2
    else:
        a = torch.ones((2,), device=device)
        b = torch.ones((1,), dtype=torch.float16, device=device)
        g = torch.tensor([65536.0, -65536.0], device=device)
        alpha = 1
    refs = [utils.to_reference(x.detach()).requires_grad_() for x in (a, b)]
    inputs = [x.requires_grad_() for x in (a, b)]
    expected = torch.autograd.grad(
        torch.add(*refs, alpha=alpha), refs, utils.to_reference(g)
    )
    actual = torch.autograd.grad(flag_gems.add(*inputs, alpha=alpha), inputs, g)
    for got, want in zip(actual, expected):
        utils.gems_assert_equal(got, want)


@pytest.mark.add
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
        torch.int64,
    ],
)
def test_add_complex_number(reverse, shape, alpha, dtype, caplog):
    # A Python complex number next to a tensor of a real dtype: the result is complex.
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    other = 2.5 - 0.5j
    ref_inp = utils.to_reference(inp, True)

    ref_out = (
        torch.add(other, ref_inp, alpha=alpha)
        if reverse
        else torch.add(ref_inp, other, alpha=alpha)
    )
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.add)):
        res_out = (
            flag_gems.add(other, inp, alpha=alpha)
            if reverse
            else flag_gems.add(inp, other, alpha=alpha)
        )

    assert f"{utils.gems_log_prefix(flag_gems.add)} ADD" in caplog.text
    assert res_out.dtype == torch.result_type(inp, other)
    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.add
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.add is not flag_gems.ops.add,
    reason="requires the generic add implementation",
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize(
    "self_type",
    [
        "float16",
        "float32",
        "complex64",
        pytest.param("float64", marks=utils._SKIP_FP64),
        pytest.param("complex128", marks=utils._SKIP_FP64),
    ],
)
def test_add_complex_number_gradient(self_type, reverse, alpha):
    # The number takes part as a 0-dim tensor, so the gradient node of that form is built.
    device = flag_gems.device
    number = 2 - 1j
    inp = utils.randn((4, 6), dtype=getattr(torch, self_type), device=device)
    ref_inp = utils.to_reference(inp).requires_grad_()
    res_inp = inp.requires_grad_()

    ref_out = (
        torch.add(number, ref_inp, alpha=alpha)
        if reverse
        else torch.add(ref_inp, number, alpha=alpha)
    )
    res_out = (
        flag_gems.add(number, res_inp, alpha=alpha)
        if reverse
        else flag_gems.add(res_inp, number, alpha=alpha)
    )
    grad = utils.randn((4, 6), dtype=res_out.dtype, device=device)

    assert res_out.grad_fn is not None
    res_grad = torch.autograd.grad(res_out, res_inp, grad)[0]
    ref_grad = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))[0]
    assert res_grad.dtype == ref_grad.dtype
    utils.gems_assert_close(res_grad, ref_grad, res_grad.dtype)


@pytest.mark.add
@utils._SKIP_COMPLEX
@utils._SKIP_FP64
def test_add_mixed_complex_uses_result_dtype():
    # A float64 value beyond the range of the parts of a complex64: the result is complex128.
    real = torch.full((3,), 1e100, dtype=torch.float64, device=flag_gems.device)
    other = utils.randn((3,), dtype=torch.complex64, device=flag_gems.device)

    for a, b in ((real, other), (other, real)):
        res_out = flag_gems.add(a, b)
        ref_out = torch.add(utils.to_reference(a), utils.to_reference(b))

        assert res_out.dtype == torch.complex128
        utils.gems_assert_close(res_out, ref_out, res_out.dtype)
