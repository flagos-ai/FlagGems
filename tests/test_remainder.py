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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend remainder tests are tracked in the Ascend daily blacklist",
)


def replace_zeros(inp):
    return torch.where(inp == 0, 1, inp)


@pytest.mark.remainder
@pytest.mark.remainder_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_remainder(shape, dtype):
    inp1 = torch.randint(
        torch.iinfo(dtype).min,
        torch.iinfo(dtype).max,
        shape,
        dtype=dtype,
        device="cpu",
    ).to(flag_gems.device)
    inp2 = torch.randint(
        torch.iinfo(dtype).min,
        torch.iinfo(dtype).max,
        shape,
        dtype=dtype,
        device="cpu",
    ).to(flag_gems.device)

    inp1 = replace_zeros(inp1)
    inp2 = replace_zeros(inp2)

    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = ref_inp1 % ref_inp2
    res_out = flag_gems.remainder(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)

    for d in inp2.flatten()[:2]:
        d = d.item()
        ref_out = ref_inp1 % d
        res_out = flag_gems.remainder(inp1, d)
        utils.gems_assert_equal(res_out, ref_out)

        ref_out = d % ref_inp1
        res_out = flag_gems.remainder(d, inp1)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.remainder_
@pytest.mark.remainder_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_remainder_(shape, dtype):
    inp1 = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    inp2 = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    inp1 = replace_zeros(inp1.clone())
    inp2 = replace_zeros(inp2)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = ref_inp1.remainder_(ref_inp2)

    res_out = flag_gems.remainder_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)

    ref_inp1 = utils.to_reference(inp1.clone(), False)
    for d in inp2.flatten()[:2]:
        d = d.item()
        ref_out = ref_inp1.remainder_(d)

        res_out = flag_gems.remainder_(inp1, d)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.remainder_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.parametrize("scalar", [7, -7])
def test_remainder_scalar(shape, dtype, scalar):
    inp = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    ref_out = torch.remainder(ref_inp, scalar)

    res_out = flag_gems.remainder(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.remainder_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_remainder_scalar_(shape, dtype):
    inp = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    scalar = (
        torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            (1,),
            dtype=dtype,
            device="cpu",
        )
        .to(flag_gems.device)
        .item()
    )

    if scalar == 0:
        scalar = 1

    ref_inp = utils.to_reference(inp.clone(), False)
    ref_out = ref_inp.remainder_(scalar)

    res_out = flag_gems.remainder_(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.remainder_scalar_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_remainder_scalar_tensor(shape, dtype):
    inp = torch.randint(
        torch.iinfo(dtype).min,
        torch.iinfo(dtype).max,
        shape,
        dtype=dtype,
        device="cpu",
    ).to(flag_gems.device)

    inp = replace_zeros(inp)

    ref_inp = utils.to_reference(inp, False)

    scalar = 7
    ref_out = torch.remainder(torch.tensor(scalar, dtype=dtype), ref_inp)
    res_out = flag_gems.remainder(scalar, inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.5
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.remainder(ref_inp, ref_other),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.remainder(res_inp, res_other),
        (res_inp, res_other),
        grad,
    )
    direct_grads = flag_gems.remainder_backward(grad, inp, other)

    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)
    for result, reference in zip(direct_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward_scalar(dtype):
    inp = torch.randn((31, 47), dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    (ref_grad,) = torch.autograd.grad(
        torch.remainder(ref_inp, -1.75), ref_inp, utils.to_reference(grad)
    )
    (res_grad,) = torch.autograd.grad(
        flag_gems.remainder(res_inp, -1.75), res_inp, grad
    )
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_remainder_backward_registered_dispatch(dtype):
    inp = torch.randn(
        (64, 64), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    other = (
        torch.rand((64, 64), dtype=dtype, device=flag_gems.device) + 0.5
    ).requires_grad_()
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    ref_grads = torch.autograd.grad(
        torch.remainder(ref_inp, ref_other),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )

    missing = object()
    previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
    try:
        with torch.library._scoped_library("aten", "IMPL") as lib:
            flag_gems.only_enable(lib=lib, include=["remainder"])
            out = torch.remainder(inp, other)
            if flag_gems.remainder is flag_gems.ops.remainder:
                assert "RemainderFunction" in type(out.grad_fn).__name__
            res_grads = torch.autograd.grad(out, (inp, other), grad)
    finally:
        if previous_registrar is missing:
            del flag_gems.current_work_registrar
        else:
            flag_gems.current_work_registrar = previous_registrar

    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,other_shape",
    [((8, 7, 5), (5,)), ((8, 7, 5), (1, 7, 1)), ((1, 7, 5), (8, 1, 5))],
)
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward_broadcast(shape, other_shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    other = torch.rand(other_shape, dtype=dtype, device=flag_gems.device) + 0.5
    grad = torch.randn_like(inp + other)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.remainder(ref_inp, ref_other),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.remainder(res_inp, res_other),
        (res_inp, res_other),
        grad,
    )
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("required_input", [0, 1])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward_selective(required_input, dtype):
    inp = torch.randn((17, 29), dtype=dtype, device=flag_gems.device)
    other = torch.rand((17, 29), dtype=dtype, device=flag_gems.device) + 0.5
    values = [inp, other]
    values[required_input].requires_grad_()
    refs = [utils.to_reference(value.detach()) for value in values]
    refs[required_input].requires_grad_()
    grad = torch.randn_like(inp)

    (ref_grad,) = torch.autograd.grad(
        torch.remainder(*refs), refs[required_input], utils.to_reference(grad)
    )
    (res_grad,) = torch.autograd.grad(
        flag_gems.remainder(*values), values[required_input], grad
    )
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.remainder_backward
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward_mixed_dtype():
    inp = torch.randint(-8, 8, (17, 29), dtype=torch.int32, device=flag_gems.device)
    other = (
        torch.rand((17, 29), dtype=torch.float32, device=flag_gems.device) + 0.5
    ).requires_grad_()
    grad = torch.randn_like(other)
    ref_inp = utils.to_reference(inp)
    ref_other = utils.to_reference(other.detach()).requires_grad_()

    (ref_grad,) = torch.autograd.grad(
        torch.remainder(ref_inp, ref_other), ref_other, utils.to_reference(grad)
    )
    (res_grad,) = torch.autograd.grad(flag_gems.remainder(inp, other), other, grad)
    utils.gems_assert_close(res_grad, ref_grad, torch.float32)


@pytest.mark.remainder_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
def test_remainder_backward_noncontiguous(dtype):
    inp = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()
    other = (torch.rand((47, 31), dtype=dtype, device=flag_gems.device) + 0.5).t()
    grad = torch.randn((47, 31), dtype=dtype, device=flag_gems.device).t()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.remainder(ref_inp, ref_other),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.remainder(res_inp, res_other),
        (res_inp, res_other),
        grad,
    )
    for result, reference in zip(res_grads, ref_grads):
        utils.gems_assert_close(result, reference, dtype)


@pytest.mark.remainder_backward
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="ProfilerActivity.CUDA is only available on NVIDIA hardware",
)
def test_remainder_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn(
        (64, 129), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    other = (
        torch.rand((64, 129), dtype=torch.float32, device=flag_gems.device) + 0.5
    ).requires_grad_()
    grad = torch.randn_like(inp)
    out = flag_gems.remainder(inp, other)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, (inp, other), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "remainder_backward" in item[0].lower()]
    assert len(backward) == 1 and backward[0][1] == 1, launches


@pytest.mark.remainder_backward
@pytest.mark.parametrize("divisor_value", [0.1, -0.1])
def test_remainder_backward_fp32_rounded_quotient(divisor_value):
    dividend = torch.tensor([0.7], dtype=torch.float32, device=flag_gems.device)
    divisor = torch.tensor(
        [divisor_value], dtype=torch.float32, device=flag_gems.device
    )
    # A rounded FP32 division gives 7. ATen floor division gives 6.
    _, actual = flag_gems.remainder_backward(
        torch.ones_like(dividend), dividend, divisor
    )
    expected = -torch.floor_divide(dividend.cpu(), divisor.cpu())
    utils.gems_assert_equal(actual, expected)


@pytest.mark.remainder_backward
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
@pytest.mark.parametrize(("dividend", "divisor"), [(1.99999999, 1.0), (1.0, -2.0)])
def test_remainder_backward_fp64_floor_boundary(dividend, divisor):
    a = torch.tensor(
        [dividend], device=flag_gems.device, dtype=torch.float64, requires_grad=True
    )
    b = torch.full_like(a, divisor, requires_grad=True)
    actual = flag_gems.remainder_backward(torch.ones_like(a), a, b)
    expected = torch.autograd.grad(torch.remainder(a, b).sum(), (a, b))
    for result, reference in zip(actual, expected):
        utils.gems_assert_equal(result, utils.to_reference(reference))


@pytest.mark.remainder
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.floor_divide
@pytest.mark.parametrize("capturing", [False, True])
def test_evas_remainder_wide_integer(monkeypatch, capturing):
    monkeypatch.setattr(torch.lpu, "is_current_stream_capturing", lambda: capturing)
    x = torch.tensor([-(2**42) + 3, -1, 0, 2**37 + 5])
    y = torch.tensor([7, -5, 3, -9])
    a, b = x.to(flag_gems.device), y.to(flag_gems.device)
    utils.gems_assert_equal(flag_gems.remainder(a, b), torch.remainder(x, y))
    utils.gems_assert_equal(flag_gems.floor_divide(a, b), torch.floor_divide(x, y))


@pytest.mark.remainder
@pytest.mark.remainder_tensor
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
@pytest.mark.parametrize("order", ["tensor_first", "scalar_first"])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_remainder_cpu_0dim_tensor(order, dtype):
    """A 0-dim CPU tensor is a legal scalar operand of a device tensor."""
    inp = torch.tensor(
        [[-2.5, -0.75, 0.5], [1.25, 2.75, -3.5]],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(2.0, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp)
    ref_other = utils.to_reference(other)
    if order == "tensor_first":
        ref_out = torch.remainder(ref_inp, ref_other)
        res_out = flag_gems.remainder(inp, other)
    else:
        ref_out = torch.remainder(ref_other, ref_inp)
        res_out = flag_gems.remainder(other, inp)

    assert res_out.device == inp.device
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.remainder_
@pytest.mark.remainder_tensor_
@pytest.mark.skipif(
    flag_gems.remainder_ is not flag_gems.ops.remainder_,
    reason="requires the generic remainder_ implementation",
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_remainder__cpu_0dim_tensor(dtype):
    inp = torch.tensor(
        [[-2.5, -0.75, 0.5], [1.25, 2.75, -3.5]],
        dtype=dtype,
        device=flag_gems.device,
    )
    other = torch.tensor(1.5, dtype=dtype)  # CPU, 0-dim
    assert other.device.type == "cpu" and other.ndim == 0

    ref_inp = utils.to_reference(inp.clone())
    ref_other = utils.to_reference(other)

    ref_inp.remainder_(ref_other)
    res_out = flag_gems.remainder_(inp, other)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_inp, dtype)


@pytest.mark.remainder_backward
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder,
    reason="requires the generic remainder implementation",
)
@pytest.mark.parametrize("order", ["tensor_first", "scalar_first"])
def test_remainder_cpu_0dim_tensor_autograd(order):
    inp = torch.tensor(
        [[-2.25, -0.75, 0.75], [1.25, 2.75, -3.25]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    other = torch.tensor(1.5, dtype=torch.float32)  # CPU, 0-dim
    grad = torch.randn((2, 3), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = other.detach().clone().requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().clone().requires_grad_()

    if order == "tensor_first":
        ref_out = torch.remainder(ref_inp, ref_other)
        res_out = flag_gems.remainder(res_inp, res_other)
    else:
        ref_out = torch.remainder(ref_other, ref_inp)
        res_out = flag_gems.remainder(res_other, res_inp)

    ref_grads = torch.autograd.grad(
        ref_out, (ref_inp, ref_other), utils.to_reference(grad)
    )
    res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)
    assert res_grads[0].device == inp.device
    assert res_grads[1].device.type == "cpu"
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        utils.gems_assert_close(res_grad, ref_grad, torch.float32)


@pytest.mark.remainder
@pytest.mark.remainder_
@pytest.mark.skipif(
    flag_gems.remainder is not flag_gems.ops.remainder
    or flag_gems.remainder_ is not flag_gems.ops.remainder_,
    reason="requires the generic remainder implementation",
)
def test_remainder_cross_device_guards():
    a = torch.ones(2, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.remainder(a, torch.ones(2))

    destination = torch.tensor(3.0)
    other = torch.ones((), device=flag_gems.device)
    with pytest.raises(RuntimeError, match="same device"):
        flag_gems.remainder_(destination, other)
    utils.gems_assert_equal(destination, torch.tensor(3.0))
