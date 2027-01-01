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
from .accuracy_utils import (
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    gems_assert_close,
    gems_assert_equal,
    to_reference,
)


@pytest.mark.rsub
@pytest.mark.rsub_tensor
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rsub_tensor(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)

    ref_out = torch.rsub(ref_inp1, ref_inp2)
    res_out = flag_gems.rsub_tensor(inp1, inp2)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rsub
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_rsub_wide_integer():
    x = torch.tensor([-(2**42) + 3, -1, 0, 2**37 + 5])
    y = torch.tensor([7, -5, 3, -9])
    actual = flag_gems.rsub_tensor(x.to(flag_gems.device), y.to(flag_gems.device))
    gems_assert_equal(actual, torch.rsub(x, y))


@pytest.mark.rsub
@pytest.mark.rsub_scalar
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rsub_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    inp2 = 0.5

    ref_out = torch.rsub(ref_inp1, inp2)
    res_out = flag_gems.rsub_scalar(inp1, inp2)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rsub_backward
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("alpha", [0.5, 2.0])
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    and flag_gems.vendor_name != "enflame",
    reason="requires the generic rsub_tensor implementation",
)
def test_rsub_backward_tensor(shape, dtype, alpha):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1.detach()).requires_grad_()
    ref_inp2 = to_reference(inp2.detach()).requires_grad_()
    res_inp1 = inp1.detach().requires_grad_()
    res_inp2 = inp2.detach().requires_grad_()

    ref_out = torch.rsub(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.rsub_tensor(res_inp1, res_inp2, alpha=alpha)
    ref_grads = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), to_reference(grad))
    res_grads = torch.autograd.grad(res_out, (res_inp1, res_inp2), grad)
    direct_grads = flag_gems.rsub_backward(grad, alpha)

    for res_grad, direct_grad, ref_grad in zip(res_grads, direct_grads, ref_grads):
        gems_assert_close(res_grad, ref_grad, dtype)
        gems_assert_close(direct_grad, ref_grad, dtype)


@pytest.mark.rsub_backward
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.rsub_scalar is not flag_gems.ops.rsub_scalar
    and flag_gems.vendor_name != "enflame",
    reason="requires the generic rsub_scalar implementation",
)
def test_rsub_backward_scalar(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.rsub(ref_inp, 0.5, alpha=2.0)
    res_out = flag_gems.rsub_scalar(res_inp, 0.5, alpha=2.0)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)

    gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.rsub_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_rsub_backward_registered_dispatch(dtype):
    inp1 = torch.randn(
        (7, 11), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    inp2 = torch.randn(
        (7, 11), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn((7, 11), dtype=dtype, device=flag_gems.device)
    ref_inp1 = to_reference(inp1.detach()).requires_grad_()
    ref_inp2 = to_reference(inp2.detach()).requires_grad_()
    ref_grads = torch.autograd.grad(
        torch.rsub(ref_inp1, ref_inp2, alpha=0.5),
        (ref_inp1, ref_inp2),
        to_reference(grad),
    )

    missing = object()
    previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
    try:
        with torch.library._scoped_library("aten", "IMPL") as lib:
            flag_gems.only_enable(lib=lib, include=["rsub_tensor"])
            out = torch.rsub(inp1, inp2, alpha=0.5)
            if flag_gems.rsub_tensor is flag_gems.ops.rsub_tensor:
                assert "RsubTensorAutogradFunction" in type(out.grad_fn).__name__
            res_grads = torch.autograd.grad(out, (inp1, inp2), grad)
    finally:
        if previous_registrar is missing:
            del flag_gems.current_work_registrar
        else:
            flag_gems.current_work_registrar = previous_registrar

    for res_grad, ref_grad in zip(res_grads, ref_grads):
        gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.rsub_backward
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    and flag_gems.vendor_name != "enflame",
    reason="requires the generic rsub_tensor implementation",
)
def test_rsub_backward_noncontiguous(dtype):
    inp1 = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    inp2 = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    ref_inp1 = to_reference(inp1.detach()).requires_grad_()
    ref_inp2 = to_reference(inp2.detach()).requires_grad_()
    res_inp1 = inp1.detach().requires_grad_()
    res_inp2 = inp2.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.rsub(ref_inp1, ref_inp2, alpha=0.5),
        (ref_inp1, ref_inp2),
        to_reference(grad),
    )
    res_grads = torch.autograd.grad(
        flag_gems.rsub_tensor(res_inp1, res_inp2, alpha=0.5),
        (res_inp1, res_inp2),
        grad,
    )
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.rsub_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia",
    reason="ProfilerActivity.CUDA is only available on NVIDIA hardware",
)
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float32, torch.float32),
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
    ],
)
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor,
    reason="requires the generic rsub_tensor implementation",
)
def test_rsub_backward_single_kernel(dtypes):
    from torch.profiler import ProfilerActivity, profile

    inputs = tuple(
        torch.randn((64, 96), dtype=dtype, device=flag_gems.device, requires_grad=True)
        for dtype in dtypes
    )
    out = flag_gems.rsub_tensor(*inputs, alpha=0.5)
    grad = torch.randn_like(out)
    ref_inputs = tuple(
        to_reference(value.detach()).requires_grad_() for value in inputs
    )
    expected = torch.autograd.grad(
        torch.rsub(*ref_inputs, alpha=0.5), ref_inputs, to_reference(grad)
    )

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        results = torch.autograd.grad(out, inputs, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    for result, reference, dtype in zip(results, expected, dtypes):
        assert result.dtype == dtype
        gems_assert_close(result, reference, dtype)

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    kernels = [item for item in launches if "rsub_backward" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches


@pytest.mark.rsub_backward
@pytest.mark.parametrize("values", [(2049.0, -2048.0), (70000.0, -69999.0)])
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    and flag_gems.vendor_name != "enflame",
    reason="requires the generic rsub_tensor implementation",
)
def test_rsub_backward_mixed_dtype_broadcast(values):
    device = flag_gems.device
    inp = torch.zeros(1, dtype=torch.float16, device=device, requires_grad=True)
    other = torch.zeros(2, dtype=torch.float32, device=device, requires_grad=True)
    grad = torch.tensor(values, dtype=other.dtype, device=device)
    inputs = inp, other
    expected = torch.autograd.grad(torch.rsub(*inputs), inputs, grad)
    actual = torch.autograd.grad(flag_gems.rsub_tensor(*inputs), inputs, grad)
    for actual_grad, expected_grad in zip(actual, expected):
        gems_assert_equal(actual_grad, to_reference(expected_grad))


@utils._SKIP_COMPLEX
@pytest.mark.rsub
@pytest.mark.parametrize("alpha", [1, 2])
@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        pytest.param(torch.float64, marks=utils._SKIP_FP64),
        torch.int64,
    ],
)
def test_rsub_complex_number(alpha, as_tensor, shape, dtype):
    # ``1j - x`` reaches rsub with the number itself or as a 0-dim complex tensor.
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    number = 1j
    ref_inp = to_reference(inp, True)

    if as_tensor:
        other = torch.tensor(number, device=flag_gems.device)
        ref_out = torch.rsub(ref_inp, other.cpu(), alpha=alpha)
        res_out = flag_gems.rsub_tensor(inp, other, alpha=alpha)
    else:
        other = number
        ref_out = torch.rsub(ref_inp, other, alpha=alpha)
        res_out = flag_gems.rsub_scalar(inp, other, alpha=alpha)

    assert res_out.dtype == torch.result_type(inp, other)
    gems_assert_close(res_out, ref_out, res_out.dtype)


@utils._SKIP_COMPLEX
@pytest.mark.rsub
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor,
    reason="requires the generic rsub_tensor implementation",
)
@pytest.mark.parametrize("alpha", [1, 0.5])
@pytest.mark.parametrize(
    "self_type,other_type,broadcast",
    [
        ("float32", "complex64", False),
        ("complex64", "float32", False),
        ("complex64", "complex64", False),
        ("float16", "complex64", True),
        ("complex128", "complex64", True),
        pytest.param("float64", "complex64", False, marks=utils._SKIP_FP64),
        ("float32", "complex number", False),
        ("complex64", "real number", False),
        pytest.param("complex128", "real number", False, marks=utils._SKIP_FP64),
    ],
)
def test_rsub_complex_gradient(self_type, other_type, broadcast, alpha):
    # ``rsub`` falls through the Autograd key: its complex forms record the gradient themselves.
    device = flag_gems.device
    inp = utils.randn((4, 6), dtype=getattr(torch, self_type), device=device)
    ref_inp = to_reference(inp).requires_grad_()
    res_inp = inp.requires_grad_()

    if "number" in other_type:
        other = 1.5 if other_type == "real number" else 2 - 1j
        ref_out = torch.rsub(ref_inp, other, alpha=alpha)
        # ``1j - x`` reaches rsub through the dispatcher, with FlagGems registered for it.
        missing = object()
        previous_registrar = getattr(flag_gems, "current_work_registrar", missing)
        try:
            with torch.library._scoped_library("aten", "IMPL") as lib:
                flag_gems.only_enable(lib=lib, include=["rsub_scalar"])
                res_out = torch.rsub(res_inp, other, alpha=alpha)
        finally:
            if previous_registrar is missing:
                del flag_gems.current_work_registrar
            else:
                flag_gems.current_work_registrar = previous_registrar
        inputs, ref_inputs = (res_inp,), (ref_inp,)
    else:
        shape = (6,) if broadcast else (4, 6)
        other = utils.randn(shape, dtype=getattr(torch, other_type), device=device)
        ref_other = to_reference(other).requires_grad_()
        res_other = other.requires_grad_()
        ref_out = torch.rsub(ref_inp, ref_other, alpha=alpha)
        res_out = flag_gems.rsub_tensor(res_inp, res_other, alpha=alpha)
        inputs, ref_inputs = (res_inp, res_other), (ref_inp, ref_other)

    grad = utils.randn((4, 6), dtype=res_out.dtype, device=device)

    assert res_out.grad_fn is not None
    res_grads = torch.autograd.grad(res_out, inputs, grad)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, to_reference(grad))
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        assert res_grad.dtype == ref_grad.dtype
        gems_assert_close(res_grad, ref_grad, res_grad.dtype)


@utils._SKIP_COMPLEX
@utils._SKIP_FP64
@pytest.mark.rsub
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor,
    reason="requires the generic rsub_tensor implementation",
)
def test_rsub_mixed_complex_uses_result_dtype():
    # A float64 value beyond the range of the parts of a complex64: the result is complex128.
    inp = torch.full((3,), 1e100, dtype=torch.float64, device=flag_gems.device)
    other = utils.randn((3,), dtype=torch.complex64, device=flag_gems.device)

    res_out = flag_gems.rsub_tensor(inp, other)
    ref_out = torch.rsub(to_reference(inp), to_reference(other))

    assert res_out.dtype == torch.complex128
    gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.rsub
@pytest.mark.rsub_tensor
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor,
    reason="requires the generic rsub_tensor implementation",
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
    "operand_types", ["complex_complex", "complex_real", "real_complex"]
)
@pytest.mark.parametrize("alpha", [1j, 0.5 + 0.5j])
def test_rsub_tensor_complex_alpha(
    shape_a, shape_b, dtype, operand_types, alpha, caplog
):
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float16
    if operand_types == "complex_complex":
        inp = utils.randn(shape_a, dtype=dtype, device=flag_gems.device)
        other = utils.randn(shape_b, dtype=dtype, device=flag_gems.device)
    elif operand_types == "complex_real":
        inp = utils.randn(shape_a, dtype=dtype, device=flag_gems.device)
        other = torch.randn(shape_b, dtype=real_dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape_a, dtype=real_dtype, device=flag_gems.device)
        other = utils.randn(shape_b, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_other = utils.to_reference(other, True)

    ref_out = torch.rsub(ref_inp, ref_other, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.rsub_tensor)):
        res_out = flag_gems.rsub_tensor(inp, other, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.rsub_tensor)} RSUB_TENSOR" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.rsub
@pytest.mark.rsub_scalar
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.rsub_scalar is not flag_gems.ops.rsub_scalar,
    reason="requires the generic rsub_scalar implementation",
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
@pytest.mark.parametrize("other", [2, 2.5, 1.5 - 0.5j])
@pytest.mark.parametrize("alpha", [1j, 0.5 + 0.5j])
def test_rsub_scalar_complex_alpha(dtype, other, alpha, caplog):
    inp = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    expected_dtype = torch.result_type(torch.empty((), dtype=dtype), other)

    ref_out = torch.rsub(ref_inp, other, alpha=alpha)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.rsub_scalar)):
        res_out = flag_gems.rsub_scalar(inp, other, alpha=alpha)

    assert f"{utils.gems_log_prefix(flag_gems.rsub_scalar)} RSUB_SCALAR" in caplog.text
    utils.gems_assert_close(res_out, ref_out, expected_dtype)


@pytest.mark.rsub
@pytest.mark.rsub_tensor
@pytest.mark.rsub_scalar
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    or flag_gems.rsub_scalar is not flag_gems.ops.rsub_scalar,
    reason="requires the generic rsub implementation",
)
def test_rsub_rejects_complex_alpha_for_real_tensors():
    inp = torch.randn((4, 6), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="alpha must not be complex"):
        flag_gems.rsub_tensor(inp, inp, alpha=1j)
    with pytest.raises(RuntimeError, match="alpha must not be complex"):
        flag_gems.rsub_scalar(inp, 2.0, alpha=1j)


@pytest.mark.rsub
@pytest.mark.rsub_tensor
@pytest.mark.rsub_scalar
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    or flag_gems.rsub_scalar is not flag_gems.ops.rsub_scalar,
    reason="requires the generic rsub implementation",
)
def test_rsub_rejects_boolean_alpha_for_complex_tensors():
    inp = utils.randn((4, 6), dtype=torch.complex64, device=flag_gems.device)
    with pytest.raises(
        RuntimeError, match="Boolean alpha only supported for Boolean results"
    ):
        flag_gems.rsub_tensor(inp, inp, alpha=True)
    with pytest.raises(
        RuntimeError, match="Boolean alpha only supported for Boolean results"
    ):
        flag_gems.rsub_scalar(inp, 2.0, alpha=True)


@pytest.mark.rsub_backward
@utils._SKIP_COMPLEX
@pytest.mark.skipif(
    flag_gems.rsub_tensor is not flag_gems.ops.rsub_tensor
    or flag_gems.rsub_scalar is not flag_gems.ops.rsub_scalar,
    reason="requires the generic rsub implementation",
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
@pytest.mark.parametrize("alpha", [1j, 0.5 + 0.5j])
def test_rsub_backward_complex_alpha(dtype, alpha, caplog):
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex32:
        pytest.skip(
            "Native torch_gcu complex32 rsub autograd reference aborts on device"
        )
    inp = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    other = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    grad = utils.randn((4, 6), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_other = utils.to_reference(other.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()
    res_other = other.detach().requires_grad_()

    ref_grads = torch.autograd.grad(
        torch.rsub(ref_inp, ref_other, alpha=alpha),
        (ref_inp, ref_other),
        utils.to_reference(grad),
    )
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.rsub_tensor)):
        res_out = flag_gems.rsub_tensor(res_inp, res_other, alpha=alpha)
        res_grads = torch.autograd.grad(res_out, (res_inp, res_other), grad)

    assert f"{utils.gems_log_prefix(flag_gems.rsub_tensor)} RSUB_TENSOR" in caplog.text
    for res_grad, ref_grad in zip(res_grads, ref_grads):
        utils.gems_assert_close(res_grad, ref_grad, dtype)

    scalar = 1.5 - 0.5j
    ref_scalar_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_scalar_inp = inp.detach().requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.rsub(ref_scalar_inp, scalar, alpha=alpha),
        ref_scalar_inp,
        utils.to_reference(grad),
    )
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.rsub_scalar)):
        res_scalar_out = flag_gems.rsub_scalar(res_scalar_inp, scalar, alpha=alpha)
        (res_grad,) = torch.autograd.grad(res_scalar_out, res_scalar_inp, grad)

    assert f"{utils.gems_log_prefix(flag_gems.rsub_scalar)} RSUB_SCALAR" in caplog.text
    utils.gems_assert_close(res_grad, ref_grad, dtype)
