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


@pytest.mark.masked_fill
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value_type", ["tensor", "scalar_tensor", "scalar"])
def test_masked_fill(shape, dtype, threshold, value_type):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    if value_type == "tensor":
        # Keep the value a 0-dim tensor (the .Tensor overload), but match the
        # input dtype: the on-device reference (native torch.masked_fill on XPU)
        # rejects a mismatched dtype ("data type not matched! kint64/kfloat16").
        value = torch.tensor(1024, dtype=dtype, device=flag_gems.device)
    elif value_type == "scalar_tensor":
        value = torch.scalar_tensor(1024, dtype=dtype, device=flag_gems.device)
    else:
        value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    if torch.is_tensor(value):
        ref_out = torch.masked_fill(ref_inp, ref_mask, utils.to_reference(value))
    else:
        ref_out = torch.masked_fill(ref_inp, ref_mask, value)
    res_out = flag_gems.masked_fill(inp, mask, value)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_fill_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value_type", ["tensor", "scalar_tensor", "scalar"])
def test_masked_fill_(shape, dtype, threshold, value_type):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    if value_type == "tensor":
        # Match the input dtype for the same reason as in ``test_masked_fill``:
        # the on-device reference rejects a mismatched value dtype.
        value = torch.tensor(1024, dtype=dtype, device=flag_gems.device)
    elif value_type == "scalar_tensor":
        value = torch.scalar_tensor(1024, dtype=dtype, device=flag_gems.device)
    else:
        value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    if torch.is_tensor(value):
        ref_inp.masked_fill_(ref_mask, utils.to_reference(value))
    else:
        ref_inp.masked_fill_(ref_mask, value)
    flag_gems.masked_fill_(inp, mask, value)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.masked_fill_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
def test_masked_fill_scalar(shape, dtype, threshold):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    value = 1024

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_out = torch.masked_fill(ref_inp, ref_mask, value)
    res_out = flag_gems.masked_fill(inp, mask, value)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_fill_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("value", [1024, -512, 0.5, -0.25])
def test_masked_fill_scalar_(shape, dtype, threshold, value):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_inp.masked_fill_(ref_mask, value)
    flag_gems.masked_fill_(inp, mask, value)

    utils.gems_assert_equal(inp, ref_inp)


def _backward_mask(shape, dtype, mode, device, threshold=0.3):
    """Build the boolean mask used by the masked_fill backward tests."""
    if mode == "all_true":
        return torch.ones(shape, dtype=torch.bool, device=device)
    if mode == "all_false":
        return torch.zeros(shape, dtype=torch.bool, device=device)
    return torch.randn(shape, dtype=dtype, device=device) < threshold


@pytest.mark.masked_fill_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mask_mode", ["random", "all_true", "all_false"])
@pytest.mark.parametrize("value_type", ["scalar", "tensor"])
def test_masked_fill_backward_input(shape, dtype, mask_mode, value_type):
    """Gradient of ``input``: zero on masked positions, unchanged elsewhere."""
    device = flag_gems.device
    inp = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
    mask = _backward_mask(shape, dtype, mask_mode, device)
    if value_type == "tensor":
        value = torch.tensor(1024, dtype=dtype, device=device)
    else:
        value = 1024

    ref_inp = utils.to_reference(inp.detach().clone()).requires_grad_(True)
    ref_mask = utils.to_reference(mask)
    if torch.is_tensor(value):
        ref_value = utils.to_reference(value.detach().clone())
    else:
        ref_value = value

    res_out = flag_gems.masked_fill(inp, mask, value)
    ref_out = torch.masked_fill(ref_inp, ref_mask, ref_value)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad)

    (res_grad,) = torch.autograd.grad(res_out, (inp,), out_grad)
    (ref_grad,) = torch.autograd.grad(ref_out, (ref_inp,), ref_out_grad)

    utils.gems_assert_close(res_grad, ref_grad, dtype)


def _assert_value_grad_close(res, ref, dtype, grad_scale):
    """Compare the 0-dim gradient of a broadcast ``value``.

    The value gradient is a masked reduction, so the two sides accumulate the
    selected elements in float32 in a different order (ATen's tree reduction
    versus the two-stage Triton reduction) and cannot be bitwise equal. The
    tolerance therefore combines the dtype resolution with a rounding
    allowance that grows with ``sum(|grad_output|)``: ``256 * eps_float32`` of
    that magnitude covers the reduction ordering, while an actually wrong
    reduction (a missing mask, a doubled value, a wrong element count) still
    differs by a large multiple of it, or by more than the dtype resolution
    relative to ``|ref|``.
    """
    assert res.dtype == dtype
    ref_t = utils.to_reference(ref)
    assert res.shape == ref_t.shape == ()
    eps = torch.finfo(torch.float32).eps
    atol = 256.0 * eps * float(grad_scale) + 1e-5 * float(ref_t.abs().item())
    utils.gems_assert_close(res, ref_t, dtype, atol=atol)


@pytest.mark.masked_fill_backward
@pytest.mark.filterwarnings(
    "ignore:Converting a tensor with requires_grad=True to a scalar"
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mask_mode", ["random", "all_true", "all_false"])
@pytest.mark.parametrize("grad_inputs", ["both", "value_only"])
def test_masked_fill_backward_tensor_value(shape, dtype, mask_mode, grad_inputs):
    """Differentiable 0-dim ``value``: masked gradients are summed."""
    device = flag_gems.device
    inp = torch.randn(shape, dtype=dtype, device=device)
    if grad_inputs == "both":
        inp.requires_grad_(True)
    mask = _backward_mask(shape, dtype, mask_mode, device)
    value = torch.tensor(1024, dtype=dtype, device=device, requires_grad=True)

    ref_inp = utils.to_reference(inp.detach().clone())
    if grad_inputs == "both":
        ref_inp.requires_grad_(True)
    ref_mask = utils.to_reference(mask)
    ref_value = utils.to_reference(value.detach().clone()).requires_grad_(True)

    res_out = flag_gems.masked_fill(inp, mask, value)
    ref_out = torch.masked_fill(ref_inp, ref_mask, ref_value)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad)

    if grad_inputs == "both":
        res_in_grad, res_value_grad = torch.autograd.grad(
            res_out, (inp, value), out_grad
        )
        ref_in_grad, ref_value_grad = torch.autograd.grad(
            ref_out, (ref_inp, ref_value), ref_out_grad
        )
        utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
    else:
        (res_value_grad,) = torch.autograd.grad(res_out, (value,), out_grad)
        (ref_value_grad,) = torch.autograd.grad(ref_out, (ref_value,), ref_out_grad)

    if mask_mode == "all_false":
        # Nothing is selected, so the broadcast value receives exactly zero.
        assert res_value_grad.item() == 0.0
    _assert_value_grad_close(
        res_value_grad, ref_value_grad, dtype, out_grad.abs().double().sum()
    )


@pytest.mark.masked_fill_backward
@pytest.mark.filterwarnings(
    "ignore:Converting a tensor with requires_grad=True to a scalar"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mask_shape", [(64, 1), (1, 512), (512,)])
def test_masked_fill_backward_broadcast_mask(dtype, mask_shape):
    """A mask broadcast over the input keeps the same masked-sum semantics."""
    device = flag_gems.device
    shape = (64, 512)
    inp = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
    mask = torch.randn(mask_shape, dtype=dtype, device=device) < 0.3
    value = torch.tensor(-512, dtype=dtype, device=device, requires_grad=True)

    ref_inp = utils.to_reference(inp.detach().clone()).requires_grad_(True)
    ref_mask = utils.to_reference(mask)
    ref_value = utils.to_reference(value.detach().clone()).requires_grad_(True)

    res_out = flag_gems.masked_fill(inp, mask, value)
    ref_out = torch.masked_fill(ref_inp, ref_mask, ref_value)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad)

    res_in_grad, res_value_grad = torch.autograd.grad(res_out, (inp, value), out_grad)
    ref_in_grad, ref_value_grad = torch.autograd.grad(
        ref_out, (ref_inp, ref_value), ref_out_grad
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
    _assert_value_grad_close(
        res_value_grad, ref_value_grad, dtype, out_grad.abs().double().sum()
    )


@pytest.mark.masked_fill_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_masked_fill_backward_non_contiguous(dtype):
    """Non-contiguous inputs must produce the same gradients."""
    device = flag_gems.device
    base = torch.randn((128, 64), dtype=dtype, device=device)
    inp = base.t()
    assert not inp.is_contiguous()
    inp.requires_grad_(True)
    mask = torch.randn(inp.shape, dtype=dtype, device=device) < 0.3
    value = 1024

    ref_base = utils.to_reference(base.detach().clone())
    ref_inp = ref_base.t().requires_grad_(True)
    assert not ref_inp.is_contiguous()
    ref_mask = utils.to_reference(mask)

    res_out = flag_gems.masked_fill(inp, mask, value)
    ref_out = torch.masked_fill(ref_inp, ref_mask, value)

    out_grad = torch.randn_like(res_out)
    ref_out_grad = utils.to_reference(out_grad)

    (res_grad,) = torch.autograd.grad(res_out, (inp,), out_grad)
    (ref_grad,) = torch.autograd.grad(ref_out, (ref_inp,), ref_out_grad)

    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.masked_fill_backward
@pytest.mark.parametrize("selected", [False, True])
def test_masked_fill_backward_device_scalar(selected):
    inp = torch.tensor(2.0, device=flag_gems.device, requires_grad=True)
    value = torch.tensor(3.0, device=flag_gems.device, requires_grad=True)
    mask = torch.tensor(selected, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_(True)
    ref_value = utils.to_reference(value.detach()).requires_grad_(True)
    ref = torch.masked_fill(ref_inp, utils.to_reference(mask), ref_value)
    actual = flag_gems.masked_fill(inp, mask, value)
    utils.gems_assert_equal(actual, ref)
    expected = torch.autograd.grad(ref, (ref_inp, ref_value))
    result = torch.autograd.grad(actual, (inp, value))
    for grad, ref_grad in zip(result, expected):
        utils.gems_assert_equal(grad, ref_grad)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize(
    "data,mask_data",
    [
        ([[2.0, 3.0, 4.0]], [[True], [False]]),
        (5.0, [True, False]),
    ],
)
def test_metax_masked_fill_broadcast_expands_input(data, mask_data):
    inp = torch.tensor(data, device=flag_gems.device)
    mask = torch.tensor(mask_data, device=flag_gems.device)
    original = utils.to_reference(inp).clone()
    expected = original.masked_fill(utils.to_reference(mask), 0.0)
    actual = flag_gems.masked_fill(inp, mask, 0.0)
    assert actual.device == inp.device
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(inp, original)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize("fill", [False, True])
def test_metax_masked_fill_broadcast_flat_mask(method, fill):
    """A (S, 1) broadcast mask must be honored, not read as a flat buffer (#7062).

    The old MetaX kernel expanded the mask to (S, H) and indexed it linearly,
    reading past the S-element mask storage. For an all-False mask that
    silently filled untouched elements; large shapes triggered an illegal
    memory access (ATU fault).
    """
    S, H = 64, 256
    inp = torch.randn(S, H, device=flag_gems.device, dtype=torch.float16)
    rows = torch.arange(S, device=flag_gems.device)
    row_mask = (rows % 2 == 0) if fill else (rows >= S)
    mask = row_mask.unsqueeze(-1)  # (S, 1) bool -> broadcast to (S, H)

    ref_inp = utils.to_reference(inp)
    original = ref_inp.clone()
    expected = getattr(ref_inp, method)(utils.to_reference(mask), 0.0)
    actual_inp = inp.clone()
    result = getattr(flag_gems, method)(actual_inp, mask, 0.0)

    utils.gems_assert_equal(result, expected)
    if method == "masked_fill_":
        assert result is actual_inp
    else:
        utils.gems_assert_equal(actual_inp, original)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize(
    "dtype,data,value",
    [
        (torch.int64, [12345678912345, 12345678912345], 0.5),
        (torch.bool, [False, False], 0.5),
        (torch.float64, [2.0, 3.00000000001], 2.00000000001),
        (torch.complex64, [2 + 3j, 5 + 7j], 0.5 + 3j),
    ],
)
def test_metax_masked_fill_preserves_dtype_precision(method, dtype, data, value):
    inp = torch.tensor(data, dtype=dtype, device=flag_gems.device)
    mask = torch.tensor([True, False], device=flag_gems.device)
    baseline = utils.to_reference(inp).clone()
    expected = getattr(baseline, method)(utils.to_reference(mask), value)
    actual = getattr(flag_gems, method)(inp, mask, value)
    assert actual.device == inp.device
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(inp, baseline)


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX regression")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize(
    "mask_dtype,value,message",
    [
        (torch.int32, 1.0, "boolean"),
        (torch.bool, 1e10, "overflow"),
    ],
)
def test_metax_masked_fill_rejects_invalid_arguments(
    method, mask_dtype, value, message
):
    inp = torch.tensor([2.0, 3.0], dtype=torch.float16, device=flag_gems.device)
    mask = torch.tensor([1, 0], dtype=mask_dtype, device=flag_gems.device)
    with pytest.raises(RuntimeError, match=message):
        getattr(flag_gems, method)(inp, mask, value)


@pytest.mark.masked_fill
@pytest.mark.parametrize("value_kind", ["scalar", "device_tensor"])
@pytest.mark.parametrize("shape", [(), (1, 3)])
def test_masked_fill_mutual_broadcast_and_wide_values(shape, value_kind):
    source = torch.full(shape, 2**53 + 1, dtype=torch.int64)
    mask_cpu = torch.tensor([[True], [False]])
    x, mask = source.to(flag_gems.device), mask_cpu.to(flag_gems.device)
    value = -1 if value_kind == "scalar" else torch.tensor(-1, device=x.device)
    actual = flag_gems.masked_fill(x, mask, value)
    utils.gems_assert_close(
        actual.cpu(), source.masked_fill(mask_cpu, -1), source.dtype, atol=0
    )
    utils.gems_assert_equal(x.cpu(), source)
    assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()


@pytest.mark.masked_fill
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex64, torch.complex128])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="BiShengIR hivm.hir.vbrc does not support float64/complex in masked_fill on Ascend",
)
def test_masked_fill_precise_scalar_and_complex(dtype):
    if (
        dtype in (torch.float64, torch.complex128)
        and flag_gems.vendor_name == "mthreads"
    ):
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if (
        dtype in (torch.float64, torch.complex128)
        and flag_gems.vendor_name == "enflame"
    ):
        pytest.skip(
            "enflame GCU400 has no native FP64 arithmetic; "
            "device transfer narrows Double to Float so exact FP64 fill is unreachable"
        )
    value = 1.0000000000001 if not dtype.is_complex else 1.0000000000001 + 2j
    source = torch.tensor([3, 4, 5], dtype=dtype)
    mask_cpu = torch.tensor([True, False, True])
    actual = flag_gems.masked_fill(
        source.to(flag_gems.device), mask_cpu.to(flag_gems.device), value
    )
    utils.gems_assert_equal(actual.cpu(), source.masked_fill(mask_cpu, value))


@pytest.mark.masked_fill_
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill_ override copies non-contiguous views",
)
def test_masked_fill_inplace_view_preserves_outside_storage():
    backing = torch.arange(24, dtype=torch.int64).reshape(4, 6)
    expected = backing.clone()
    expected[:, ::2].masked_fill_(torch.tensor([[True, False, True]]), 2**53 + 1)
    device_backing = backing.to(flag_gems.device)
    view = device_backing[:, ::2]
    actual = flag_gems.masked_fill_(
        view, torch.tensor([[True, False, True]], device=view.device), 2**53 + 1
    )
    assert actual is view
    utils.gems_assert_close(device_backing.cpu(), expected, expected.dtype, atol=0)
    with pytest.raises(RuntimeError):
        flag_gems.masked_fill_(
            view[:1], torch.ones((4, 1), device=view.device, dtype=torch.bool), 0
        )


@pytest.mark.masked_fill
@pytest.mark.skipif(flag_gems.device != "cuda", reason="CUDA Graph regression")
def test_masked_fill_graph_reads_changed_scalar_and_mask():
    x = torch.tensor(7, dtype=torch.int64, device=flag_gems.device)
    mask = torch.tensor(False, device=x.device)
    value = torch.tensor(2**53 + 1, dtype=x.dtype, device=x.device)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            flag_gems.masked_fill(x, mask, value)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flag_gems.masked_fill(x, mask, value)
    mask.fill_(True)
    value.fill_(2**53 + 3)
    graph.replay()
    utils.gems_assert_close(out.cpu(), torch.tensor(2**53 + 3), torch.int64, atol=0)
    mask.fill_(False)
    x.fill_(11)
    graph.replay()
    utils.gems_assert_close(out.cpu(), torch.tensor(11), torch.int64, atol=0)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize(
    "dtype,value_dtype,value",
    [
        (torch.float16, torch.float32, 70000.0),
        (torch.int8, torch.int16, 128),
        (torch.uint8, torch.float32, -1.0),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_tensor_checked_conversion_before_writes(
    method, selected, dtype, value_dtype, value
):
    source = torch.tensor([1, 2], dtype=dtype)
    mask_cpu = torch.tensor([selected, selected])
    value_cpu = torch.tensor(value, dtype=value_dtype)
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(source.clone(), method)(mask_cpu, value_cpu)
    x = source.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(flag_gems, method)(x, mask_cpu.to(x.device), value_cpu.to(x.device))
    utils.gems_assert_equal(x.cpu(), source)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.skipif(not utils.fp64_is_supported, reason="requires FP64 scalar support")
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_fp64_scalar_overflow_checked(method):
    source = torch.ones(2, dtype=torch.float32)
    value_cpu = torch.tensor(1e40, dtype=torch.float64)
    mask_cpu = torch.tensor([True, False])
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(source.clone(), method)(mask_cpu, value_cpu)
    x = source.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(flag_gems, method)(x, mask_cpu.to(x.device), value_cpu.to(x.device))
    utils.gems_assert_equal(x.cpu(), source)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.parametrize(
    "dtype,value_dtype,value",
    [
        (torch.float32, torch.complex64, 3 + 0j),
        (torch.int8, torch.float32, 3.5),
        (torch.float16, torch.float32, 3.5),
        (torch.uint8, torch.int16, -1),
    ],
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_legal_tensor_checked_conversions(
    method, dtype, value_dtype, value
):
    source = torch.tensor([1, 2], dtype=dtype)
    value_cpu = torch.tensor(value, dtype=value_dtype)
    mask_cpu = torch.tensor([True, False])
    expected = getattr(source.clone(), method)(mask_cpu, value_cpu)
    x = source.to(flag_gems.device)
    actual = getattr(flag_gems, method)(
        x, mask_cpu.to(x.device), value_cpu.to(x.device)
    )
    utils.gems_assert_equal(actual.cpu(), expected)
    if method.endswith("_"):
        assert actual is x
    else:
        utils.gems_assert_equal(x.cpu(), source)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.parametrize("method", ["masked_fill", "masked_fill_"])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_negative_floating_scalar_to_uint8_rejected(method):
    source = torch.tensor([1, 2], dtype=torch.uint8)
    mask_cpu = torch.tensor([True, False])
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(source.clone(), method)(mask_cpu, -1.0)
    x = source.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(flag_gems, method)(x, mask_cpu.to(x.device), -1.0)
    utils.gems_assert_equal(x.cpu(), source)


@pytest.mark.masked_fill
@pytest.mark.masked_fill_
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("flags", ["conj", "neg", "conj_neg"])
@pytest.mark.parametrize("value_kind", ["scalar", "conj_tensor", "neg_real_tensor"])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_complex_lazy_views(inplace, flags, value_kind):
    base = torch.tensor(
        [1 + 2j, 11 + 12j, 3 - 4j, 13 + 14j, -5 + 6j, 15 + 16j],
        dtype=torch.complex64,
    )
    expected_base = base.clone()
    actual_base = base.to(flag_gems.device)

    def lazy_view(backing):
        view = backing[::2]
        if "conj" in flags:
            view = view.conj()
        if "neg" in flags:
            view = torch._neg_view(view)
        return view

    expected_input = lazy_view(expected_base)
    actual_input = lazy_view(actual_base)
    mask = torch.tensor([True, False, True])
    if value_kind == "scalar":
        ref_value, actual_value = 2 + 3j, 2 + 3j
    elif value_kind == "conj_tensor":
        ref_value = torch.tensor(2 + 3j, dtype=torch.complex64).conj()
        actual_value = torch.tensor(
            2 + 3j, dtype=torch.complex64, device=flag_gems.device
        ).conj()
    else:
        ref_value = torch._neg_view(torch.tensor(2.0))
        actual_value = torch._neg_view(torch.tensor(2.0, device=flag_gems.device))
    method = "masked_fill_" if inplace else "masked_fill"
    expected = getattr(expected_input, method)(mask, ref_value)
    actual = getattr(flag_gems, method)(
        actual_input, mask.to(flag_gems.device), actual_value
    )
    if inplace:
        assert actual is actual_input
        assert actual.is_conj() == expected.is_conj()
        assert actual.is_neg() == expected.is_neg()
    utils.gems_assert_equal(actual.resolve_conj().resolve_neg(), expected)
    utils.gems_assert_equal(actual_base, expected_base)


@pytest.mark.masked_fill_
@pytest.mark.parametrize("value_view", ["conj", "neg", "imag"])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Ascend masked_fill vendor override does not implement generic checked-conversion/complex contracts",
)
def test_masked_fill_complex_aliasing_device_scalar_is_snapshotted(value_view):
    source = torch.complex(
        torch.arange(8192, dtype=torch.float32) + 1,
        torch.arange(8192, dtype=torch.float32) + 2,
    )
    expected_base = source.clone()
    actual_base = source.to(flag_gems.device)
    expected_input, actual_input = expected_base[::2], actual_base[::2]

    def select_value(view):
        if value_view == "conj":
            return view[0].conj()
        if value_view == "neg":
            return torch._neg_view(view[0])
        return view.imag[0]

    mask = torch.arange(expected_input.numel()) % 3 != 1
    expected_input.masked_fill_(mask, select_value(expected_input))
    actual = flag_gems.masked_fill_(
        actual_input, mask.to(flag_gems.device), select_value(actual_input)
    )
    assert actual is actual_input
    utils.gems_assert_equal(actual_base, expected_base)


@pytest.mark.masked_fill_backward
def test_masked_fill_backward_mutual_broadcast():
    """Functional masked_fill supports mutual broadcast and reduces grad_input."""
    inp = torch.randn(
        (1, 3), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    mask = torch.tensor([[True], [False]], device=flag_gems.device)
    out = flag_gems.masked_fill(inp, mask, 0.0)
    assert out.shape == (2, 3)
    grad_out = torch.randn((2, 3), dtype=torch.float32, device=flag_gems.device)
    (res_grad,) = torch.autograd.grad(out, inp, grad_out)
    assert res_grad.shape == (1, 3)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_out = torch.masked_fill(ref_inp, utils.to_reference(mask), 0.0)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad_out))
    utils.gems_assert_close(res_grad, ref_grad, torch.float32)


@pytest.mark.masked_fill_backward
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 not supported")
def test_masked_fill_backward_fp64_value_grad():
    """FP64 value gradient reduction must not downcast to FP32."""
    inp = torch.zeros((2,), dtype=torch.float64, device=flag_gems.device)
    mask = torch.tensor([True, True], device=flag_gems.device)
    val = torch.tensor(
        0.0, dtype=torch.float64, device=flag_gems.device, requires_grad=True
    )
    out = flag_gems.masked_fill(inp, mask, val)
    grad_out = torch.tensor(
        [16777217.0, -16777216.0], dtype=torch.float64, device=flag_gems.device
    )
    (res_gv,) = torch.autograd.grad(out, val, grad_out)
    expected = torch.tensor(1.0, dtype=torch.float64, device=flag_gems.device)
    utils.gems_assert_close(res_gv, utils.to_reference(expected), torch.float64)


@pytest.mark.masked_fill_backward
@pytest.mark.parametrize("broadcast_mask", [False, True])
def test_masked_fill_backward_grid_stride_forced_limit(monkeypatch, broadcast_mask):
    """Grid-stride loops must cover the last tile and scalar value grad under a small grid."""
    import importlib

    mf_mod = importlib.import_module("flag_gems.ops.masked_fill")
    monkeypatch.setattr(mf_mod, "_MAX_GRID", 4)
    device = flag_gems.device
    shape = (9, 1024) if broadcast_mask else (9237,)
    inp = torch.randn(shape, dtype=torch.float32, device=device, requires_grad=True)
    mask_shape = (1024,) if broadcast_mask else shape
    mask = (torch.arange(mask_shape[0], device=device) % 3) == 0
    val = torch.tensor(1.5, dtype=torch.float32, device=device, requires_grad=True)
    grad_out = torch.randn(shape, dtype=torch.float32, device=device)

    out = flag_gems.masked_fill(inp, mask, val)
    res_gi, res_gv = torch.autograd.grad(out, (inp, val), grad_out)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_val = utils.to_reference(val.detach()).requires_grad_()
    ref_out = torch.masked_fill(ref_inp, utils.to_reference(mask), ref_val)
    ref_gi, ref_gv = torch.autograd.grad(
        ref_out, (ref_inp, ref_val), utils.to_reference(grad_out)
    )
    utils.gems_assert_close(res_gi, ref_gi, torch.float32)
    utils.gems_assert_close(
        res_gi.reshape(-1)[-64:], ref_gi.reshape(-1)[-64:], torch.float32
    )
    utils.gems_assert_close(res_gv, ref_gv, torch.float32, reduce_dim=inp.numel())


@pytest.mark.masked_fill_backward
def test_masked_fill_backward_unaligned_sliced_tensors():
    """Contiguous views with non-zero storage offsets must fall back safely."""
    device = flag_gems.device
    inp_base = torch.randn(65, dtype=torch.float32, device=device)
    mask_base = (torch.arange(65, device=device) % 3) == 0
    grad_base = torch.randn(65, dtype=torch.float32, device=device)

    inp = inp_base[1:].detach().requires_grad_(True)
    mask = mask_base[1:]
    grad_out = grad_base[1:]
    assert inp.is_contiguous() and mask.is_contiguous() and grad_out.is_contiguous()
    assert (grad_out.data_ptr() & 15) != 0 and (mask.data_ptr() & 15) != 0

    val = torch.tensor(2.0, dtype=torch.float32, device=device, requires_grad=True)
    out = flag_gems.masked_fill(inp, mask, val)
    res_gi, res_gv = torch.autograd.grad(out, (inp, val), grad_out)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_(True)
    ref_val = utils.to_reference(val.detach()).requires_grad_(True)
    ref_out = torch.masked_fill(ref_inp, utils.to_reference(mask), ref_val)
    ref_gi, ref_gv = torch.autograd.grad(
        ref_out, (ref_inp, ref_val), utils.to_reference(grad_out)
    )
    utils.gems_assert_close(res_gi, ref_gi, torch.float32)
    utils.gems_assert_close(res_gv, ref_gv, torch.float32, reduce_dim=inp.numel())


@pytest.mark.masked_fill_backward
def test_masked_fill_backward_cpu_scalar_value_device():
    """A 0-dim CPU value tensor must receive its gradient back on CPU."""
    device = flag_gems.device
    inp = torch.randn((8, 16), dtype=torch.float32, device=device, requires_grad=True)
    mask = torch.rand((8, 16), device=device) > 0.5
    val_cpu = torch.tensor(1.25, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_out = torch.randn((8, 16), dtype=torch.float32, device=device)

    out = flag_gems.masked_fill(inp, mask, val_cpu)
    res_gi, res_gv = torch.autograd.grad(out, (inp, val_cpu), grad_out)
    assert res_gv.device == torch.device("cpu")
    assert res_gv.dtype == val_cpu.dtype

    ref_inp = utils.to_reference(inp.detach()).requires_grad_(True)
    ref_val = val_cpu.detach().clone().requires_grad_(True)
    ref_out = torch.masked_fill(ref_inp, utils.to_reference(mask), ref_val)
    ref_gi, ref_gv = torch.autograd.grad(
        ref_out, (ref_inp, ref_val), utils.to_reference(grad_out)
    )
    utils.gems_assert_close(res_gi, ref_gi, torch.float32)
    utils.gems_assert_close(res_gv, ref_gv, torch.float32, reduce_dim=inp.numel())


@pytest.mark.masked_fill_backward
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="BiShengIR hivm.hir.vbrc does not support complex in masked_fill on Ascend",
)
def test_masked_fill_backward_complex(dtype):
    """Complex inputs and complex 0-dim tensor values support autograd backward."""
    if dtype == torch.complex128 and flag_gems.vendor_name in ("mthreads", "enflame"):
        pytest.skip(f"{flag_gems.vendor_name} does not implement FP64 complex storage")
    device = flag_gems.device
    inp = torch.randn((4, 8), dtype=dtype, device=device, requires_grad=True)
    mask = torch.rand((4, 8), device=device) > 0.5
    val = torch.tensor(1.5 - 0.5j, dtype=dtype, device=device, requires_grad=True)
    grad_out = torch.randn((4, 8), dtype=dtype, device=device)

    out = flag_gems.masked_fill(inp, mask, val)
    res_gi, res_gv = torch.autograd.grad(out, (inp, val), grad_out)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_(True)
    ref_val = utils.to_reference(val.detach()).requires_grad_(True)
    ref_out = torch.masked_fill(ref_inp, utils.to_reference(mask), ref_val)
    ref_gi, ref_gv = torch.autograd.grad(
        ref_out, (ref_inp, ref_val), utils.to_reference(grad_out)
    )
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    utils.gems_assert_close(
        torch.view_as_real(res_gi), torch.view_as_real(ref_gi), real_dtype
    )
    utils.gems_assert_close(
        torch.view_as_real(res_gv),
        torch.view_as_real(ref_gv),
        real_dtype,
        reduce_dim=inp.numel(),
    )
