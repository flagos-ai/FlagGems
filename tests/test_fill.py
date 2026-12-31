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


@pytest.mark.fill
@pytest.mark.fill_tensor
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_tensor(value, shape, dtype):
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)

    value_tensor = torch.tensor(value, device=flag_gems.device, dtype=dtype)
    ref_value_tensor = utils.to_reference(value_tensor, False)
    ref_out_tensor = torch.fill(ref_x, ref_value_tensor)
    res_out_tensor = flag_gems.fill_tensor(x, value_tensor)

    utils.gems_assert_equal(res_out_tensor, ref_out_tensor)


@pytest.mark.fill_scalar
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_scalar(value, shape, dtype):
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)

    ref_out = torch.fill(ref_x, value)
    res_out = flag_gems.fill_scalar(x, value)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.fill_tensor_out
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_tensor_out(value, shape, dtype):
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)

    value_tensor = torch.tensor(value, device=flag_gems.device, dtype=dtype)
    ref_value_tensor = utils.to_reference(value_tensor, False)
    out_tensor = torch.empty_like(x)
    ref_out_tensor = torch.empty_like(ref_x)

    ref_result_tensor = torch.ops.aten.fill.Tensor_out(
        ref_x, ref_value_tensor, out=ref_out_tensor
    )
    res_result_tensor = flag_gems.fill_tensor_out(x, value_tensor, out=out_tensor)

    utils.gems_assert_equal(res_result_tensor, ref_result_tensor)
    assert (
        res_result_tensor is out_tensor
    ), "fill.Tensor_out should return the out tensor"


@pytest.mark.fill_scalar_out
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_scalar_out(value, shape, dtype):
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)
    out = torch.empty_like(x)
    ref_out = torch.empty_like(ref_x)

    ref_result = torch.ops.aten.fill.Scalar_out(ref_x, value, out=ref_out)
    res_result = flag_gems.fill_scalar_out(x, value, out=out)

    utils.gems_assert_equal(res_result, ref_result)
    assert res_result is out, "fill.Scalar_out should return the out tensor"


# fill_.Scalar
@pytest.mark.fill_scalar_
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_scalar_(value, shape, dtype):
    # Test fill_.Scalar
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x.clone(), False)

    ref_x.fill_(value)
    flag_gems.fill_scalar_(x, value)


@pytest.mark.fill_backward_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (3, 4)])
@pytest.mark.parametrize("tensor_value", [False, True])
@pytest.mark.parametrize("view", [False, True])
def test_fill_backward_(dtype, shape, tensor_value, view):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    grad = torch.ones_like(inp)
    ref = utils.to_reference(inp.detach(), False).requires_grad_()
    actual = inp.detach().requires_grad_()
    ref_grad = utils.to_reference(grad, False)
    ref_target = ref.clone()
    target = actual.clone()
    if view and len(shape) > 1:
        ref_target = ref_target.T
        target = target.T
        ref_grad = ref_grad.T
        grad = grad.T
    if tensor_value:
        value = torch.tensor(
            2.0, device=flag_gems.device, dtype=dtype, requires_grad=True
        )
        ref_value = utils.to_reference(value.detach(), False).requires_grad_()
        expected = torch.autograd.grad(
            ref_target.fill_(ref_value), (ref, ref_value), ref_grad
        )
        result = torch.autograd.grad(
            flag_gems.fill_tensor_(target, value), (actual, value), grad
        )
        utils.gems_assert_close(result[1], expected[1], dtype)
    else:
        expected = torch.autograd.grad(ref_target.fill_(2.0), ref, ref_grad)
        result = torch.autograd.grad(flag_gems.fill_scalar_(target, 2.0), actual, grad)
    utils.gems_assert_equal(result[0], expected[0])


@pytest.mark.fill_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (3, 4)])
@pytest.mark.parametrize("tensor_value", [False, True])
def test_fill_backward(dtype, shape, tensor_value):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    grad = torch.ones_like(inp)
    ref = utils.to_reference(inp.detach(), False).requires_grad_()
    actual = inp.detach().requires_grad_()
    ref_grad = utils.to_reference(grad, False)
    if tensor_value:
        value = torch.tensor(
            2.0, device=flag_gems.device, dtype=dtype, requires_grad=True
        )
        ref_value = utils.to_reference(value.detach(), False).requires_grad_()
        expected = torch.autograd.grad(
            torch.fill(ref, ref_value), (ref, ref_value), ref_grad
        )
        result = torch.autograd.grad(
            flag_gems.fill_tensor(actual, value), (actual, value), grad
        )
        utils.gems_assert_close(result[1], expected[1], dtype)
    else:
        expected = torch.autograd.grad(torch.fill(ref, 2.0), ref, ref_grad)
        result = torch.autograd.grad(flag_gems.fill_scalar(actual, 2.0), actual, grad)
    utils.gems_assert_equal(result[0], expected[0])


@pytest.mark.parametrize(
    "inplace",
    [
        pytest.param(False, marks=pytest.mark.fill_backward, id="outplace"),
        pytest.param(True, marks=pytest.mark.fill_backward_, id="inplace"),
    ],
)
@pytest.mark.parametrize("value_device", ["cpu", "gpu"])
def test_fill_tensor_value_gradient_mixed_dtype(value_device, inplace):
    inp = torch.randn((3, 4), device=flag_gems.device, dtype=torch.float16)
    grad = torch.ones_like(inp)
    ref = utils.to_reference(inp.detach(), False).requires_grad_()
    actual = inp.detach().requires_grad_()
    ref_grad = utils.to_reference(grad, False)
    value = torch.tensor(
        2.0,
        device="cpu" if value_device == "cpu" else flag_gems.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    ref_value = (
        utils.to_reference(value.detach(), False).to(ref.device).requires_grad_(True)
    )
    native_input = ref.clone() if inplace else ref
    gems_input = actual.clone() if inplace else actual
    native_result = (
        native_input.fill_(ref_value)
        if inplace
        else torch.fill(native_input, ref_value)
    )
    gems_result = (
        flag_gems.fill_tensor_(gems_input, value)
        if inplace
        else flag_gems.fill_tensor(gems_input, value)
    )
    expected = torch.autograd.grad(native_result, (ref, ref_value), ref_grad)
    result = torch.autograd.grad(gems_result, (actual, value), grad)
    utils.gems_assert_equal(result[0], expected[0])
    utils.gems_assert_equal(result[1].to(expected[1].device), expected[1])


@pytest.mark.parametrize(
    "inplace",
    [
        pytest.param(False, marks=pytest.mark.fill_backward, id="outplace"),
        pytest.param(True, marks=pytest.mark.fill_backward_, id="inplace"),
    ],
)
@pytest.mark.parametrize("value_device", ["cpu", "gpu"])
def test_fill_tensor_double_backward(value_device, inplace):
    x = torch.randn((3, 4), device=flag_gems.device, requires_grad=True)
    value = torch.tensor(
        2.0,
        device="cpu" if value_device == "cpu" else flag_gems.device,
        requires_grad=True,
    )
    dout = torch.randn_like(x, requires_grad=True)

    def gradient(op, inp, scalar, upstream):
        result = op(inp.clone(), scalar) if inplace else op(inp, scalar)
        first = torch.autograd.grad(result, scalar, upstream, create_graph=True)[0]
        return torch.autograd.grad(first, upstream)[0]

    native = lambda inp, scalar: (
        inp.fill_(scalar) if inplace else torch.fill(inp, scalar)
    )
    gems = flag_gems.fill_tensor_ if inplace else flag_gems.fill_tensor
    ref_x = utils.to_reference(x.detach(), False).requires_grad_()
    ref_value = (
        utils.to_reference(value.detach(), False).to(ref_x.device).requires_grad_(True)
    )
    expected = gradient(
        native,
        ref_x,
        ref_value,
        utils.to_reference(dout.detach(), False).requires_grad_(),
    )
    actual = gradient(gems, x, value, dout)
    utils.gems_assert_equal(actual.to(expected.device), expected)


@pytest.mark.fill_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(), (1,), (13, 37), (128, 257)])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_fill_backward_shapes_and_layouts(dtype, shape, non_contiguous):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    grad = torch.randn_like(inp)
    if non_contiguous and len(shape) >= 2:
        grad = grad.transpose(0, 1).contiguous().transpose(0, 1)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    act_inp = inp.detach().requires_grad_()
    val = torch.tensor(1.5, device=flag_gems.device, dtype=dtype, requires_grad=True)
    ref_val = utils.to_reference(val.detach(), False).requires_grad_()
    ref_grad = utils.to_reference(grad, False)
    grad_snapshot = utils.to_reference(grad.clone(), False)

    expected = torch.autograd.grad(
        torch.fill(ref_inp, ref_val), (ref_inp, ref_val), ref_grad
    )
    actual = torch.autograd.grad(
        flag_gems.fill_tensor(act_inp, val), (act_inp, val), grad
    )
    utils.gems_assert_equal(actual[0], expected[0])
    utils.gems_assert_close(actual[1], expected[1], dtype)
    utils.gems_assert_equal(grad, grad_snapshot)


@pytest.mark.fill_backward
@pytest.mark.parametrize("inp_grad,val_grad", [(True, False), (False, True)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_backward_partial_requires_grad(inp_grad, val_grad, dtype):
    inp = torch.randn((65, 131), device=flag_gems.device, dtype=dtype)
    grad = torch.randn_like(inp)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_(inp_grad)
    act_inp = inp.detach().requires_grad_(inp_grad)
    val = torch.tensor(
        2.5, device=flag_gems.device, dtype=dtype, requires_grad=val_grad
    )
    ref_val = utils.to_reference(val.detach(), False).requires_grad_(val_grad)
    ref_grad = utils.to_reference(grad, False)

    ref_targets = tuple(
        t for t, req in ((ref_inp, inp_grad), (ref_val, val_grad)) if req
    )
    act_targets = tuple(t for t, req in ((act_inp, inp_grad), (val, val_grad)) if req)
    expected = torch.autograd.grad(torch.fill(ref_inp, ref_val), ref_targets, ref_grad)
    actual = torch.autograd.grad(flag_gems.fill_tensor(act_inp, val), act_targets, grad)
    for res_g, exp_g in zip(actual, expected):
        if res_g.ndim == 0:
            utils.gems_assert_close(res_g, exp_g, dtype)
        else:
            utils.gems_assert_equal(res_g, exp_g)


@pytest.mark.fill_backward
@pytest.mark.parametrize("special_val", [float("nan"), float("inf"), float("-inf")])
def test_fill_backward_special_values(special_val):
    inp = torch.randn((33, 65), device=flag_gems.device, dtype=torch.float32)
    grad = torch.randn_like(inp)
    grad[17, 31] = special_val
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    act_inp = inp.detach().requires_grad_()
    val = torch.tensor(
        1.0, device=flag_gems.device, dtype=torch.float32, requires_grad=True
    )
    ref_val = utils.to_reference(val.detach(), False).requires_grad_()
    ref_grad = utils.to_reference(grad, False)

    expected = torch.autograd.grad(
        torch.fill(ref_inp, ref_val), (ref_inp, ref_val), ref_grad
    )
    actual = torch.autograd.grad(
        flag_gems.fill_tensor(act_inp, val), (act_inp, val), grad
    )
    utils.gems_assert_equal(actual[0], expected[0])
    utils.gems_assert_equal(actual[1], expected[1], equal_nan=True)


FILL_SLICE_CASES = [
    # (shape, slice)
    ((4, 128), (slice(None), slice(64, None))),
    ((2, 1, 1, 512), (slice(None), slice(None), slice(None), slice(358, None))),
    ((8, 32, 64), (slice(None), slice(16, None))),
]


@pytest.mark.fill_scalar_
@pytest.mark.parametrize("shape, slc", FILL_SLICE_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BOOL_TYPES)
@pytest.mark.parametrize(
    "value", [0, 1, True, float("-inf")], ids=["zero", "one", "true", "neginf"]
)
def test_fill_scalar_sliced_view(shape, slc, dtype, value):
    if dtype == torch.bool and value == float("-inf"):
        # bool value cannot be -inf
        return

    x = torch.randn(shape, device=flag_gems.device).to(dtype)
    ref_x = utils.to_reference(x, False)

    ref_x[slc] = value
    flag_gems.fill_scalar_(x[slc], value)

    utils.gems_assert_equal(x, ref_x)


# fill_.Tensor
@pytest.mark.fill_
@pytest.mark.fill_tensor_
@pytest.mark.parametrize("value", [0, 1, 9])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_(value, shape, dtype):
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x.clone(), False)
    value_tensor = torch.tensor(value, device=flag_gems.device, dtype=dtype)

    if flag_gems.vendor_name == "mthreads":
        ref_x.fill_(value_tensor.cpu())
    else:
        ref_value_tensor = utils.to_reference(value_tensor)
        ref_x.fill_(ref_value_tensor)

    flag_gems.fill_tensor_(x, value_tensor)

    utils.gems_assert_equal(x, ref_x)


@pytest.mark.fill_tensor_
@pytest.mark.parametrize("shape, slc", FILL_SLICE_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BOOL_TYPES)
@pytest.mark.parametrize("value", [0, 1, True], ids=["zero", "one", "true"])
def test_fill_sliced_view_tensor(shape, slc, dtype, value):
    x = torch.randn(shape, device=flag_gems.device).to(dtype)
    ref_x = utils.to_reference(x, False)

    value_tensor = torch.tensor(value, device=flag_gems.device, dtype=dtype)
    ref_value_tensor = utils.to_reference(value_tensor, False)
    ref_x[slc] = ref_value_tensor
    flag_gems.fill_tensor_(x[slc], value_tensor)

    utils.gems_assert_equal(x, ref_x)


FILL_STRIDED_VIEW_CASES = [
    # Slices whose stride is not 1 in the last dimension: the flat store kernel
    # would write past the view, so these guard the stride-aware fallback.
    ((4, 8), (slice(None), slice(None, None, 2))),
    ((8, 4), (slice(None, None, 2), slice(None))),
    ((2, 3, 8), (slice(None), slice(None), slice(1, None, 3))),
]


@pytest.mark.fill_scalar_
@pytest.mark.parametrize("shape, slc", FILL_STRIDED_VIEW_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_scalar_strided_view(shape, slc, dtype):
    """In-place fill must only touch the elements of a strided view (Issue #9914)."""
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)
    x_view = x[slc]
    assert not x_view.is_contiguous()

    ref_x[slc] = 3
    flag_gems.fill_scalar_(x_view, 3)

    utils.gems_assert_equal(x, ref_x)


@pytest.mark.fill_tensor_
@pytest.mark.parametrize("shape, slc", FILL_STRIDED_VIEW_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fill_tensor_strided_view(shape, slc, dtype):
    """Tensor-valued in-place fill must stay inside a strided view (Issue #9914)."""
    x = torch.ones(shape, device=flag_gems.device, dtype=dtype)
    ref_x = utils.to_reference(x, False)
    x_view = x[slc]
    assert not x_view.is_contiguous()

    value_tensor = torch.tensor(3, device=flag_gems.device, dtype=dtype)
    ref_value_tensor = utils.to_reference(value_tensor, False)
    ref_x[slc] = ref_value_tensor
    flag_gems.fill_tensor_(x_view, value_tensor)

    utils.gems_assert_equal(x, ref_x)


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.fill_tensor
def test_fill_bool_tensor_value_uses_nonzero_truthiness():
    out = torch.empty((17,), dtype=torch.bool, device=flag_gems.device)
    value = torch.tensor(0.5, dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.fill_tensor(out, value)
    assert bool(out.all().item())


@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend backend validates integer scalar overflow",
)
@pytest.mark.fill_scalar
def test_fill_integer_scalar_overflow_raises():
    out = torch.empty((4,), dtype=torch.int8, device=flag_gems.device)
    with pytest.raises((RuntimeError, OverflowError)):
        flag_gems.fill_scalar(out, 128)


@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.fill_scalar
def test_evas_fill_int64_words():
    x = torch.empty(513, dtype=torch.int64, device=flag_gems.device)
    value = -(2**42) + 19
    ref = torch.full((513,), value, dtype=torch.int64)
    utils.gems_assert_equal(flag_gems.fill_scalar(x, value), ref)
    x[0].copy_(torch.tensor(value, dtype=torch.int64))
    flag_gems.fill_tensor_(x, x[0])
    utils.gems_assert_equal(x, ref)


@pytest.mark.fill_tensor
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.index_select
def test_evas_fill_and_select_graph_replay():
    if not hasattr(torch.lpu, "LPUGraph"):
        pytest.skip("LPUGraph unavailable")
    x = torch.empty((4, 32), device=flag_gems.device, dtype=torch.int64)
    value = torch.tensor(1, dtype=torch.int64, device=x.device)
    indices = torch.tensor([0, 3], device=x.device)
    rows = torch.arange(128).reshape(4, 32)
    table = rows.to(x.device)

    def run():
        return flag_gems.fill_tensor(x, value), flag_gems.index_select(
            table, 0, indices
        )

    stream = torch.lpu.Stream()
    torch.lpu.synchronize()
    with torch.lpu.stream(stream):
        run()
    torch.lpu.synchronize()
    graph = torch.lpu.LPUGraph()
    with torch.lpu.graph(graph, stream=stream):
        filled, selected = run()
    value.copy_(torch.tensor(2**38 + 7))
    indices.copy_(torch.tensor([2, 1]))
    graph.replay()
    torch.lpu.synchronize()
    utils.gems_assert_equal(filled, torch.full(x.shape, 2**38 + 7, dtype=torch.int64))
    utils.gems_assert_equal(selected, rows[[2, 1]])


@pytest.mark.fill_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
def test_evas_fill_word_offset_limit():
    if hasattr(torch.lpu, "mem_get_info") and torch.lpu.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires space for an 8 GiB int64 tensor and workspace")
    n = (1 << 30) + 1
    x = torch.empty(n, device=flag_gems.device, dtype=torch.int64)
    value = -(2**42) + 19
    flag_gems.fill_scalar_(x, value)
    for start in (0, (1 << 29) - 1, n - 2):
        utils.gems_assert_equal(x[start : start + 2], torch.full((2,), value))
