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
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    CORRECTION = [1]
    KEEP_DIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    CORRECTION = [0, 1]
    KEEP_DIM = [True, False]

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.std
def test_std_leading_axis_uneven_partials():
    source = (torch.arange(4099 * 13).reshape(4099, 13) % 31).float()
    # A large constant column must survive the padded tail without 0 * inf.
    source[:, 0] = float(2**70)
    source[-1, 1] = 1024.0
    expected = torch.std(source, dim=0, correction=1)
    actual = flag_gems.std(source.to(flag_gems.device), dim=0, correction=1)
    utils.gems_assert_close(actual, expected, torch.float32, atol=1e-5)


@pytest.mark.std
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST + [None])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_std(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = []
    if isinstance(dim, int):
        dims_to_check = [dim]
    elif isinstance(dim, (list, tuple)):
        dims_to_check = dim

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        # skip the test if dimension is out of range for the given shape.
        return

    if correction == 1:
        if dim is not None:
            positive_dims = [d % len(shape) for d in dims_to_check]
            reduction_size = 1
            for d in positive_dims:
                reduction_size *= shape[d]
            if reduction_size < 2:
                # Invalid case: correction=1 requires reduction size of at least 2
                return
        elif inp.numel() < 2:
            # Invalid case: correction=1 requires numel >= 2 for global reduction.
            return

    # BF16 on Ascend needs an independently promoted reference. GCU's
    # device mismatch formatter uses an unsupported max-with-int64-indices
    # and can abort before reporting the numerical error. Use the exact
    # same input values and a CPU FP64 reference on GCU as well, retaining
    # the original result dtype and tolerance.
    independent_ref = (
        flag_gems.vendor_name == "ascend" and dtype == torch.bfloat16
    ) or flag_gems.vendor_name == "enflame"
    ref_inp = inp.cpu().double() if independent_ref else utils.to_reference(inp)

    res_out = flag_gems.std(inp, dim=dim, correction=correction, keepdim=keepdim)

    ref_out = torch.std(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    if independent_ref:
        res_out, ref_out = res_out.cpu(), ref_out.to(dtype)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.std
@pytest.mark.parametrize(
    "values,dtype,correction",
    [
        ([9999.0, 10001.0], torch.float32, 1),
        ([400.0, -400.0], torch.float16, 0),
        ([1.0, 2.0], torch.float32, 3),
        ([1.0, 1.0], torch.float32, 3),
        ([float("inf")], torch.float32, 0),
        ([float("nan"), 1.0], torch.float32, 0),
    ],
)
def test_operator_contract_std_cancellation_and_correction(values, dtype, correction):
    x_ref = torch.tensor(values, dtype=dtype)
    expected = torch.std(x_ref, correction=correction)
    actual = flag_gems.std(x_ref.to(flag_gems.device), correction=correction)
    utils.gems_assert_close(actual.cpu(), expected, dtype, equal_nan=True, atol=1e-5)


@pytest.mark.std
@pytest.mark.skipif(not utils.fp64_is_supported, reason="Backend has no FP64")
@pytest.mark.parametrize("dim", [None, 0, 1, [0, 1], []])
def test_operator_contract_std_strided_fp64(dim):
    x_ref = (torch.arange(34, dtype=torch.float64).reshape(2, 17) % 3 + 1e10).T
    x = x_ref.T.to(flag_gems.device).T
    expected = torch.std(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.std(x, dim=dim, keepdim=True)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float64
    utils.gems_assert_close(
        actual.cpu(),
        expected,
        torch.float64,
        equal_nan=True,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.std
@pytest.mark.parametrize(
    "shape, dim", [((4099,), None), ((3, 257), 1), ((3, 5, 257), (1, 2))]
)
def test_std_constant_non_power_of_two_count(shape, dim):
    source = torch.full(shape, -float(2**70), dtype=torch.float32)
    expected = torch.std(source, dim=dim, correction=1)
    actual = flag_gems.std(source.to(flag_gems.device), dim=dim, correction=1)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.std
@pytest.mark.parametrize("size", [1, 1025, 4097])
def test_std_welford_empty_partial_identity(size, dispatch_through_gems):
    # The square of this finite value overflows FP32. The variance
    # of a constant input is still zero, including a padded final partial.
    source = torch.full((size,), float(2**70), dtype=torch.float32)
    expected = torch.ops.aten.std.correction(source, correction=0)
    x = source.to(flag_gems.device)
    with dispatch_through_gems("std", "std.correction"):
        actual = torch.ops.aten.std.correction(x, correction=0)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.std
@pytest.mark.parametrize(
    "shape,dim", [((2, 0, 3), [1]), ((0, 2, 3), [1]), ((0,), None), ((), None)]
)
def test_operator_contract_std_empty_and_scalar(shape, dim):
    x_ref = torch.ones(shape)
    expected = torch.std(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.std(x_ref.to(flag_gems.device), dim=dim, keepdim=True)
    utils.gems_assert_close(
        actual.cpu(),
        expected,
        x_ref.dtype,
        equal_nan=True,
        atol=1e-5,
    )


@pytest.mark.std
@pytest.mark.parametrize("dim", [-1, [-1, 0], []])
def test_std_normalizes_dims(dim):
    source = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5).transpose(0, 1)
    expected = torch.std(source, dim=dim, correction=0, keepdim=True)
    actual = flag_gems.std(
        source.to(flag_gems.device), dim=dim, correction=0, keepdim=True
    )
    utils.gems_assert_close(actual, expected, torch.float32, atol=1e-5)


@pytest.mark.std
@pytest.mark.parametrize(
    "dim,error,message",
    [
        (3, IndexError, "Dimension out of range"),
        (-4, IndexError, "Dimension out of range"),
        ([-1, 2], RuntimeError, "appears multiple times"),
    ],
)
def test_std_host_rejects_invalid_dims(dim, error, message):
    with pytest.raises(error, match=message):
        flag_gems.std(torch.ones((2, 3, 4), device="cpu"), dim=dim)


@pytest.mark.std
@pytest.mark.parametrize(
    "dtype,error,message",
    [
        (torch.bool, RuntimeError, "support floating point and complex dtypes"),
        (torch.int32, RuntimeError, "support floating point and complex dtypes"),
        (torch.float8_e4m3fn, RuntimeError, "Unsupported dtype"),
        (torch.float8_e5m2, RuntimeError, "Unsupported dtype"),
    ],
)
def test_std_host_rejects_unsupported_dtype(dtype, error, message):
    source = torch.empty((2, 3), dtype=dtype, device="cpu")
    with pytest.raises(error, match=message) as caught:
        flag_gems.std(source)
    if dtype in (torch.bool, torch.int32):
        with pytest.raises(RuntimeError) as native:
            torch.std(source)
        assert str(caught.value) == str(native.value)


@pytest.mark.std
@pytest.mark.parametrize("dim", [None, -1, 0, []])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=utils._SKIP_FP64)]
)
def test_std_complex_forward(dtype, dim, keepdim):
    # Independent real and imaginary components catch dropping either lane
    # or reducing the interleaved storage as a single real tensor.
    source = torch.tensor(
        [[1 + 2j, 1 - 3j, 4 + 2j], [2 + 2j, 3 + 1j, 4 - 1j]], dtype=dtype
    )
    parts = torch.view_as_real(source).to(flag_gems.device)
    inp = torch.view_as_complex(parts).T
    expected = torch.std(source.T, dim=dim, correction=0, keepdim=keepdim)
    actual = flag_gems.std(inp, dim=dim, correction=0, keepdim=keepdim)
    assert actual.device == inp.device and actual.shape == expected.shape
    assert actual.dtype == expected.dtype == parts.dtype
    utils.gems_assert_close(actual, expected, expected.dtype, atol=1e-6)


@pytest.mark.std
@pytest.mark.std_backward
@pytest.mark.parametrize("dim", [0, -1, None])
@pytest.mark.parametrize("extra", [0, 1])
def test_std_complex_nonpositive_dof(dim, extra):
    host = torch.tensor(
        [[1 + 2j, 2 + 3j], [5 - 4j, -7 - 5j]], dtype=torch.complex64, requires_grad=True
    )
    parts = torch.view_as_real(host.detach()).to(flag_gems.device)
    inp = torch.view_as_complex(parts).requires_grad_()
    correction = (host.numel() if dim is None else host.size(dim)) + extra
    expected = torch.std(host, dim=dim, correction=correction)
    actual = flag_gems.std(inp, dim=dim, correction=correction)
    utils.gems_assert_close(
        actual.cpu(), expected, torch.float32, rtol=1.3e-6, atol=1e-5, equal_nan=True
    )
    weight = torch.ones_like(expected)
    (want,) = torch.autograd.grad(expected, host, weight)
    (got,) = torch.autograd.grad(actual, inp, weight.to(inp.device))
    # Compare each component separately, including NaN + 0j for dim=None.
    utils.gems_assert_close(
        torch.view_as_real(got).cpu(),
        torch.view_as_real(want),
        torch.float32,
        rtol=1.3e-6,
        atol=1e-5,
        equal_nan=True,
    )


@pytest.mark.std
@pytest.mark.std_backward
@pytest.mark.parametrize(
    "conjugate,negative", [(True, False), (False, True), (True, True)]
)
def test_std_complex_view_backward(conjugate, negative):
    data = torch.tensor(
        [[1 + 3j, 2 - 1j, 4 + 0j], [2 + 1j, -2 + 6j, 3 - 1j]], dtype=torch.complex64
    )
    weight = torch.tensor([1.0, -2.0])
    host = data.clone().requires_grad_()
    parts = torch.view_as_real(data).to(flag_gems.device)
    inp = torch.view_as_complex(parts).requires_grad_()
    ref_view = host.conj() if conjugate else host
    view = inp
    if negative:
        ref_view = -ref_view
        # Construct the lazy view without requiring native complex negation
        # in the caller's backward graph on GCU and XPU.
        if flag_gems.vendor_name in ("enflame", "kunlunxin"):
            view = torch.view_as_complex(torch.view_as_real(inp)._neg_view())
        else:
            view = inp._neg_view()
        assert view.is_neg()
    if conjugate:
        view = view.conj()
    expected = torch.std(ref_view, dim=-1, correction=0)
    actual = flag_gems.std(view, dim=-1, correction=0)
    assert type(actual.grad_fn).__name__ == "_StdBackward"
    assert actual.device == inp.device and actual.dtype == torch.float32
    utils.gems_assert_close(actual, expected, torch.float32, atol=1e-6)
    # Check the gradient entering the view as well as the original leaf.
    expected_grads = torch.autograd.grad(expected, (ref_view, host), weight)
    actual_grads = torch.autograd.grad(actual, (view, inp), weight.to(inp.device))
    for got, want in zip(actual_grads, expected_grads):
        assert got.device == inp.device and got.dtype == inp.dtype
        utils.gems_assert_close(
            torch.view_as_real(got.cpu().resolve_conj().resolve_neg()),
            torch.view_as_real(want.resolve_conj().resolve_neg()),
            torch.float32,
            atol=2e-5,
        )


@pytest.mark.std
@pytest.mark.parametrize("layout", ["inner", "outer", "multi_dim"])
def test_std_preserves_nonfinite_variance_for_dim_correction(layout):
    source = torch.tensor(
        [[1.0, 2.0], [1.0, 1.0], [float("inf"), 1.0], [float("nan"), 1.0]]
    )
    if layout == "outer":
        source, dim = source.T, 0
    elif layout == "multi_dim":
        source, dim = source.reshape((4, 1, 2)), [1, 2]
    else:
        dim = -1
    ref = torch.std(source, dim=dim, correction=3)
    got = flag_gems.std(source.to(flag_gems.device), dim=dim, correction=3)
    utils.gems_assert_equal(got, ref, equal_nan=True)


@pytest.mark.std
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("correction", [0, None], ids=["biased", "default"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_std_scalar_explicit_dim(dim, keepdim, correction, dtype):
    inp = torch.tensor(3.25, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    kwargs = {} if correction is None else {"correction": correction}

    res_out = flag_gems.std(inp, dim=dim, keepdim=keepdim, **kwargs)
    ref_out = torch.std(ref_inp, dim=dim, keepdim=keepdim, **kwargs)

    assert res_out.shape == ref_out.shape == torch.Size([])
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.std
@pytest.mark.std_backward
@pytest.mark.parametrize("dim", [0, -1, []])
@pytest.mark.parametrize("correction", [0, 1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("value", [3.25, float("nan")])
def test_std_backward_scalar_explicit_dim(dim, correction, keepdim, value):
    ref_inp = torch.tensor(value, requires_grad=True)
    inp = ref_inp.detach().to(flag_gems.device).requires_grad_()
    expected = torch.std(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        actual = torch.std(inp, dim=dim, correction=correction, keepdim=keepdim)
    finally:
        lib._destroy()
    assert actual.shape == expected.shape == torch.Size([])
    assert type(actual.grad_fn).__name__ == "_StdBackward"
    utils.gems_assert_close(actual.cpu(), expected, torch.float32, equal_nan=True)
    actual_grad = torch.autograd.grad(actual, inp)[0]
    expected_grad = torch.autograd.grad(expected, ref_inp)[0]
    utils.gems_assert_close(
        actual_grad.cpu(), expected_grad, torch.float32, equal_nan=True
    )


@pytest.mark.std
@pytest.mark.skipif(flag_gems.vendor_name != "enflame", reason="GCU centered std")
@pytest.mark.parametrize("dim", [None, 0, 1, [0, 1]])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_enflame_std_centered_native_paths(dim, dtype):
    # Preserve wide finite magnitude, low-precision finite standard deviation,
    # and an uneven tail across each actual GCU native reduction direction.
    if dtype == torch.float16:
        values = ((torch.arange(4099 * 13) % 2) * 2 - 1).reshape(4099, 13) * 400
    elif dtype == torch.bfloat16:
        values = (torch.arange(4099 * 13) % 7).reshape(4099, 13) / 4 + 100
    else:
        values = torch.full((4099, 13), float(2**70))
    source = values.to(dtype)
    expected = torch.std(source.double(), dim=dim, correction=0.25).to(dtype)
    x = source.to(flag_gems.device)
    first = flag_gems.std(x, dim=dim, correction=0.25).cpu()
    second = flag_gems.std(x, dim=dim, correction=0.25).cpu()
    utils.gems_assert_close(first, expected, dtype, atol=1e-5)
    utils.gems_assert_close(second, expected, dtype, atol=1e-5)
    utils.gems_assert_equal(first, second)


@pytest.mark.std
@pytest.mark.std_backward
@pytest.mark.parametrize("dim,count", [(0, 2), (-1, 4), ((0, 2), 8), (None, 32)])
@pytest.mark.parametrize("extra_correction", [0, 1])
def test_std_backward_real_degenerate_dof(dim, count, extra_correction):
    # Dyadic pairs and a two-row shift keep each expected mean exact,
    # while every selected reduction has nonzero variance.
    source = torch.tensor([1.0, -1.0]).repeat(16).reshape(2, 4, 4)
    source = source + torch.arange(2).reshape(2, 1, 1)
    reference = source.clone().requires_grad_()
    x = source.to(flag_gems.device).requires_grad_()
    correction = count + extra_correction
    expected = torch.std(reference, dim=dim, correction=correction)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        actual = torch.std(x, dim=dim, correction=correction)
    finally:
        lib._destroy()
    assert actual.dtype == source.dtype
    utils.gems_assert_equal(actual.cpu(), expected, equal_nan=True)
    for value in (1.0, float("inf"), float("nan")):
        (grad,) = torch.autograd.grad(
            actual, x, torch.full_like(actual, value), retain_graph=True
        )
        (want,) = torch.autograd.grad(
            expected, reference, torch.full_like(expected, value), retain_graph=True
        )
        utils.gems_assert_equal(grad.cpu(), want, equal_nan=True)
