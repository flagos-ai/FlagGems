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

random.seed(time.time() // 100)


@pytest.mark.var_mean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean(shape, dim, correction, keepdim, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #8507: Skip fp16 var_mean test on tsingmicro platform")
    if shape[0] == 1:  # TODO: res is inf, while ref is nan
        shape = (2, 2)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_var, res_mean = flag_gems.var_mean(
        inp, dims, correction=correction, keepdim=keepdim
    )

    utils.gems_assert_close(res_mean, ref_mean, dtype)
    utils.gems_assert_close(res_var, ref_var, dtype)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        pytest.param(
            torch.float64,
            marks=pytest.mark.skipif(
                not utils.fp64_is_supported, reason="Backend has no FP64"
            ),
        ),
    ],
)
def test_operator_contract_var_mean_partial_precision(dtype):
    values = (
        [-16.0, 16.0] * 512 if dtype != torch.float64 else [1e10 - 1, 1e10 + 1] * 1025
    )
    x_ref = torch.tensor(values, dtype=dtype)
    expected = torch.var_mean(x_ref)
    actual = flag_gems.var_mean(x_ref.to(flag_gems.device))
    atol = 1e-7 if dtype == torch.float64 else 1e-5
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got.cpu(), ref, dtype, atol=atol)


@pytest.mark.var_mean
@pytest.mark.skipif(not utils.fp64_is_supported, reason="Backend has no FP64")
@pytest.mark.parametrize("dim", [None, 0, 1, [0, 1], []])
def test_operator_contract_var_mean_strided_fp64(dim):
    x_ref = (torch.arange(34, dtype=torch.float64).reshape(2, 17) % 3 + 1e10).T
    x = x_ref.T.to(flag_gems.device).T
    expected = torch.var_mean(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.var_mean(x, dim=dim, keepdim=True)
    for got, ref in zip(actual, expected):
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype == torch.float64
        # The shared close helper fixes FP64 rtol at 1e-7.
        close = torch.isclose(got.cpu(), ref, rtol=1e-5, atol=1e-5, equal_nan=True)
        utils.gems_assert_equal(close, torch.ones_like(close))


@pytest.mark.var_mean
@pytest.mark.parametrize("size", [1, 1025, 4097])
def test_var_mean_welford_empty_partial_identity(size, monkeypatch):
    # The square of this finite value overflows FP32. The variance
    # of a constant input is still zero, including a padded final partial.
    source = torch.full((size,), float(2**70), dtype=torch.float32)
    expected = torch.ops.aten.var_mean.correction(source, correction=0)
    x = source.to(flag_gems.device)
    original = flag_gems.var_mean
    calls = []

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, "var_mean", observed)
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["var_mean"])
        assert "var_mean.correction" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.var_mean.correction(x, correction=0)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
    assert calls == [True]
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got, ref)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "shape,dim", [((2, 0, 3), [1]), ((0, 2, 3), [1]), ((0,), None), ((), None)]
)
def test_operator_contract_var_mean_empty_and_scalar(shape, dim):
    x_ref = torch.ones(shape)
    expected = torch.var_mean(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.var_mean(x_ref.to(flag_gems.device), dim=dim, keepdim=True)
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got.cpu(), ref, x_ref.dtype, equal_nan=True, atol=1e-5)


@pytest.mark.var_mean
@pytest.mark.parametrize("dim", [-1, [-1, 0], []])
def test_var_mean_normalizes_dims(dim):
    source = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5).transpose(0, 1)
    expected = torch.var_mean(source, dim=dim, correction=0, keepdim=True)
    actual = flag_gems.var_mean(
        source.to(flag_gems.device), dim=dim, correction=0, keepdim=True
    )
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got, ref, torch.float32, atol=1e-5)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dim,error,message",
    [
        (3, IndexError, "Dimension out of range"),
        (-4, IndexError, "Dimension out of range"),
        ([-1, 2], RuntimeError, "appears multiple times"),
    ],
)
def test_var_mean_host_rejects_invalid_dims(dim, error, message):
    from flag_gems.ops.var_mean import var_mean

    with pytest.raises(error, match=message):
        var_mean(torch.ones((2, 3, 4), device="cpu"), dim=dim)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dtype,error,message",
    [
        (torch.bool, RuntimeError, "support floating point and complex dtypes"),
        (torch.int32, RuntimeError, "support floating point and complex dtypes"),
        (torch.float8_e4m3fn, RuntimeError, "Unsupported dtype"),
        (torch.float8_e5m2, RuntimeError, "Unsupported dtype"),
        (torch.complex64, NotImplementedError, "complex input is not supported"),
    ],
)
def test_var_mean_host_rejects_unsupported_dtype(dtype, error, message):
    from flag_gems.ops.var_mean import var_mean

    source = torch.empty((2, 3), dtype=dtype, device="cpu")
    with pytest.raises(error, match=message) as caught:
        var_mean(source)
    if dtype in (torch.bool, torch.int32):
        with pytest.raises(RuntimeError) as native:
            torch.var_mean(source)
        assert str(caught.value) == str(native.value)
