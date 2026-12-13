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
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got.cpu(), ref)


@pytest.mark.std
@pytest.mark.var_mean
@pytest.mark.parametrize("name", ["std", "var_mean"])
@pytest.mark.parametrize(
    "shape,dim", [((2, 0, 3), [1]), ((0, 2, 3), [1]), ((0,), None), ((), None)]
)
def test_operator_contract_variance_empty_and_scalar(name, shape, dim):
    x_ref = torch.ones(shape)
    expected = getattr(torch, name)(x_ref, dim=dim, keepdim=True)
    actual = getattr(flag_gems, name)(x_ref.to(flag_gems.device), dim=dim, keepdim=True)
    expected = expected if isinstance(expected, tuple) else (expected,)
    actual = actual if isinstance(actual, tuple) else (actual,)
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got.cpu(), ref, equal_nan=True)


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
