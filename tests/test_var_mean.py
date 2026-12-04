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
import warnings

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
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    "shape,dim,correction,keepdim",
    [
        ((0,), None, None, False),
        ((2, 0, 3), [1], 0, False),
        ((2, 0, 3), [-1, -2], -1, True),
        ((2, 0, 3), 2, 1, False),
        ((2, 0, 3), [0], -1, True),
        ((0, 3), [], 1, True),
    ],
)
def test_var_mean_empty_reduction(shape, dim, correction, keepdim, dtype):
    if flag_gems.var_mean.__module__ != "flag_gems.ops.var_mean":
        pytest.skip("requires the shared var_mean implementation")

    x = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_x = torch.empty(shape, dtype=dtype)
    options = dict(dim=dim, correction=correction, keepdim=keepdim)
    with warnings.catch_warnings(record=True) as ref_warnings:
        warnings.simplefilter("always")
        expected = torch.var_mean(ref_x, **options)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = flag_gems.var_mean(x, **options)

    def reports_degrees_of_freedom(notices):
        return any("var_mean(): degrees of freedom" in str(w.message) for w in notices)

    assert reports_degrees_of_freedom(actual_warnings) == reports_degrees_of_freedom(
        ref_warnings
    )
    for result, ref in zip(actual, expected):
        assert result.device == x.device
        torch.testing.assert_close(result.cpu(), ref, equal_nan=True, atol=0, rtol=0)


@pytest.mark.var_mean
def test_var_mean_empty_reduction_rejects_integral_dtype():
    if flag_gems.var_mean.__module__ != "flag_gems.ops.var_mean":
        pytest.skip("requires the shared var_mean implementation")
    x = torch.empty((0, 3), dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="var_mean only support floating point"):
        flag_gems.var_mean(x, [0])


@pytest.mark.var_mean
def test_var_mean_empty_reduction_without_named_tensors(monkeypatch):
    if flag_gems.var_mean.__module__ != "flag_gems.ops.var_mean":
        pytest.skip("requires the shared var_mean implementation")

    x = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)

    def missing_names(tensor):
        raise AttributeError("Tensor.names is unavailable")

    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "names", property(missing_names), raising=False)
        with pytest.warns(UserWarning, match=r"var_mean\(\): degrees of freedom"):
            actual = flag_gems.var_mean(x, [0])

    expected = torch.full((3,), float("nan"), dtype=x.dtype)
    for result in actual:
        assert result.device == x.device
        torch.testing.assert_close(
            result.cpu(), expected, equal_nan=True, atol=0, rtol=0
        )
