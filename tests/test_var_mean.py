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
    "view_kind", ["col_slice", "strided_2d", "transpose", "expand"]
)
@pytest.mark.parametrize("dim", [None, [0, 1]])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean_full_reduction_strided(view_kind, dim, correction, keepdim, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #8507: Skip fp16 var_mean test on tsingmicro platform")

    base = torch.arange(100, dtype=dtype, device=flag_gems.device).reshape(10, 10)
    if view_kind == "col_slice":
        inp = base[:, :1]
    elif view_kind == "strided_2d":
        inp = base[::2, 1::3]
    elif view_kind == "transpose":
        inp = base.t()
    else:
        inp = base[0, :8].expand(6, 8)

    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    res_var, res_mean = flag_gems.var_mean(
        inp, dim, correction=correction, keepdim=keepdim
    )

    utils.gems_assert_close(res_mean, ref_mean, dtype)
    utils.gems_assert_close(res_var, ref_var, dtype)


@pytest.mark.var_mean
@pytest.mark.parametrize("shape", [(2048,), (1281,)])
@pytest.mark.parametrize("dim", [None, [0]])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_var_mean_full_reduction_low_precision_scale(
    shape, dim, correction, keepdim, dtype
):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #8507: Skip fp16 var_mean test on tsingmicro platform")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10.0
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    res_var, res_mean = flag_gems.var_mean(
        inp, dim, correction=correction, keepdim=keepdim
    )

    assert torch.isfinite(res_var).all()
    assert torch.isfinite(res_mean).all()
    utils.gems_assert_close(res_mean, ref_mean, dtype)
    utils.gems_assert_close(res_var, ref_var, dtype)
