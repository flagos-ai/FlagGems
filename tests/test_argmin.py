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

import math

import pytest
import torch

import flag_gems
from flag_gems.ops.argmin import argmin as common_argmin  # noqa: flag_gems_dispatch

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [1]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]


@pytest.mark.argmin
@pytest.mark.parametrize("shape", utils.REDUCTION_SMALL_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST + [None])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES)
def test_argmin(shape, dim, keepdim, dtype):
    if dtype in utils.INT_DTYPES:
        inp = torch.randint(-1024, 1024, size=shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Ascend native argmin flattens the result to a scalar when dim=None,
    # even with keepdim=True. The reference must retain every reduced axis.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name == "ascend" and dim is None and keepdim
        else utils.to_reference(inp)
    )
    ref_out = torch.argmin(ref_inp, dim=dim, keepdim=keepdim)

    res_out = flag_gems.argmin(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


requires_common_or_mthreads_argmin = pytest.mark.skipif(
    flag_gems.argmin is not common_argmin and flag_gems.vendor_name != "mthreads",
    reason="Regression coverage for the common and MThreads argmin implementations",
)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("m,n", [(1, 17), (3, 33), (17, 257), (3, 4097)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmin_tail_masks(m, n, keepdim):
    # Negative guard values expose reads beyond the final valid reduction row.
    backing = torch.full((m * n + 4096,), -1e20, device=flag_gems.device)
    x = backing[: m * n].view(m, n)
    x.copy_(torch.arange(n, 0, -1, device=flag_gems.device).expand(m, n))
    reference = torch.argmin(x.cpu(), dim=1, keepdim=keepdim)
    result = flag_gems.argmin(x, dim=1, keepdim=keepdim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("n", [17, 257, 4097])
def test_argmin_nan_across_tiles(n):
    x = torch.arange(3 * n, dtype=torch.float32).reshape(3, n)
    x[0, -2] = float("nan")
    x[1, 1] = float("nan")
    x[1, -1] = float("nan")
    x[2].fill_(float("inf"))
    reference = torch.argmin(x, dim=-1)
    result = flag_gems.argmin(x.to(flag_gems.device), dim=-1)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("dim", [None, 0, 1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmin_noncontiguous(dim, keepdim):
    x = (
        torch.arange(11 * 19, dtype=torch.float32, device=flag_gems.device)
        .reshape(11, 19)
        .t()
    )
    reference = torch.argmin(x.cpu(), dim=dim, keepdim=keepdim)
    result = flag_gems.argmin(x, dim=dim, keepdim=keepdim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape,dim", [((), 0), ((0, 3), 1), ((2, 3, 0), 1)])
def test_argmin_scalar_empty_outer(shape, dim):
    x = torch.ones(shape, device=flag_gems.device)
    reference = torch.argmin(x.cpu(), dim=dim)
    result = flag_gems.argmin(x, dim=dim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape,dim", [((0,), None), ((3, 0), 1), ((3,), 1)])
def test_argmin_invalid(shape, dim):
    with pytest.raises(IndexError):
        flag_gems.argmin(torch.empty(shape, device=flag_gems.device), dim=dim)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
def test_argmin_int64_nonlast():
    x = (torch.arange(8 * 64 * 32, dtype=torch.int64) + 2**40).reshape(8, 64, 32)
    reference = torch.argmin(x, dim=1)
    result = flag_gems.argmin(x.to(flag_gems.device), dim=1)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_argmin_flat_nan_precedes_neg_inf(dtype):
    data = torch.zeros(8193, dtype=dtype)
    data[1] = -float("inf")
    data[1031] = float("nan")
    data[4097] = float("nan")
    result = flag_gems.argmin(data.to(flag_gems.device))
    utils.gems_assert_close(result, torch.argmin(data), torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape", [(3, 17, 5), (8, 64, 32)])
def test_argmin_fp16_nonlast_dimension(shape):
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    values = ((values % 31) - 15).to(torch.float16)
    expected = torch.argmin(values, dim=1, keepdim=True)
    actual = flag_gems.argmin(values.to(flag_gems.device), dim=1, keepdim=True)
    utils.gems_assert_close(actual, expected, torch.int64, atol=0)


@pytest.mark.argmin
@pytest.mark.parametrize(
    "shape",
    [(1, 32768), (4, 32768), (17, 20003), (64, 16384), (128, 4096)],
)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int32, torch.int64]
)
def test_argmin_wide_split_and_inner(shape, keepdim, dtype):
    if dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-1000, 1000, shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.argmin(utils.to_reference(inp), dim=-1, keepdim=keepdim)
    res_out = flag_gems.argmin(inp, dim=-1, keepdim=keepdim)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_argmin_wide_split_nan_inf_ties(dtype):
    inp = torch.full((6, 20003), float("inf"), dtype=dtype, device=flag_gems.device)
    # Row 0: all +inf (masked tail must not outrank +inf -> index 0)
    # Row 1: exact ties across split boundaries
    inp[1].fill_(5.0)
    inp[1, 300] = -2.0
    inp[1, 15000] = -2.0
    # Row 2: NaN in first split AND -inf in later split (NaN must win!)
    inp[2, 500] = float("nan")
    inp[2, 18000] = float("-inf")
    # Row 3: NaN in later split AND -inf in first split (NaN must win!)
    inp[3, 100] = float("-inf")
    inp[3, 17000] = float("nan")
    # Row 4: multiple NaNs across splits (first NaN index must win!)
    inp[4, 7000] = float("nan")
    inp[4, 15000] = float("nan")
    # Row 5: normal finite values with min at the very last element
    inp[5] = torch.linspace(1.0, 2.0, 20003, dtype=dtype, device=flag_gems.device)
    inp[5, -1] = -9.0

    ref_out = torch.argmin(utils.to_reference(inp), dim=-1)
    res_out = flag_gems.argmin(inp, dim=-1)
    utils.gems_assert_equal(res_out, ref_out)
