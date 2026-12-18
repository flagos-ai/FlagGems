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
    CUMMIN_SHAPES = [(2, 32)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    CUMMIN_SHAPES = utils.REDUCTION_SHAPES + [(2637,), (16, 1025, 255)]

random.seed(time.time() // 100)


@pytest.mark.cummin
@pytest.mark.skipif(
    utils.SkipVersion("triton", "<3.0"),
    reason="Feature requires Triton >= 3.0",
)
@pytest.mark.parametrize("shape", CUMMIN_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES)
def test_cummin(shape, dtype):
    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1
    if dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.cummin(ref_inp, dim=dim)
    if flag_gems.vendor_name == "kunlunxin":
        from flag_gems.runtime.backend._kunlunxin import ops as kl_ops

        res_out = kl_ops.cummin(inp, dim=dim)
    else:
        res_out = flag_gems.cummin(inp, dim=dim)

    utils.gems_assert_close(res_out[0], ref_out.values, dtype, reduce_dim=shape[dim])
    utils.gems_assert_equal(res_out[1], ref_out.indices)


@pytest.mark.cummin
@pytest.mark.parametrize("shape", CUMMIN_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("nan_ratio", [0.1, 0.3, 0.5])
def test_cummin_with_nan(shape, dtype, nan_ratio):
    """Test cummin with NaN values at different ratios"""
    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1

    # Create tensor with some NaN values
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Randomly set some values to NaN
    total_elements = inp.numel()
    nan_count = int(total_elements * nan_ratio)
    nan_indices = torch.randperm(total_elements)[:nan_count]
    flat_inp = inp.flatten()
    flat_inp[nan_indices] = float("nan")
    inp = flat_inp.view(shape)

    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.cummin(ref_inp, dim=dim)
    if flag_gems.vendor_name == "kunlunxin":
        from flag_gems.runtime.backend._kunlunxin import ops as kl_ops

        res_out = kl_ops.cummin(inp, dim=dim)
    else:
        res_out = flag_gems.cummin(inp, dim=dim)

    utils.gems_assert_close(
        res_out[0], ref_out.values, dtype, reduce_dim=shape[dim], equal_nan=True
    )
    utils.gems_assert_equal(res_out[1], ref_out.indices)


@pytest.mark.cummin
@pytest.mark.skipif(
    flag_gems.cummin.__module__ != "flag_gems.ops.cummin",
    reason="Regression targets the generic cummin wrapper",
)
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((0,), 0),
        ((2, 0), 1),
        ((2, 0), -1),
        ((0, 3), 0),
        ((0, 3), 1),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.bool])
def test_cummin_empty(shape, dim, dtype, caplog):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.cummin(utils.to_reference(inp), dim=dim)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.cummin)):
        res_values, res_indices = flag_gems.cummin(inp, dim=dim)
    assert f"{utils.gems_log_prefix(flag_gems.cummin)} CUMMIN" in caplog.text

    assert res_values.shape == ref_out.values.shape
    assert res_values.dtype == inp.dtype
    assert res_indices.shape == ref_out.indices.shape
    assert res_indices.dtype == torch.int64
    utils.gems_assert_equal(res_values, ref_out.values)
    utils.gems_assert_equal(res_indices, ref_out.indices)


@pytest.mark.cummin
@pytest.mark.skipif(
    flag_gems.cummin.__module__ != "flag_gems.ops.cummin",
    reason="Regression targets the generic cummin wrapper",
)
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((8,), 0),
        ((2048,), 0),
        ((3, 4), 1),
        ((3, 4), -1),
        ((2, 17, 4), 1),
        ((32, 17, 4), 1),
    ],
)
def test_cummin_bool(shape, dim, caplog):
    inp = torch.randint(0, 2, shape, device=flag_gems.device).bool()
    ref_out = torch.cummin(utils.to_reference(inp), dim=dim)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.cummin)):
        res_values, res_indices = flag_gems.cummin(inp, dim=dim)
    assert f"{utils.gems_log_prefix(flag_gems.cummin)} CUMMIN" in caplog.text

    assert res_values.dtype == torch.bool
    assert res_indices.dtype == torch.int64
    assert res_values.shape == ref_out.values.shape
    assert res_indices.shape == ref_out.indices.shape
    utils.gems_assert_equal(res_values, ref_out.values)
    utils.gems_assert_equal(res_indices, ref_out.indices)
