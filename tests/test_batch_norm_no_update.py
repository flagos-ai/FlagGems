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


@pytest.mark.batch_norm_no_update
@pytest.mark.parametrize(
    "shape",
    [
        (16, 3),
        (32, 32, 32),
        (8, 32, 224, 224),
        (2050, 16, 32, 32),
        (8, 16, 3, 224, 224),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm_no_update(shape, dtype, affine):
    C = shape[1]
    inp = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    weight = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )
    bias = (
        torch.randn(size=(C,), dtype=dtype, device=flag_gems.device) if affine else None
    )

    running_mean = torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)
    running_var = (
        torch.abs(torch.randn(size=(C,), dtype=dtype, device=flag_gems.device)) + 0.1
    )

    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_bias = utils.to_reference(bias, True)
    ref_running_mean = utils.to_reference(running_mean, True)
    ref_running_var = utils.to_reference(running_var, True)

    ref_out = torch.nn.functional.batch_norm(
        ref_inp,
        ref_running_mean,
        ref_running_var,
        weight=ref_weight,
        bias=ref_bias,
        training=False,
        eps=eps,
    )

    (
        res_out,
        res_save_mean,
        res_save_var,
        res_reserved,
    ) = flag_gems._batch_norm_no_update(
        inp,
        weight,
        bias,
        running_mean,
        running_var,
        0.1,
        eps,
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.batch_norm_no_update
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_batch_norm_no_update_saved_stats_dtype(dtype):
    if dtype == torch.float64 and not flag_gems.runtime.device.support_fp64:
        pytest.skip("FP64 not supported")
    if not flag_gems._batch_norm_no_update.__module__.startswith("flag_gems.ops."):
        pytest.skip("backend uses vendor _batch_norm_no_update override")

    device = flag_gems.device
    stats_dtype = torch.promote_types(dtype, torch.float32)
    x = torch.randn((4, 8, 12), dtype=dtype, device=device)
    w = torch.ones(8, dtype=dtype, device=device)
    b = torch.zeros(8, dtype=dtype, device=device)
    rm = torch.zeros(8, dtype=stats_dtype, device=device)
    rv = torch.ones(8, dtype=stats_dtype, device=device)
    out, save_mean, save_var, reserved = flag_gems._batch_norm_no_update(
        x, w, b, rm, rv, 0.1, 1e-5
    )
    assert out.dtype == dtype
    assert save_mean.shape == (0,)
    assert save_var.shape == (0,)
    assert save_mean.dtype == stats_dtype
    assert save_var.dtype == stats_dtype
    assert reserved.dtype == torch.uint8
