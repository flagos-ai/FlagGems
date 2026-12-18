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
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.mse_loss
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mse_loss(shape, dtype, reduction):
    if flag_gems.vendor_name == ["metax", "kunlunxin", "sunrise"]:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    dim = 1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target, True)

    ref_out = torch.nn.functional.mse_loss(ref_inp, ref_target, reduction=reduction)
    if reduction == "none":
        res_out = torch.nn.functional.mse_loss(inp, target, reduction=reduction)
    else:
        res_out = flag_gems.mse_loss(
            inp, target, reduction={"mean": 1, "sum": 2}[reduction]
        )

    utils.gems_assert_close(
        res_out, ref_out, dtype, equal_nan=True, reduce_dim=shape[dim]
    )


@pytest.mark.mse_loss
@pytest.mark.parametrize(
    "inp_shape, target_shape",
    [
        ((64, 64), (1, 64)),
        ((1, 64), (64, 64)),
        ((64, 1), (1, 64)),
        ((2, 1, 8), (3, 8)),
        ((), (4, 4)),
    ],
)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mse_loss_broadcast(inp_shape, target_shape, reduction, dtype):
    inp_numel = int(torch.Size(inp_shape).numel())
    target_numel = int(torch.Size(target_shape).numel())
    inp = (
        torch.arange(inp_numel, dtype=dtype, device=flag_gems.device).reshape(inp_shape)
        / max(inp_numel, 1)
        + 1.0
    )
    target = (
        torch.arange(target_numel, dtype=dtype, device=flag_gems.device).reshape(
            target_shape
        )
        / max(target_numel, 1)
        + 1.5
    )

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target, True)

    ref_out = torch.ops.aten.mse_loss(ref_inp, ref_target, reduction)
    res_out = flag_gems.mse_loss(inp, target, reduction=reduction)

    broadcast_shape = torch.broadcast_shapes(inp_shape, target_shape)
    reduce_dim = max(broadcast_shape) if broadcast_shape else 1
    utils.gems_assert_close(
        res_out, ref_out, dtype, equal_nan=True, reduce_dim=reduce_dim
    )


@pytest.mark.mse_loss
@pytest.mark.parametrize(
    "inp_shape, target_shape",
    [
        ((0,), (0,)),
        ((0, 4), (0, 4)),
        ((4,), (0, 4)),
        ((0, 4), (1, 4)),
    ],
)
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mse_loss_empty(inp_shape, target_shape, reduction, dtype):
    inp = torch.empty(inp_shape, dtype=dtype, device=flag_gems.device)
    target = torch.empty(target_shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target, True)

    ref_out = torch.ops.aten.mse_loss(ref_inp, ref_target, reduction)
    res_out = flag_gems.mse_loss(inp, target, reduction=reduction)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
