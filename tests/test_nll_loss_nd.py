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

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend nll_loss forward failures are tracked in the Ascend daily "
        "blacklist (tests/test_nll_loss_forward.py)"
    ),
)

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    NLL_LOSS_ND_SHAPES = [(2, 3, 4, 5)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    NLL_LOSS_ND_SHAPES = [(2, 32), (16, 50, 128), (4, 3, 5, 5), (2, 10, 8, 16, 16)]

random.seed(time.time() // 100)


@pytest.mark.nll_loss_nd
@pytest.mark.nll_loss_nd_forward
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", NLL_LOSS_ND_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("ignore_index", [1, 200, -100])
def test_nll_loss_nd_forward(shape, dtype, ignore_index, reduction, weight):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    dim = 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, shape[dim], target_shape, device=flag_gems.device)

    if weight:
        weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    else:
        weight = None

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.nll_loss(
        ref_inp, ref_target, ref_weight, reduction=reduction, ignore_index=ignore_index
    )
    res_out, _ = flag_gems.nll_loss_nd_forward(
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
    )
    reduce_dim = 1 if reduction == "none" else target.numel()
    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=reduce_dim, equal_nan=True
    )


@pytest.mark.nll_loss_nd_backward
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("shape", NLL_LOSS_ND_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("ignore_index", [1, 200, -100])
def test_nll_loss_nd_backward(shape, dtype, ignore_index, reduction, weight):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        np.random.seed(0)
        random.seed(0)

    dim = 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, shape[dim], target_shape, device=flag_gems.device)

    if weight:
        weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    else:
        weight = None

    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.nll_loss(
        ref_inp, ref_target, ref_weight, reduction=reduction, ignore_index=ignore_index
    )
    res_out, total_weight = flag_gems.nll_loss_nd_forward(
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
    )

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)

    res_in_grad = flag_gems.nll_loss_nd_backward(
        out_grad,
        inp,
        target,
        weight,
        {"none": 0, "mean": 1, "sum": 2}[reduction],
        ignore_index,
        total_weight,
    )

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.nll_loss_nd_forward
@pytest.mark.skipif(flag_gems.vendor_name != "enflame", reason="Enflame mean reduction")
@pytest.mark.parametrize("shape", [(256, 8), (3, 8, 9, 11)])
def test_enflame_nll_mean_multiple_programs(shape):
    # Two full blocks for 1D, two full blocks and a partial block for 2D.
    spatial = shape[2:]
    count = shape[0] * int(np.prod(spatial))
    target = (torch.arange(count) % shape[1]).reshape(shape[0], *spatial)
    weight = torch.arange(1, shape[1] + 1, dtype=torch.float32)
    x = -torch.arange(target.numel() * shape[1], dtype=torch.float32).reshape(shape)
    x = x.fmod(17)
    if spatial:
        forward = flag_gems.nll_loss2d_forward
        reference = torch.ops.aten.nll_loss2d_forward.default
    else:
        forward = flag_gems.nll_loss_forward
        reference = torch.ops.aten.nll_loss_forward.default

    expected = reference(x, target, weight, 1, 0)
    if not utils.int64_is_supported:
        target = target.int()
    args = [t.to(flag_gems.device) for t in (x, target, weight)]
    for op in (forward, flag_gems.nll_loss_nd_forward):
        loss, total_weight = op(*args, 1, 0)
        torch.testing.assert_close(loss.cpu(), expected[0])
        torch.testing.assert_close(total_weight.cpu(), expected[1])


@pytest.mark.nll_loss_nd_backward
@pytest.mark.skipif(flag_gems.vendor_name != "enflame", reason="GCU target indexing")
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_enflame_nll_nd_backward_ignored_target(reduction):
    x = torch.randn(2, 3, 5, requires_grad=True)
    target = torch.tensor([[1, -100, 2, 0, 1], [2, 0, 1, 2, -100]])
    weight = torch.tensor([1.0, 2.0, 3.0])
    ref = torch.nn.functional.nll_loss(
        x, target, weight, reduction=["none", "mean", "sum"][reduction]
    )
    grad = torch.randn_like(ref)
    (expected,) = torch.autograd.grad(ref, x, grad)

    if not utils.int64_is_supported:
        target = target.int()
    args = [t.to(flag_gems.device) for t in (x.detach(), target, weight)]
    _, total = flag_gems.nll_loss_nd_forward(*args, reduction, -100)
    actual = flag_gems.nll_loss_nd_backward(
        grad.to(flag_gems.device), *args, reduction, -100, total
    )
    torch.testing.assert_close(actual.cpu(), expected)
