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
    SMOOTH_IGNORE_SHAPE = [(0.1, 1, utils.REDUCTION_SHAPES[0])]
    CROSS_ENTROPY_LOSS_REDUCTION = ["mean"]
    SMOOTH_SHAPE = [(0.1, utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    SMOOTH_IGNORE_SHAPE = list(zip([0, 0.1, 1], [1, 200, -100], utils.REDUCTION_SHAPES))
    CROSS_ENTROPY_LOSS_REDUCTION = ["mean", "none", "sum"]
    SMOOTH_SHAPE = list(zip([1, 0.1, 0], utils.REDUCTION_SHAPES))

random.seed(time.time() // 100)


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("label_smoothing, ignore_index, shape", SMOOTH_IGNORE_SHAPE)
@pytest.mark.parametrize("reduction", CROSS_ENTROPY_LOSS_REDUCTION)
@pytest.mark.parametrize("weight", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_cross_entropy_loss_indices(
    shape, dtype, weight, ignore_index, reduction, label_smoothing
):
    dim = 1
    up_limit = shape[dim] - 1
    target_shape = list(shape)
    del target_shape[dim]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randint(0, up_limit, target_shape, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target)

    if weight:
        wgt = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
        ref_wgt = utils.to_reference(wgt, True)
    else:
        wgt = None
        ref_wgt = None

    ref_out = torch.nn.functional.cross_entropy(
        ref_inp,
        ref_target,
        weight=ref_wgt,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )

    res_out = flag_gems.cross_entropy_loss(
        inp,
        target,
        weight=wgt,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("label_smoothing, shape", SMOOTH_SHAPE)
@pytest.mark.parametrize("reduction", CROSS_ENTROPY_LOSS_REDUCTION)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_cross_entropy_loss_probabilities(shape, dtype, reduction, label_smoothing):
    dim = 1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    target = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(shape[dim], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_target = utils.to_reference(target, True)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.cross_entropy(
        ref_inp,
        ref_target,
        weight=ref_weight,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )
    res_out = flag_gems.cross_entropy_loss(
        inp, target, weight=weight, reduction=reduction, label_smoothing=label_smoothing
    )

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[dim])

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)
    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("offset", [-1000.0, 1e8])
@pytest.mark.parametrize("target_type", ["indices", "smoothed", "probabilities"])
def test_cross_entropy_shifted_logits(offset, target_type, caplog):
    x = torch.full((2, 17), offset, device=flag_gems.device, requires_grad=True)
    target = torch.tensor([0, 1], device=x.device)
    if target_type == "probabilities":
        target = torch.nn.functional.one_hot(target, 17).float()
    smoothing = 0.1 if target_type == "smoothed" else 0.0
    op = flag_gems.cross_entropy_loss
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(x, target, label_smoothing=smoothing)
    assert f"{utils.gems_log_prefix(op)} CROSS_ENTROPY_LOSS" in caplog.text
    ref = utils.to_reference(x).detach().requires_grad_()
    expected = torch.nn.functional.cross_entropy(
        ref, utils.to_reference(target), label_smoothing=smoothing
    )
    utils.gems_assert_close(result, expected, x.dtype)
    result.backward()
    expected.backward()
    utils.gems_assert_close(x.grad, ref.grad, x.dtype)


@pytest.mark.cross_entropy_loss
def test_cross_entropy_ignored_infinite_logit(caplog):
    x = torch.zeros((2, 17), device=flag_gems.device)
    x[0, 1] = -torch.inf
    target = torch.tensor([1, 2], device=x.device)
    op = flag_gems.cross_entropy_loss
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(x, target, ignore_index=1, reduction="none")
    assert f"{utils.gems_log_prefix(op)} CROSS_ENTROPY_LOSS" in caplog.text
    expected = torch.nn.functional.cross_entropy(
        utils.to_reference(x),
        utils.to_reference(target),
        ignore_index=1,
        reduction="none",
    )
    utils.gems_assert_close(result, expected, x.dtype)


@pytest.mark.cross_entropy_loss
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_cross_entropy_empty_batch(reduction, caplog):
    x = torch.empty((0, 17), device=flag_gems.device, requires_grad=True)
    target = torch.empty(0, dtype=torch.long, device=x.device)
    op = flag_gems.cross_entropy_loss
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(x, target, reduction=reduction)
    assert f"{utils.gems_log_prefix(op)} CROSS_ENTROPY_LOSS" in caplog.text
    expected = torch.nn.functional.cross_entropy(
        utils.to_reference(x), utils.to_reference(target), reduction=reduction
    )
    utils.gems_assert_equal(result, expected, equal_nan=True)
    result.sum().backward()
    assert x.grad.shape == x.shape
