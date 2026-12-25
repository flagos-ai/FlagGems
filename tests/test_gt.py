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


@pytest.mark.gt
def test_gt_sampler_threshold(caplog):
    # #8301: the top-p mask broadcasts a single threshold over the vocabulary.
    values = torch.linspace(0, 1, 248320).view(1, -1)
    threshold = torch.tensor([[0.9]])
    ref = torch.gt(values, threshold)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.gt)):
        out = flag_gems.gt(values.to(flag_gems.device), threshold.to(flag_gems.device))
    assert f"{utils.gems_log_prefix(flag_gems.gt)} GT" in caplog.text
    torch.testing.assert_close(out.cpu(), ref)


@pytest.mark.gt
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.gt(ref_inp1, ref_inp2)
    res_out = flag_gems.gt(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gt
@pytest.mark.gt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (7, 9), (3, 4, 5)])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("operand", ["tensor", "broadcast", "scalar"])
def test_gt_native_nondifferentiability(dtype, shape, strided, operand):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        inp1 = inp1.transpose(0, -1)
    inp1.requires_grad_()
    if operand == "scalar":
        inp2 = 0.5
    else:
        other_shape = inp1.shape if operand == "tensor" else inp1.shape[-1:]
        inp2 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
        inp2.requires_grad_()
    weights = torch.randn_like(inp1)

    def run(fn, x, other, weight):
        out = fn(x, other)
        assert out.dtype == torch.bool
        assert not out.requires_grad
        assert out.grad_fn is None
        # Only the downstream weights participate in autograd.
        inputs = (x, other) if isinstance(other, torch.Tensor) else (x,)
        weight = weight.detach().requires_grad_()
        grads = torch.autograd.grad(
            (out.to(dtype) * weight).sum(), (*inputs, weight), allow_unused=True
        )
        assert all(grad is None for grad in grads[:-1])
        return out, grads[-1]

    ref, ref_grad = run(
        torch.gt,
        utils.to_reference(inp1),
        utils.to_reference(inp2) if isinstance(inp2, torch.Tensor) else inp2,
        utils.to_reference(weights),
    )
    out, grad = run(flag_gems.gt, inp1, inp2, weights)
    utils.gems_assert_equal(out, ref)
    utils.gems_assert_equal(grad, ref_grad)
    utils.gems_assert_equal(grad, utils.to_reference(out.to(dtype)))


@pytest.mark.gt
@pytest.mark.gt_scalar
@pytest.mark.gt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_scalar_rounding_no_grad(dtype):
    x = torch.tensor([1.0], device=flag_gems.device, dtype=dtype, requires_grad=True)
    threshold = 0.9999
    # Ascend compares the unrounded Python scalar in FP32. Use ATen's
    # wrapped-number semantics at the input precision for this boundary.
    ref_x = x.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(x)
    ref = torch.gt(ref_x, threshold)
    for fn in (flag_gems.gt, flag_gems.gt_scalar):
        out = fn(x, threshold)
        utils.gems_assert_equal(out, ref)
        assert out.grad_fn is None and not out.requires_grad


@pytest.mark.gt
@pytest.mark.gt_scalar
def test_gt_wrapped_integer_scalar():
    x = torch.tensor([-2, -1, 0], device=flag_gems.device, dtype=torch.int8)
    ref = torch.gt(x.cpu(), 255)
    for fn in (flag_gems.gt, flag_gems.gt_scalar):
        utils.gems_assert_equal(fn(x, 255), ref)


@pytest.mark.gt_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_scalar(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    inp2 = 0

    ref_out = torch.gt(ref_inp1, inp2)
    res_out = flag_gems.gt_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
