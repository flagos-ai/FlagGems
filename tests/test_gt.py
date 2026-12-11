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
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (7, 9), (3, 4, 5)])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("operand", ["tensor", "broadcast", "scalar"])
@pytest.mark.parametrize("registered", [False, True])
def test_gt_native_nondifferentiability(dtype, shape, strided, operand, registered):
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
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2) if isinstance(inp2, torch.Tensor) else inp2
    ref_out = torch.gt(ref_inp1, ref_inp2)
    if registered:
        with flag_gems.use_gems():
            res_out = torch.gt(inp1, inp2)
    elif operand == "scalar":
        res_out = flag_gems.gt_scalar(inp1, inp2)
    else:
        res_out = flag_gems.gt(inp1, inp2)
    utils.gems_assert_equal(res_out, ref_out)
    for out in (ref_out, res_out):
        assert out.dtype == torch.bool
        assert not out.requires_grad
        assert out.grad_fn is None
    inputs = (inp1,) if operand == "scalar" else (inp1, inp2)
    for out in (torch.gt(inp1, inp2), res_out):
        weights = torch.randn(
            out.shape, dtype=dtype, device=flag_gems.device, requires_grad=True
        )
        grads = torch.autograd.grad(
            (out.to(dtype) * weights).sum(), (*inputs, weights), allow_unused=True
        )
        assert all(grad is None for grad in grads[:-1])
        utils.gems_assert_equal(grads[-1], out.to(dtype))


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
