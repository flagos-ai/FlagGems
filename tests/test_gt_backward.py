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


@pytest.mark.gt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(0,), (7, 9), (3, 4, 5)])
@pytest.mark.parametrize("strided", [False, True])
def test_gt_backward(dtype, shape, strided):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        inp1 = inp1.transpose(0, -1)
        inp2 = inp2.transpose(0, -1)
    inp1 = inp1.requires_grad_()
    inp2 = inp2.requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    # The comparison output is a bool tensor, which is non-differentiable in ATen.
    # Route both sides through a differentiable consumer so the zero-gradient
    # contribution of the comparison can be observed by the autograd engine.
    mask_weights = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        mask_weights = mask_weights.transpose(0, -1)
    mask_weights = mask_weights.requires_grad_()
    ref_mask_weights = utils.to_reference(mask_weights, True)

    ref_mask = torch.gt(ref_inp1, ref_inp2)
    res_mask = flag_gems.gt(inp1, inp2)
    utils.gems_assert_equal(res_mask, ref_mask)

    ref_out = ref_mask.to(dtype) * ref_mask_weights
    res_out = res_mask.to(dtype) * mask_weights

    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if strided and len(shape) > 1:
        out_grad = out_grad.transpose(0, -1)
    ref_grad = utils.to_reference(out_grad, True)

    ref_inp1_grad, ref_inp2_grad, _ = torch.autograd.grad(
        ref_out, (ref_inp1, ref_inp2, ref_mask_weights), ref_grad
    )
    res_inp1_grad, res_inp2_grad, _ = torch.autograd.grad(
        res_out, (inp1, inp2, mask_weights), out_grad
    )

    utils.gems_assert_close(res_inp1_grad, ref_inp1_grad, dtype)
    utils.gems_assert_close(res_inp2_grad, ref_inp2_grad, dtype)


@pytest.mark.gt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_scalar_backward(dtype):
    inp = torch.randn((5, 6), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    mask_weights = torch.randn(
        (5, 6), dtype=dtype, device=flag_gems.device
    ).requires_grad_()
    ref_mask_weights = utils.to_reference(mask_weights, True)

    ref_mask = torch.gt(ref_inp, 0.5)
    res_mask = flag_gems.gt(inp, 0.5)
    utils.gems_assert_equal(res_mask, ref_mask)

    ref_out = ref_mask.to(dtype) * ref_mask_weights
    res_out = res_mask.to(dtype) * mask_weights

    out_grad = torch.randn((5, 6), dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    (ref_inp_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    (res_inp_grad,) = torch.autograd.grad(res_out, inp, out_grad)

    utils.gems_assert_close(res_inp_grad, ref_inp_grad, dtype)


@pytest.mark.gt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_gt_backward_broadcast(dtype):
    inp1 = torch.randn((3, 4, 5), dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn((5,), dtype=dtype, device=flag_gems.device)
    inp1 = inp1.requires_grad_()
    inp2 = inp2.requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    mask_weights = torch.randn(
        (3, 4, 5), dtype=dtype, device=flag_gems.device
    ).requires_grad_()
    ref_mask_weights = utils.to_reference(mask_weights, True)

    ref_mask = torch.gt(ref_inp1, ref_inp2)
    res_mask = flag_gems.gt(inp1, inp2)
    utils.gems_assert_equal(res_mask, ref_mask)

    ref_out = ref_mask.to(dtype) * ref_mask_weights
    res_out = res_mask.to(dtype) * mask_weights

    out_grad = torch.randn((3, 4, 5), dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_inp1_grad, ref_inp2_grad, _ = torch.autograd.grad(
        ref_out, (ref_inp1, ref_inp2, ref_mask_weights), ref_grad
    )
    res_inp1_grad, res_inp2_grad, _ = torch.autograd.grad(
        res_out, (inp1, inp2, mask_weights), out_grad
    )

    utils.gems_assert_close(res_inp1_grad, ref_inp1_grad, dtype)
    # The comparison contributes zero gradient, so the broadcast operand gradient
    # reduces to zero exactly.
    utils.gems_assert_equal(res_inp2_grad, torch.zeros_like(inp2))
