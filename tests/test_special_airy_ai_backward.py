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


@pytest.mark.special_airy_ai_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_special_airy_ai_backward(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.special.airy_ai(ref_inp)
    res_out = flag_gems.special_airy_ai(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)

    # ATen defines no derivative for airy_ai; route through a differentiable
    # consumer so the zero-gradient contribution is observable.
    weights = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_weights = utils.to_reference(weights, True)

    ref_out2 = ref_out * ref_weights
    res_out2 = res_out * weights

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad, _ = torch.autograd.grad(
        ref_out2,
        (ref_inp, ref_weights),
        ref_grad,
        allow_unused=True,
        materialize_grads=True,
    )
    res_in_grad, _ = torch.autograd.grad(
        res_out2, (inp, weights), out_grad, allow_unused=True, materialize_grads=True
    )

    # The airy_ai contributes zero gradient, so the input gradient is zero exactly.
    utils.gems_assert_equal(res_in_grad, utils.to_reference(torch.zeros_like(inp)))
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.special_airy_ai_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_airy_ai_backward_non_contiguous(dtype):
    # Non-contiguous (transposed) inputs must produce the same gradients as
    # their contiguous counterparts.
    inp = torch.randn((4, 5), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp = inp.transpose(0, -1)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.special.airy_ai(ref_inp)
    res_out = flag_gems.special_airy_ai(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)

    weights = torch.randn((5, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_weights = utils.to_reference(weights, True)

    ref_out2 = ref_out * ref_weights
    res_out2 = res_out * weights

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad, _ = torch.autograd.grad(
        ref_out2,
        (ref_inp, ref_weights),
        ref_grad,
        allow_unused=True,
        materialize_grads=True,
    )
    res_in_grad, _ = torch.autograd.grad(
        res_out2, (inp, weights), out_grad, allow_unused=True, materialize_grads=True
    )

    utils.gems_assert_equal(res_in_grad, utils.to_reference(torch.zeros_like(inp)))
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.special_airy_ai_backward
def test_special_airy_ai_backward_empty(dtype=torch.float32):
    inp = torch.empty(
        (0,), dtype=torch.float32, device=flag_gems.device
    ).requires_grad_()
    res_out = flag_gems.special_airy_ai(inp)
    assert res_out.numel() == 0

    out_grad = torch.empty_like(res_out)
    (res_in_grad,) = torch.autograd.grad(res_out, inp, out_grad, allow_unused=True)
    assert res_in_grad is None or res_in_grad.numel() == 0
