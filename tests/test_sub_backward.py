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


@pytest.mark.sub_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((0,), (0,)),
        ((7, 9), (7, 9)),
        ((3, 4, 5), (5,)),
        ((5,), (3, 4, 5)),
        ((3, 1, 5), (1, 4, 5)),
    ],
)
def test_sub_backward(shape_a, shape_b, dtype):
    # Non-contiguous transposed views exercise the broadcast/stride handling:
    # allocate a contiguous reversed-shape buffer and view it as the original
    # shape via permute, so the operands keep their broadcastable shapes while
    # carrying reversed strides.
    inp1 = (
        torch.randn(shape_a[::-1], dtype=dtype, device=flag_gems.device)
        .permute(tuple(range(shape_a.__len__()))[::-1])
        .requires_grad_()
    )
    inp2 = (
        torch.randn(shape_b[::-1], dtype=dtype, device=flag_gems.device)
        .permute(tuple(range(shape_b.__len__()))[::-1])
        .requires_grad_()
    )
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2)
    res_out = flag_gems.sub(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype)
    utils.gems_assert_close(res_g2, ref_g2, dtype)


@pytest.mark.sub_backward
@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_sub_backward_alpha(alpha):
    shape = (6, 8)
    dtype = torch.float32
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.sub(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.sub(inp1, inp2, alpha=alpha)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(ref_out, (ref_inp1, ref_inp2), ref_grad)
    res_g1, res_g2 = torch.autograd.grad(res_out, (inp1, inp2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype)
    utils.gems_assert_close(res_g2, ref_g2, dtype)


@pytest.mark.sub_backward
def test_sub_backward_needs_input_grad():
    dtype = torch.float32
    # Verify the needs_input_grad branches: an input with requires_grad=False
    # receives no gradient computation.
    inp1 = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp2 = torch.randn((4, 4), dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.sub(inp1, inp2)
    out_grad = torch.randn_like(res_out)
    (res_g1,) = torch.autograd.grad(res_out, inp1, out_grad)
    assert res_g1 is not None
