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


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "input_shape, index_shape",
    [
        ((8,), (4,)),
        ((4, 5), (4, 5)),
        ((4, 5), (3,)),
        ((2, 3, 4), (6, 2)),
    ],
)
def test_take_backward(input_shape, index_shape, dtype):
    numel = 1
    for s in input_shape:
        numel *= s
    inp = torch.randn(
        input_shape, dtype=dtype, device=flag_gems.device
    ).requires_grad_()
    index = torch.randint(0, numel, index_shape, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_index = utils.to_reference(index)

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    # Small integer gradients keep repeated-index accumulation exact for fp16
    # and bfloat16 regardless of GPU atomic scatter order.
    out_grad = torch.randint(-2, 3, res_out.shape, device=flag_gems.device).to(dtype)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_take_backward_non_contiguous(dtype):
    # Non-contiguous (transposed) input must produce the same gradients as its
    # contiguous counterpart: take flattens in row-major order, so the
    # transposed view is materialized first.
    inp = torch.randn((5, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp_nc = inp.t().requires_grad_()  # (4, 5) non-contiguous
    index = torch.randint(0, 20, (6,), device=flag_gems.device)

    ref_inp = utils.to_reference(inp_nc.contiguous(), True)
    # to_reference() relocates the reference operands to CPU in --ref cpu
    # mode; the index tensor must live on the same device.
    ref_index = utils.to_reference(index, True).long()
    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp_nc, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp_nc, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
def test_take_backward_repeated_indices(dtype=torch.float32):
    # Repeated indices scatter-add: the gradient accumulates at the position.
    inp = torch.randn((4,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    # to_reference() relocates the reference operands to CPU in --ref cpu
    # mode; the index tensor must live on the same device.
    index = torch.tensor([1, 1, 1], device=flag_gems.device)
    ref_index = utils.to_reference(index, True).long()

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)

    out_grad = torch.tensor([1.0, 2.0, 4.0], device=flag_gems.device, dtype=dtype)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    assert torch.allclose(
        res_in_grad, torch.tensor([0.0, 7.0, 0.0, 0.0], device=flag_gems.device)
    )
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_take_backward_negative_indices(dtype):
    inp = torch.randn((8,), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    index = torch.tensor(
        [0, -1, 2, -3, 2, -1, -8], dtype=torch.int64, device=flag_gems.device
    )
    ref_index = utils.to_reference(index, True).long()

    ref_out = torch.take(ref_inp, ref_index)
    res_out = flag_gems.take(inp, index)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_grad = utils.to_reference(out_grad, True)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    expected = torch.tensor(
        [8.0, 0.0, 8.0, 0.0, 0.0, 4.0, 0.0, 8.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    torch.testing.assert_close(res_in_grad, expected)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.take_backward
def test_take_backward_needs_input_grad(dtype=torch.float32):
    # index is an integer tensor: it never receives a gradient.
    inp = torch.randn((6,), dtype=dtype, device=flag_gems.device).requires_grad_()
    index = torch.randint(0, 6, (3,), device=flag_gems.device)

    res_out = flag_gems.take(inp, index)
    out_grad = torch.randn_like(res_out)
    (res_g,) = torch.autograd.grad(res_out, inp, out_grad)
    assert res_g is not None
