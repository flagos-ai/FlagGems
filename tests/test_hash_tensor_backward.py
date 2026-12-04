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


@pytest.mark.hash_tensor_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(7, 9), (3, 4, 5)])
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_hash_tensor_backward(dtype, shape, dim, keepdim):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    # The hash output is a uint64 tensor, which is non-differentiable in ATen.
    # Route both sides through a differentiable consumer so the zero-gradient
    # contribution of hash_tensor can be observed by the autograd engine.
    hash_weights = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    hash_weights = hash_weights.requires_grad_()
    ref_hash_weights = utils.to_reference(hash_weights, True)

    dim_arg = [dim]

    ref_hash = torch.ops.aten.hash_tensor(ref_inp, dim_arg, keepdim=keepdim, mode=0)
    res_hash = flag_gems.hash_tensor(inp, dim_arg, keepdim=keepdim, mode=0)
    utils.gems_assert_equal(res_hash, ref_hash)

    ref_out = ref_hash.to(dtype) * ref_hash_weights
    res_out = res_hash.to(dtype) * hash_weights

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_inp_grad, _ = torch.autograd.grad(
        ref_out, (ref_inp, ref_hash_weights), ref_grad, allow_unused=True
    )
    res_inp_grad, _ = torch.autograd.grad(
        res_out, (inp, hash_weights), out_grad, allow_unused=True
    )

    # The hash contributes zero gradient, so the input gradient is zero exactly.
    utils.gems_assert_equal(res_inp_grad, torch.zeros_like(inp))


@pytest.mark.hash_tensor_backward
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_hash_tensor_backward_int_dtypes(dtype):
    inp = torch.randint(
        -1000, 1000, (4, 8), device=flag_gems.device, dtype=dtype
    ).requires_grad_()
    ref_inp = utils.to_reference(inp)

    hash_weights = torch.randn((4,), dtype=torch.float32, device=flag_gems.device)
    hash_weights = hash_weights.requires_grad_()
    ref_hash_weights = utils.to_reference(hash_weights, True)

    ref_hash = torch.ops.aten.hash_tensor(ref_inp, [0], keepdim=False, mode=0)
    res_hash = flag_gems.hash_tensor(inp, [0], keepdim=False, mode=0)
    utils.gems_assert_equal(res_hash, ref_hash)

    # Integer inputs have no grad at all; only the differentiable consumer gets a
    # gradient path. Verify the hash op does not error under a grad-enabled graph.
    ref_out = ref_hash.to(torch.float32) * ref_hash_weights
    res_out = res_hash.to(torch.float32) * hash_weights

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    _, ref_w_grad = torch.autograd.grad(
        ref_out, (ref_inp, ref_hash_weights), ref_grad, allow_unused=True
    )
    _, res_w_grad = torch.autograd.grad(
        res_out, (inp, hash_weights), out_grad, allow_unused=True
    )

    utils.gems_assert_close(res_w_grad, ref_w_grad, torch.float32)
