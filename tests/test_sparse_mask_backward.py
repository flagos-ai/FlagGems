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

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


@pytest.mark.sparse_mask_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_sparse_mask_backward(dtype):
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()
    ref_mask = utils.to_reference(mask, True)

    ref_out = torch.ops.aten.sparse_mask(ref_inp, ref_mask)
    res_out = flag_gems.sparse_mask(inp, mask)
    utils.gems_assert_equal(res_out.to_dense(), ref_out.to_dense().to(dtype))

    out_grad = torch.randn_like(res_out.to_dense())
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out.to_dense(), ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out.to_dense(), inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward_non_contiguous(dtype=torch.float64):
    # Non-contiguous (transposed) dense input must produce the same gradients
    # as its contiguous counterpart.
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp_nc = inp.t().requires_grad_()  # (4, 4) non-contiguous
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()

    ref_inp = utils.to_reference(inp_nc.contiguous(), True)
    ref_mask = utils.to_reference(mask, True)
    ref_out = torch.ops.aten.sparse_mask(ref_inp, ref_mask)
    res_out = flag_gems.sparse_mask(inp_nc, mask)
    utils.gems_assert_equal(res_out.to_dense(), ref_out.to_dense())

    out_grad = torch.randn_like(res_out.to_dense())
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out.to_dense(), ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out.to_dense(), inp_nc, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward_needs_input_grad(dtype=torch.float32):
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()

    res_out = flag_gems.sparse_mask(inp, mask)
    out_grad = torch.randn_like(res_out.to_dense())
    (res_in_grad,) = torch.autograd.grad(res_out.to_dense(), inp, out_grad)
    assert res_in_grad is not None
