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


@pytest.mark.sparse_compressed_tensor_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_sparse_compressed_tensor_backward(dtype):
    crow = torch.tensor([0, 2, 4], dtype=torch.int64, device=flag_gems.device)
    col = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=flag_gems.device)
    values = torch.randn(4, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_values = utils.to_reference(values, True)
    size = (2, 2)

    ref_out = torch.sparse_compressed_tensor(
        utils.to_reference(crow),
        utils.to_reference(col),
        ref_values,
        size,
        layout=torch.sparse_csr,
    )
    res_out = flag_gems.sparse_compressed_tensor(
        crow, col, values, size, layout=torch.sparse_csr
    )
    utils.gems_assert_equal(
        res_out.to_dense(), ref_out.to_dense().to(values.dtype)
    )

    out_grad = torch.randn(size, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_values_grad = torch.autograd.grad(ref_out.to_dense(), ref_values, ref_grad)[0]
    res_values_grad = torch.autograd.grad(res_out.to_dense(), values, out_grad)[0]

    utils.gems_assert_close(res_values_grad, ref_values_grad, dtype)


@pytest.mark.sparse_compressed_tensor_backward
def test_sparse_compressed_tensor_backward_csc(dtype=torch.float64):
    # CSC layout: plain/compressed indices swap but the values gradient is the same.
    ccol = torch.tensor([0, 2, 4], dtype=torch.int64, device=flag_gems.device)
    row = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=flag_gems.device)
    values = torch.randn(4, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_values = utils.to_reference(values, True)
    size = (2, 2)

    ref_out = torch.sparse_compressed_tensor(
        utils.to_reference(ccol),
        utils.to_reference(row),
        ref_values,
        size,
        layout=torch.sparse_csc,
    )
    res_out = flag_gems.sparse_compressed_tensor(
        ccol, row, values, size, layout=torch.sparse_csc
    )
    utils.gems_assert_equal(
        res_out.to_dense(), ref_out.to_dense().to(values.dtype)
    )

    out_grad = torch.randn(size, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_values_grad = torch.autograd.grad(ref_out.to_dense(), ref_values, ref_grad)[0]
    res_values_grad = torch.autograd.grad(res_out.to_dense(), values, out_grad)[0]

    utils.gems_assert_close(res_values_grad, ref_values_grad, dtype)


@pytest.mark.sparse_compressed_tensor_backward
def test_sparse_compressed_tensor_backward_non_contiguous_values(dtype=torch.float64):
    # Non-contiguous (strided) values must produce the same gradients as their
    # contiguous counterparts.
    crow = torch.tensor([0, 2, 4], dtype=torch.int64, device=flag_gems.device)
    col = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=flag_gems.device)
    values_src = torch.randn(4, 6, dtype=dtype, device=flag_gems.device)
    values = values_src[:, 0].requires_grad_()  # strided view
    ref_values = utils.to_reference(values.contiguous(), True)
    size = (2, 2)

    ref_out = torch.sparse_compressed_tensor(
        utils.to_reference(crow), utils.to_reference(col), ref_values,
        size, layout=torch.sparse_csr,
    )
    res_out = flag_gems.sparse_compressed_tensor(
        crow, col, values, size, layout=torch.sparse_csr
    )
    utils.gems_assert_equal(
        res_out.to_dense(), ref_out.to_dense().to(values.dtype)
    )

    out_grad = torch.randn(size, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_values_grad = torch.autograd.grad(ref_out.to_dense(), ref_values, ref_grad)[0]
    res_values_grad = torch.autograd.grad(res_out.to_dense(), values, out_grad)[0]

    utils.gems_assert_close(res_values_grad, ref_values_grad, dtype)


@pytest.mark.sparse_compressed_tensor_backward
def test_sparse_compressed_tensor_backward_needs_input_grad(dtype=torch.float32):
    crow = torch.tensor([0, 1], dtype=torch.int64, device=flag_gems.device)
    col = torch.tensor([0], dtype=torch.int64, device=flag_gems.device)
    values = torch.randn(1, dtype=dtype, device=flag_gems.device).requires_grad_()

    res_out = flag_gems.sparse_compressed_tensor(
        crow, col, values, (2, 2), layout=torch.sparse_csr
    )
    out_grad = torch.randn((2, 2), dtype=dtype, device=flag_gems.device)
    (res_values_grad,) = torch.autograd.grad(res_out.to_dense(), values, out_grad)
    assert res_values_grad is not None
