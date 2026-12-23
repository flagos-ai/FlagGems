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


@pytest.mark.to_sparse_backward
@pytest.mark.parametrize("shape", [(4, 8), (2, 3, 5)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_to_sparse_backward_sparse_grad(shape, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    sparse = input.to_sparse()

    # gradient of the sparse result: build a sparse COO gradient by scattering
    # random values at the sparse result's indices (randn_ has no SparseCUDA
    # kernel, so the values are drawn dense and wrapped)
    values = torch.randn(sparse.values().shape, dtype=dtype, device=flag_gems.device)
    grad_sparse = torch.sparse_coo_tensor(
        sparse._indices(), values, sparse.shape
    ).coalesce()

    res = flag_gems.to_sparse_backward(grad_sparse, input)
    # the forward is a metadata re-wrap, so the dense gradient equals the
    # gradient materialised back to dense; build the expected value as a
    # reference copy so both sides live on the same device in quick-cpu mode
    ref_index = utils.to_reference(grad_sparse._indices(), False)
    ref_values = utils.to_reference(values, False)
    ref_sparse = torch.sparse_coo_tensor(ref_index, ref_values, sparse.shape).coalesce()
    ref = ref_sparse.to_dense()
    utils.gems_assert_close(res, ref, dtype)
    assert res.shape == input.shape


@pytest.mark.to_sparse_backward
@pytest.mark.parametrize("shape", [(4, 8), (2, 3, 5)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_to_sparse_backward_dense_grad(shape, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    res = flag_gems.to_sparse_backward(grad, input)
    assert res is not grad
    ref = utils.to_reference(grad, False)
    utils.gems_assert_close(res, ref, dtype)
