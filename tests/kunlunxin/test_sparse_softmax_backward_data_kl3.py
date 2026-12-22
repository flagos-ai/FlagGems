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

import importlib

import pytest
import torch
import triton

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin"
    or triton.runtime.driver.active.get_current_target().arch != 3,
    reason="requires Kunlunxin KL3",
)


def to_reference(tensor):
    # Native sparse CUDA operations call a CUB transform unavailable on KL3.
    return tensor.cpu()


def softmax_input(inp):
    return torch.ops.aten._sparse_softmax(inp.cpu(), 1).to(inp.device)


def backward_reference(grad, output, dim, self_tensor):
    return torch.ops.aten._sparse_softmax_backward_data(
        grad.cpu(), output.cpu(), dim, self_tensor.cpu()
    )


def check_coalesce(src):
    # Device coalesce uses the same backend, so use CPU for the oracle.
    impl = importlib.import_module(flag_gems._sparse_softmax_backward_data.__module__)
    indices, values, nnz = impl._coalesce_rows(src)
    ref = src.cpu().coalesce()
    assert nnz == ref._nnz()
    assert torch.equal(indices.cpu(), ref.indices())
    utils.gems_assert_equal(values, ref.values())


@pytest.mark.sparse_softmax_backward_data
@pytest.mark.parametrize("width", [33, 257])
def test_sparse_softmax_backward_missing_rows_kl3(width):
    # Row 3 has no gradient and lies beyond the last stored gradient key.
    # Dimension 1 leaves a dense tail spanning multiple reduction tiles.
    shape = (4, 2, width)
    values = torch.arange(6 * width, dtype=torch.float32).reshape(3, 2, width)
    grad = torch.sparse_coo_tensor([[0, 0, 2]], values.remainder(7) / 8, shape)
    output = torch.sparse_coo_tensor([[0, 2, 3]], torch.full_like(values, 0.5), shape)
    ref = backward_reference(grad, output, 1, output).coalesce()
    device = flag_gems.device
    grad, output = grad.to(device), output.to(device)
    check_coalesce(grad)
    result = flag_gems._sparse_softmax_backward_data(grad, output, 1, output).coalesce()
    utils.gems_assert_equal(result.indices(), ref.indices())
    utils.gems_assert_close(result.values(), ref.values(), torch.float32)
