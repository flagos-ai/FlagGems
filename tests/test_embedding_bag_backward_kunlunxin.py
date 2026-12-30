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

"""Kunlunxin (XPU) specific contracts for embedding_bag backward.

The backend implementation has dedicated validation kernels, a small-input
grouping fast path and a large-input radix-sort grouping path.  These tests
pin the block-boundary validation and both dense grouping paths.
"""

import pytest
import torch

import flag_gems
from flag_gems import _embedding_bag, _embedding_bag_backward

from .test_embedding_bag import _inputs
from .test_embedding_bag_backward import _backward_oracle, _check_backward_result

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin validator block bounds and dense grouping paths",
)


@pytest.mark.embedding_bag_backward
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_embedding_bag_backward_validate_partial_block(index_dtype):
    """Short dense MAX inputs must not read past mapping/offsets on inactive lanes."""
    device = flag_gems.device
    grad = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32, device=device)
    indices = torch.tensor([1, 2, 3], dtype=index_dtype, device=device)
    offsets = torch.tensor([0], dtype=index_dtype, device=device)
    mapping = torch.tensor([0, 0, 0], dtype=index_dtype, device=device)
    sizes = torch.tensor([3], dtype=index_dtype, device=device)
    maximum = torch.tensor([[1, 2, 3, 1, 2]], dtype=index_dtype, device=device)
    result = _embedding_bag_backward(
        grad, indices, offsets, mapping, sizes, maximum, 8, False, 2, False, None, 0
    )
    expected = _backward_oracle(
        grad, indices, mapping, sizes, maximum, 8, 2, False, False, 0
    )
    _check_backward_result(result, expected, grad.dtype, 5)


@pytest.mark.embedding_bag_backward
def test_embedding_bag_backward_sparse_interior_mapping_decrease():
    """A decreasing pair inside the first sparse block must be rejected even with valid endpoints."""
    num_indices = 64
    rows = (torch.arange(num_indices, dtype=torch.int64) % 4 + 1).tolist()
    split = num_indices // 2
    weight, indices, offsets = _inputs(
        rows, [0, split, num_indices], torch.float32, torch.int64, 9
    )
    output, mapping, sizes, maximum = _embedding_bag(
        weight, indices, offsets, mode=0, include_last_offset=True, padding_idx=0
    )
    # Bag endpoints stay valid (mapping[0] = mapping[31] = 0,
    # mapping[32] = mapping[63] = 1); only the first-block interior decreases.
    mapping[2] = 1
    mapping[3] = 0
    with pytest.raises(
        RuntimeError, match="offset2bag does not match the bag boundaries"
    ):
        _embedding_bag_backward(
            torch.ones_like(output),
            indices,
            offsets,
            mapping,
            sizes,
            maximum,
            8,
            False,
            0,
            True,
            None,
            0,
        )


@pytest.mark.embedding_bag_backward
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("num_indices", [33, 4200])
def test_embedding_bag_backward_dense_grouping_paths(mode, num_indices):
    """Exercise fast dense grouping and the large radix-sort grouping path."""
    device = flag_gems.device
    dim = 9
    num_weights = 1025
    rows = torch.arange(num_indices, dtype=torch.int64) % 1024 + 1
    split = num_indices // 2
    generator = torch.Generator().manual_seed(2026)
    weight = (
        torch.randn((num_weights, dim), generator=generator, dtype=torch.float64)
        .to(torch.float32)
        .to(device)
    )
    indices = rows.to(device)
    offsets = torch.tensor([0, split, num_indices], dtype=torch.int64, device=device)
    output, mapping, sizes, maximum = _embedding_bag(
        weight, indices, offsets, mode=mode, include_last_offset=True, padding_idx=0
    )
    grad = torch.randn_like(output)
    actual = _embedding_bag_backward(
        grad,
        indices,
        offsets,
        mapping,
        sizes,
        maximum,
        num_weights,
        False,
        mode,
        False,
        None,
        0,
    )
    expected = _backward_oracle(
        grad,
        indices,
        mapping,
        sizes,
        maximum,
        num_weights,
        mode,
        False,
        False,
        0,
    )
    _check_backward_result(actual, expected, grad.dtype, dim)


@pytest.mark.embedding_bag_backward
@pytest.mark.parametrize("mode", [0, 1])
def test_embedding_bag_backward_sparse_large(mode):
    """Exercise the parallel (multi-block) sparse prefix path (n > 4096)."""
    device = flag_gems.device
    n, dim, num_weights = 8192, 9, 64
    split = n // 2
    rows = torch.arange(n, dtype=torch.int64) % num_weights
    indices = rows.to(device)
    offsets = torch.tensor([0, split, n], dtype=torch.int64, device=device)
    weight = torch.randn((num_weights, dim), dtype=torch.float32, device=device)
    output, mapping, sizes, maximum = _embedding_bag(
        weight, indices, offsets, mode=mode, include_last_offset=True, padding_idx=0
    )
    grad = torch.randn_like(output)
    actual = _embedding_bag_backward(
        grad,
        indices,
        offsets,
        mapping,
        sizes,
        maximum,
        num_weights,
        False,
        mode,
        True,
        None,
        0,
    )
    expected = _backward_oracle(
        grad,
        indices,
        mapping,
        sizes,
        maximum,
        num_weights,
        mode,
        False,
        True,
        0,
    )
    _check_backward_result(actual, expected, grad.dtype, dim)
