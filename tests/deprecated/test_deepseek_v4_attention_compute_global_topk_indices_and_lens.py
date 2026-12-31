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
import flag_gems.testing as fg_testing
from flag_gems import compute_global_topk_indices_and_lens

try:
    from vllm.v1.attention.ops.deepseek_v4_ops import (
        compute_global_topk_indices_and_lens as vllm_compute_global_topk_indices_and_lens,
    )

    _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS = True
except Exception:
    vllm_compute_global_topk_indices_and_lens = None
    _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS = False


def _native_compute_global_topk_indices_and_lens(
    topk_indices,
    token_to_req_indices,
    block_table,
    block_size,
    is_valid_token,
):
    """Native PyTorch reference for compute_global_topk_indices_and_lens."""
    num_tokens, topk_cols = topk_indices.shape
    global_indices = torch.full_like(topk_indices, -1)
    lens = torch.zeros((num_tokens,), device=topk_indices.device, dtype=torch.int32)
    for token in range(num_tokens):
        req = int(token_to_req_indices[token].item())
        count = 0
        for i in range(topk_cols):
            local = int(topk_indices[token, i].item())
            if local >= 0:
                block_idx = local // block_size
                block_off = local % block_size
                global_indices[token, i] = (
                    block_table[req, block_idx] * block_size + block_off
                )
                count += 1
        lens[token] = count if int(is_valid_token[token].item()) else 0
    return global_indices, lens


@pytest.mark.parametrize(
    ("topk_values", "req_values", "block_table_values", "valid_values", "block_size"),
    [
        (
            [[0, 3, -1, 7], [2, -1, 4, 5], [1, 0, -1, -1]],
            [0, 1, 0],
            [[5, 6], [9, 10]],
            [1, 1, 0],
            4,
        ),
        (
            [[0, 63, 64, 127], [128, -1, 191, 255], [7, 8, -1, -1]],
            [0, 1, 1],
            [[11, 12, 13, 14], [21, 22, 23, 24]],
            [1, 1, 0],
            64,
        ),
    ],
)
@pytest.mark.compute_global_topk_indices_and_lens
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend" and not torch.cuda.is_available(),
    reason="requires Ascend or CUDA",
)
def test_compute_global_topk_indices_and_lens_accuracy(
    topk_values, req_values, block_table_values, valid_values, block_size
):
    device = flag_gems.device
    topk_indices = torch.tensor(topk_values, device=device, dtype=torch.int32)
    token_to_req_indices = torch.tensor(req_values, device=device, dtype=torch.int32)
    block_table = torch.tensor(block_table_values, device=device, dtype=torch.int32)
    is_valid_token = torch.tensor(valid_values, device=device, dtype=torch.int32)

    actual_indices, actual_lens = compute_global_topk_indices_and_lens(
        topk_indices, token_to_req_indices, block_table, block_size, is_valid_token
    )

    expected = torch.full_like(topk_indices, -1)
    expected_lens = torch.zeros(
        (topk_indices.shape[0],), device=device, dtype=torch.int32
    )
    for token in range(topk_indices.shape[0]):
        req = int(token_to_req_indices[token].item())
        count = 0
        for i in range(topk_indices.shape[1]):
            local = int(topk_indices[token, i].item())
            if local >= 0:
                block_idx = local // block_size
                block_off = local % block_size
                expected[token, i] = (
                    block_table[req, block_idx] * block_size + block_off
                )
                count += 1
        expected_lens[token] = count if int(is_valid_token[token].item()) else 0

    fg_testing.assert_equal(actual_indices, expected)
    fg_testing.assert_equal(actual_lens, expected_lens)


@pytest.mark.compute_global_topk_indices_and_lens
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend"
    and (
        not torch.cuda.is_available()
        or not _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS
    ),
    reason="requires Ascend or CUDA with vLLM compute_global_topk_indices_and_lens",
)
def test_compute_global_topk_indices_and_lens_vllm_accuracy():
    device = flag_gems.device
    topk_indices = torch.tensor(
        [[0, 63, 64, 127], [128, -1, 191, 255], [7, 8, -1, -1]],
        device=device,
        dtype=torch.int32,
    )
    token_to_req_indices = torch.tensor([0, 1, 1], device=device, dtype=torch.int32)
    block_table = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24]], device=device, dtype=torch.int32
    )
    is_valid_token = torch.tensor([1, 1, 0], device=device, dtype=torch.int32)
    args = (topk_indices, token_to_req_indices, block_table, 64, is_valid_token)

    reference = (
        _native_compute_global_topk_indices_and_lens
        if flag_gems.vendor_name == "ascend"
        else vllm_compute_global_topk_indices_and_lens
    )
    actual_indices, actual_lens = compute_global_topk_indices_and_lens(*args)
    expected_indices, expected_lens = reference(*args)

    fg_testing.assert_equal(actual_indices, expected_indices)
    fg_testing.assert_equal(actual_lens, expected_lens)
