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
from flag_gems import combine_topk_swa_indices

try:
    from vllm.v1.attention.ops.deepseek_v4_ops import (
        combine_topk_swa_indices as vllm_combine_topk_swa_indices,
    )

    _HAS_VLLM_COMBINE_TOPK_SWA_INDICES = True
except Exception:
    vllm_combine_topk_swa_indices = None
    _HAS_VLLM_COMBINE_TOPK_SWA_INDICES = False


def _native_combine_topk_swa_indices(
    topk_indices,
    query_start_loc,
    seq_lens,
    gather_lens,
    window_size,
    compress_ratio,
    topk,
    M,
    N,
):
    """Native PyTorch reference for combine_topk_swa_indices."""
    num_tokens = topk_indices.shape[0]
    combined_topk = (topk + window_size + 127) // 128 * 128
    combined = torch.full(
        (num_tokens, combined_topk),
        -1,
        device=topk_indices.device,
        dtype=torch.int32,
    )
    lens = torch.empty((num_tokens,), device=topk_indices.device, dtype=torch.int32)
    base = int(query_start_loc[0].item())
    for batch in range(seq_lens.numel()):
        start = int(query_start_loc[batch].item()) - base
        end = int(query_start_loc[batch + 1].item()) - base
        query_len = end - start
        seq_len = int(seq_lens[batch].item())
        gather_len = int(gather_lens[batch].item())
        start_pos = seq_len - query_len
        gather_start = seq_len - gather_len
        for token_idx in range(start, end):
            token_in_query = token_idx - start
            pos = start_pos + token_in_query
            topk_len = min((pos + 1) // compress_ratio, topk)
            swa_len = min(pos + 1, window_size)
            if topk_len:
                combined[token_idx, :topk_len] = (
                    topk_indices[token_idx, :topk_len] + M * batch
                )
            for j in range(swa_len):
                combined[token_idx, topk_len + j] = (
                    M * batch + N + j + pos - swa_len + 1 - gather_start
                )
            lens[token_idx] = topk_len + swa_len
    return combined, lens


@pytest.mark.parametrize(
    (
        "topk_values",
        "query_start_values",
        "seq_len_values",
        "gather_len_values",
        "window_size",
        "compress_ratio",
        "topk",
        "M",
        "N",
    ),
    [
        (
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            [0, 2, 3],
            [8, 10],
            [8, 10],
            4,
            2,
            4,
            64,
            16,
        ),
        (
            [
                [100, 101, 102, 103],
                [110, 111, 112, 113],
                [120, 121, 122, 123],
                [130, 131, 132, 133],
                [140, 141, 142, 143],
            ],
            [0, 3, 5],
            [6, 4],
            [4, 3],
            3,
            2,
            4,
            20,
            8,
        ),
    ],
)
@pytest.mark.combine_topk_swa_indices
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend" and not torch.cuda.is_available(),
    reason="requires Ascend or CUDA",
)
def test_combine_topk_swa_indices_accuracy(
    topk_values,
    query_start_values,
    seq_len_values,
    gather_len_values,
    window_size,
    compress_ratio,
    topk,
    M,
    N,
):
    device = flag_gems.device
    topk_indices = torch.tensor(topk_values, device=device, dtype=torch.int32)
    query_start_loc = torch.tensor(query_start_values, device=device, dtype=torch.int32)
    seq_lens = torch.tensor(seq_len_values, device=device, dtype=torch.int32)
    gather_lens = torch.tensor(gather_len_values, device=device, dtype=torch.int32)

    actual, actual_lens = combine_topk_swa_indices(
        topk_indices,
        query_start_loc,
        seq_lens,
        gather_lens,
        window_size,
        compress_ratio,
        topk,
        M,
        N,
    )

    expected = torch.full_like(actual, -1)
    expected_lens = torch.empty_like(actual_lens)
    for batch in range(seq_lens.numel()):
        start = int(query_start_loc[batch].item()) - int(query_start_loc[0].item())
        end = int(query_start_loc[batch + 1].item()) - int(query_start_loc[0].item())
        query_len = end - start
        seq_len = int(seq_lens[batch].item())
        gather_len = int(gather_lens[batch].item())
        start_pos = seq_len - query_len
        gather_start = seq_len - gather_len
        for token_idx in range(start, end):
            token_in_query = token_idx - start
            pos = start_pos + token_in_query
            topk_len = min((pos + 1) // compress_ratio, topk)
            swa_len = min(pos + 1, window_size)
            if topk_len:
                expected[token_idx, :topk_len] = (
                    topk_indices[token_idx, :topk_len] + M * batch
                )
            for j in range(swa_len):
                expected[token_idx, topk_len + j] = (
                    M * batch + N + j + pos - swa_len + 1 - gather_start
                )
            expected_lens[token_idx] = topk_len + swa_len

    fg_testing.assert_equal(actual, expected)
    fg_testing.assert_equal(actual_lens, expected_lens)


@pytest.mark.combine_topk_swa_indices
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend"
    and (not torch.cuda.is_available() or not _HAS_VLLM_COMBINE_TOPK_SWA_INDICES),
    reason="requires Ascend or CUDA with vLLM combine_topk_swa_indices",
)
def test_combine_topk_swa_indices_vllm_accuracy():
    device = flag_gems.device
    topk_indices = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
        device=device,
        dtype=torch.int32,
    )
    query_start_loc = torch.tensor([0, 2, 3], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([8, 10], device=device, dtype=torch.int32)
    gather_lens = torch.tensor([8, 10], device=device, dtype=torch.int32)
    args = (topk_indices, query_start_loc, seq_lens, gather_lens, 4, 2, 4, 64, 16)

    reference = (
        _native_combine_topk_swa_indices
        if flag_gems.vendor_name == "ascend"
        else vllm_combine_topk_swa_indices
    )
    actual, actual_lens = combine_topk_swa_indices(*args)
    expected, expected_lens = reference(*args)

    fg_testing.assert_equal(actual, expected)
    fg_testing.assert_equal(actual_lens, expected_lens)
