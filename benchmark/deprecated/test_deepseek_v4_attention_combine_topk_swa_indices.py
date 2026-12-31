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

from flag_gems import combine_topk_swa_indices

from .. import base

if __package__ == "flaggems_benchmark.deprecated":
    from flaggems_tests.deprecated.deepseek_v4_ref import get_vllm_reference
else:
    from tests.deprecated.deepseek_v4_ref import get_vllm_reference

vllm_combine_topk_swa_indices = get_vllm_reference("combine_topk_swa_indices")


class CombineTopkSwaIndicesBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            "combine_topk_swa_indices",
            vllm_combine_topk_swa_indices,
            [torch.int32],
            gems_op=combine_topk_swa_indices,
        )

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = [
            ([3, 2], [6, 4], [4, 3], 4, 4, 2, 20, 8),
            ([128], [512], [256], 32, 128, 4, 42240, 40960),
            ([512, 256], [2048, 1024], [1024, 512], 64, 256, 4, 45056, 40960),
            ([4096], [4096], [4096], 128, 256, 4, 45056, 40960),
            ([1024, 1024], [8192, 4096], [2048, 1024], 128, 256, 4, 45056, 40960),
            ([128], [4096], [512], 32, 256, 128, 5632, 1280),
            ([4096], [4096], [4096], 128, 256, 128, 8448, 1280),
        ]

    def get_input_iter(self, dtype):
        _ = dtype
        for (
            query_lens,
            seq_lens_values,
            gather_lens_values,
            topk,
            window_size,
            compress_ratio,
            M,
            N,
        ) in self.shapes:
            num_tokens = sum(query_lens)
            topk_indices = torch.randint(
                -1, max(N, 1), (num_tokens, topk), device="cuda", dtype=torch.int32
            )
            query_start_values = [0]
            for query_len in query_lens:
                query_start_values.append(query_start_values[-1] + query_len)
            query_start_loc = torch.tensor(
                query_start_values, device="cuda", dtype=torch.int32
            )
            seq_lens = torch.tensor(seq_lens_values, device="cuda", dtype=torch.int32)
            gather_lens = torch.tensor(
                gather_lens_values, device="cuda", dtype=torch.int32
            )
            yield (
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


@pytest.mark.skipif(
    (not torch.cuda.is_available()) or (vllm_combine_topk_swa_indices is None),
    reason="requires cuda and a vLLM combine_topk_swa_indices reference",
)
def test_combine_topk_swa_indices_benchmark():
    CombineTopkSwaIndicesBenchmark().run()
