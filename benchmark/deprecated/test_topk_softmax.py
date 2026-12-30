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

from .. import base

vendor_name = flag_gems.vendor_name


def _torch_topk_softmax(
    topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False
):
    num_tokens = gating_output.size(0)
    k = topk_weights.size(-1)
    probs = torch.softmax(gating_output.float(), dim=-1)
    vals, idx = torch.topk(probs, k=k, dim=-1, sorted=True)
    if renormalize:
        vals = vals / vals.sum(dim=-1, keepdim=True)
    topk_weights.copy_(vals)
    topk_indices.copy_(idx.to(topk_indices.dtype))
    rows = torch.arange(num_tokens, device=gating_output.device, dtype=torch.int32)
    ks = torch.arange(k, device=gating_output.device, dtype=torch.int32)
    token_expert_indices.copy_(ks.unsqueeze(0) * num_tokens + rows.unsqueeze(1))


class TopKSoftmaxBenchmark(base.Benchmark):
    """
    Benchmark for comparing topk_softmax between vLLM (CUDA kernel) and FlagGems (Triton kernel).
    """

    def set_shapes(self, shape_file_path=None):
        # (num_tokens, num_experts, topk)
        topk_softmax_configs = [
            (256, 128, 16),
            (1024, 256, 32),
            (4096, 64, 8),
            (8192, 128, 8),
            (16384, 256, 8),
        ]
        self.shapes = topk_softmax_configs

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield from self.topk_softmax_input_fn(config, dtype, self.device)

    def topk_softmax_input_fn(self, config, dtype, device):
        """
        config: (num_tokens, num_experts, topk)
        """
        num_tokens, num_experts, k = config

        gating_output = torch.randn(num_tokens, num_experts, device=device, dtype=dtype)

        for renormalize in (False, True):
            topk_weights = torch.empty(
                num_tokens, k, device=device, dtype=torch.float32
            )
            topk_indices = torch.empty(num_tokens, k, device=device, dtype=torch.int32)
            token_expert_indices = torch.empty(
                num_tokens, k, device=device, dtype=torch.int32
            )

            yield (
                topk_weights,
                topk_indices,
                token_expert_indices,
                gating_output,
                renormalize,
            )


@pytest.mark.topk_softmax
@pytest.mark.skipif(vendor_name == "metax", reason="#2857: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="#2880: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="#2881: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="#2882: RuntimeError")
@pytest.mark.skipif(vendor_name == "cambricon", reason="#2883: TypeError")
def test_topk_softmax(monkeypatch):
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")
    try:
        from vllm._custom_ops import topk_softmax as vllm_topk_softmax
    except (ImportError, AttributeError):
        vllm_topk_softmax = _torch_topk_softmax

    bench = TopKSoftmaxBenchmark(
        op_name="topk_softmax",
        torch_op=vllm_topk_softmax,
        gems_op=flag_gems.topk_softmax,
        dtypes=[torch.float32, torch.float16, torch.bfloat16],
    )

    bench.run()
