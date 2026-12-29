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

from .. import base, utils

vendor_name = flag_gems.vendor_name


class TopKSoftmaxBenchmark(base.Benchmark):
    """
    Compare FlagGems with vLLM, or with PyTorch on Kunlunxin.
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


def _torch_topk_softmax(weights, indices, source_rows, logits, renormalize):
    # Kunlunxin vLLM wheels may expose the wrapper without the _moe_C kernel.
    rows, k = weights.shape
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    values, ids = torch.topk(probs, k, dim=-1)
    if renormalize:
        values = values / values.sum(dim=-1, keepdim=True)
    weights.copy_(values)
    indices.copy_(ids)
    positions = torch.arange(rows * k, device=logits.device, dtype=torch.int32)
    source_rows.copy_(positions.view(k, rows).t())


@pytest.mark.topk_softmax
@pytest.mark.skipif(
    vendor_name != "kunlunxin" and utils.SkipVersion("vllm", "<0.9"),
    reason="vLLM prior to 0.9 does not include the topk_softmax kernel in vllm._custom_ops.",
)
@pytest.mark.skipif(
    utils.SkipVersion("torch", "<2.7"),
    reason="The version prior to 2.7 is not compatible with VLLM.",
)
@pytest.mark.skipif(vendor_name == "metax", reason="#2857: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="#2881: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="#2882: RuntimeError")
@pytest.mark.skipif(vendor_name == "cambricon", reason="#2883: TypeError")
def test_topk_softmax(monkeypatch):
    if vendor_name == "kunlunxin":
        reference = _torch_topk_softmax
    else:
        monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")
        try:
            from vllm._custom_ops import topk_softmax as reference
        except (ImportError, AttributeError) as e:
            pytest.skip(f"Skipped due to missing vLLM topk_softmax: {e}")

    bench = TopKSoftmaxBenchmark(
        op_name="topk_softmax",
        torch_op=reference,
        gems_op=flag_gems.topk_softmax,
        dtypes=[torch.float32, torch.float16, torch.bfloat16],
    )

    bench.run()
