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

try:
    from vllm._custom_ops import grouped_topk as vllm_grouped_topk

    HAS_VLLM = True
except (ImportError, AttributeError):
    HAS_VLLM = False
    vllm_grouped_topk = None


def _torch_grouped_topk(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func=0,
):
    num_tokens, num_experts = scores.shape
    num_experts_per_group = num_experts // n_group
    if scoring_func == 1:
        scores_proc = torch.sigmoid(scores.float()).to(scores.dtype)
    else:
        scores_proc = scores
    scores_f = scores_proc.float()
    scores_for_choice = (scores_proc + bias.to(scores.dtype).unsqueeze(0)).float()
    grouped = scores_for_choice.view(num_tokens, n_group, num_experts_per_group)
    if num_experts_per_group >= 2:
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    else:
        group_scores = grouped.max(dim=-1).values
    group_scores = group_scores.to(scores.dtype).float()
    group_idx = torch.argsort(group_scores, dim=-1, descending=True, stable=True)[
        :, :topk_group
    ]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, -1, num_experts_per_group)
        .reshape(num_tokens, num_experts)
    )
    tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    topk_ids = torch.argsort(tmp_scores, dim=-1, descending=True, stable=True)[:, :topk]
    topk_weights = scores_f.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


vendor_name = flag_gems.vendor_name


class GroupedTopKBenchmark(base.Benchmark):
    def __init__(
        self,
        op_name,
        torch_op,
        dtypes,
        renormalize=True,
        routed_scaling_factor=1.0,
        scoring_func=0,
    ):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)
        self.renormalize = renormalize
        self.routed_scaling_factor = routed_scaling_factor
        self.scoring_func = scoring_func

    def set_shapes(self, shape_file_path=None):
        grouped_topk_configs = [
            (1, 64, 8, 2, 8),
            (8, 64, 8, 2, 8),
            (32, 64, 8, 2, 8),
            (64, 64, 8, 2, 8),
            (128, 64, 8, 2, 8),
            (256, 64, 8, 2, 8),
            (32, 128, 8, 2, 8),
            (64, 128, 8, 2, 8),
            (128, 128, 8, 2, 8),
            (64, 64, 4, 2, 4),
            (64, 128, 16, 2, 8),
            (512, 64, 8, 2, 8),
            (1024, 64, 8, 2, 8),
            (2048, 64, 8, 2, 8),
        ]
        self.shapes = grouped_topk_configs

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield from self.grouped_topk_input_fn(config, dtype, self.device)

    def grouped_topk_input_fn(self, config, dtype, device):
        num_tokens, num_experts, n_group, topk_group, topk = config

        scores = torch.randn(num_tokens, num_experts, device=device, dtype=dtype)
        bias = torch.randn(num_experts, device=device, dtype=dtype)

        yield (
            scores,
            n_group,
            topk_group,
            topk,
            self.renormalize,
            self.routed_scaling_factor,
            bias,
            self.scoring_func,
        )


@pytest.mark.grouped_topk
@pytest.mark.skipif(vendor_name == "metax", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "iluvatar", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="#2891: RuntimeError")
@pytest.mark.skipif(flag_gems.vendor_name == "cambricon", reason="#2891: TypeError")
def test_grouped_topk_no_renorm():
    bench = GroupedTopKBenchmark(
        op_name="grouped_topk",
        torch_op=vllm_grouped_topk if HAS_VLLM else _torch_grouped_topk,
        dtypes=[torch.float32, torch.bfloat16],
        renormalize=False,
        scoring_func=0,
    )

    bench.set_gems(flag_gems.grouped_topk)
    bench.run()


@pytest.mark.grouped_topk
@pytest.mark.skipif(vendor_name == "metax", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="#2891: Not working ")
@pytest.mark.skipif(vendor_name == "iluvatar", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="#2891: RuntimeError")
@pytest.mark.skipif(flag_gems.vendor_name == "cambricon", reason="#2891: TypeError")
def test_grouped_topk_score_0():
    bench = GroupedTopKBenchmark(
        op_name="grouped_topk",
        torch_op=vllm_grouped_topk if HAS_VLLM else _torch_grouped_topk,
        dtypes=[torch.float32, torch.bfloat16],
        renormalize=True,
        scoring_func=0,
    )

    bench.set_gems(flag_gems.grouped_topk)
    bench.run()


@pytest.mark.grouped_topk
@pytest.mark.skipif(vendor_name == "metax", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "iluvatar", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "mthreads", reason="#2891: Not working")
@pytest.mark.skipif(vendor_name == "hygon", reason="#2891: RuntimeError")
@pytest.mark.skipif(flag_gems.vendor_name == "cambricon", reason="#2891: TypeError")
def test_grouped_topk_score_1():
    bench = GroupedTopKBenchmark(
        op_name="grouped_topk",
        torch_op=vllm_grouped_topk if HAS_VLLM else _torch_grouped_topk,
        dtypes=[torch.float32, torch.bfloat16],
        renormalize=True,
        scoring_func=1,
    )

    bench.set_gems(flag_gems.grouped_topk)
    bench.run()
