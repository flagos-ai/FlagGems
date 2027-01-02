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

import random
import time

import pytest
import torch

import flag_gems
from flag_gems import topk_softmax

from .. import accuracy_utils as utils

# Make sure every thread has same seed.
random.seed(time.time() // 100)


def _torch_topk_softmax(
    topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False
):
    num_tokens = gating_output.size(0)
    k = topk_weights.size(-1)
    probs = torch.softmax(gating_output.float(), dim=-1)
    idx = torch.argsort(gating_output.float(), dim=-1, descending=True, stable=True)[
        :, :k
    ]
    vals = probs.gather(-1, idx)
    if renormalize:
        vals = vals / vals.sum(dim=-1, keepdim=True)
    topk_weights.copy_(vals)
    topk_indices.copy_(idx.to(topk_indices.dtype))
    rows = torch.arange(num_tokens, device=gating_output.device, dtype=torch.int32)
    ks = torch.arange(k, device=gating_output.device, dtype=torch.int32)
    token_expert_indices.copy_(ks.unsqueeze(0) * num_tokens + rows.unsqueeze(1))


def generate_test_params():
    params = [torch.int32, torch.int64]
    if utils.SkipVersion("torch", ">2.2"):
        params.append(torch.uint32)

    return params


@pytest.mark.topk_softmax
@pytest.mark.parametrize("index_dtype", generate_test_params())
@pytest.mark.parametrize(
    "num_tokens, num_experts, topk",
    [
        (1, 4, 2),
        (4, 8, 2),
        (8, 16, 4),
        (32, 64, 8),
        (128, 128, 16),
        (500, 255, 30),
        (512, 256, 32),
        (1024, 512, 32),
    ],
)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("renormalize", [False, True])
def test_topk_softmax(
    num_tokens, num_experts, topk, input_dtype, index_dtype, renormalize
):
    try:
        from vllm._custom_ops import topk_softmax as vllm_topk_softmax
    except (ImportError, AttributeError):
        vllm_topk_softmax = _torch_topk_softmax

    torch.manual_seed(42)
    device = flag_gems.device

    gating_output = torch.randn(
        num_tokens, num_experts, dtype=input_dtype, device=device
    )

    vllm_weights = torch.empty(num_tokens, topk, device=device, dtype=torch.float32)
    vllm_indices = torch.empty(num_tokens, topk, device=device, dtype=index_dtype)
    vllm_token_expert = torch.empty(num_tokens, topk, device=device, dtype=torch.int32)

    try:
        vllm_topk_softmax(
            vllm_weights,
            vllm_indices,
            vllm_token_expert,
            gating_output,
            renormalize,
        )
    except AttributeError as exc:
        # Some vLLM builds expose the symbol but not the underlying compiled
        # _moe_C kernel; skip instead of reporting a FlagGems failure.
        pytest.skip(f"vLLM topk_softmax kernel not available: {exc}")

    gems_weights = torch.empty_like(vllm_weights)
    gems_indices = torch.empty_like(vllm_indices)
    gems_token_expert = torch.empty_like(vllm_token_expert)

    topk_softmax(
        gems_weights,
        gems_indices,
        gems_token_expert,
        gating_output,
        renormalize,
    )

    assert torch.allclose(
        gems_weights, vllm_weights, atol=1e-5
    ), "topk_weights mismatch"
    assert torch.equal(gems_indices.cpu(), vllm_indices.cpu()), "topk_indices mismatch"
    assert torch.equal(
        gems_token_expert.cpu(), vllm_token_expert.cpu()
    ), "token_expert_indices mismatch"

    if renormalize:
        sums = gems_weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
