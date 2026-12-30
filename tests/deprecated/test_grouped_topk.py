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

from .. import accuracy_utils as utils
from .. import conftest as cfg

random.seed(time.time() // 100)

device = flag_gems.device

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "enflame"
    or (flag_gems.vendor_name != "ascend" and not torch.cuda.is_available()),
    reason="requires CUDA or Ascend with a PyTorch reference",
)

if cfg.QUICK_MODE:
    N_TOKEN_LIST = [8]
    N_EXPERT_LIST = [16]
    N_GROUP_LIST = [4]
    TOPK_LIST = [2]
    RENORMALIZE_LIST = [True]
    SCORING_FUNC_LIST = [0]
    DTYPE_LIST = [torch.float32]
else:
    N_TOKEN_LIST = [1, 3, 8]
    N_EXPERT_LIST = [16]
    N_EXPERT_LIST = [8, 16]
    N_GROUP_LIST = [2, 4]
    TOPK_LIST = [1, 2]
    RENORMALIZE_LIST = [True, False]
    SCORING_FUNC_LIST = [0, 1]
    DTYPE_LIST = [torch.bfloat16, torch.float32]


def grouped_topk_pytorch_ref(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func=0,
):
    """Pure PyTorch reference implementation of grouped_topk matching vLLM semantics."""
    original_device = scores.device
    scores = scores.cpu()
    bias = bias.cpu()

    num_tokens, num_experts = scores.shape
    num_experts_per_group = num_experts // n_group

    if bias.dtype != scores.dtype:
        bias = bias.to(scores.dtype)

    if scoring_func == 1:
        scores_processed = torch.sigmoid(scores.float()).to(scores.dtype)
    else:
        scores_processed = scores

    # Group scores: sum of top-2 (scores+bias) per group
    # Compute addition in float32 to match Triton kernel's type promotion
    scores_with_bias = scores_processed.float() + bias.float()
    scores_grouped = scores_with_bias.view(num_tokens, n_group, num_experts_per_group)
    top2_vals, _ = torch.topk(scores_grouped, k=2, dim=-1)
    group_scores = top2_vals.sum(dim=-1).to(scores.dtype).float()
    neg_inf = float("-inf")
    group_scores = torch.where(torch.isfinite(group_scores), group_scores, neg_inf)

    out_weights = torch.empty(num_tokens, topk, dtype=torch.float32)
    out_indices = torch.empty(num_tokens, topk, dtype=torch.int32)

    expert_group = torch.arange(num_experts) // num_experts_per_group

    for t in range(num_tokens):
        gs = group_scores[t]

        if gs.max().item() == neg_inf:
            out_weights[t] = 1.0 / topk
            out_indices[t] = torch.arange(topk, dtype=torch.int32)
            continue

        # Select top topk_group groups (tie-break by lowest index)
        group_order = torch.sort(-gs, stable=True).indices
        selected_groups = torch.zeros(n_group, dtype=torch.bool)
        selected_groups[group_order[:topk_group]] = True

        # Experts in selected groups
        expert_selected = selected_groups[expert_group]

        # Selection scores: scores+bias for selected experts, -inf otherwise
        sel_scores = scores_with_bias[t].clone()
        sel_scores[~expert_selected] = neg_inf

        # Top-k experts with tie-break by lowest index
        topk_vals = torch.zeros(topk, dtype=torch.float32)
        topk_idx = torch.zeros(topk, dtype=torch.int32)
        remaining = sel_scores.clone()
        for i in range(topk):
            max_val = remaining.max()
            candidates = (remaining == max_val).nonzero(as_tuple=True)[0]
            selected = candidates.min().item()
            topk_vals[i] = scores_processed[t, selected].float().item()
            topk_idx[i] = selected
            remaining[selected] = neg_inf

        if renormalize:
            topk_sum = topk_vals.sum() + 1e-20
            scale = routed_scaling_factor / topk_sum
        else:
            scale = routed_scaling_factor
        topk_vals = topk_vals * scale

        out_weights[t] = topk_vals
        out_indices[t] = topk_idx

    return out_weights.to(original_device), out_indices.to(original_device)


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


if flag_gems.vendor_name == "ascend":
    grouped_topk_ref = grouped_topk_pytorch_ref
else:
    try:
        from vllm._custom_ops import grouped_topk as grouped_topk_ref
    except ImportError:
        grouped_topk_ref = _torch_grouped_topk


def get_tolerance(dtype, scoring_func, renormalize):
    if dtype == torch.bfloat16:
        return 5e-3, 1e-3

    if dtype == torch.float16:
        if scoring_func == 1:
            return 1e-3, 1e-4
        else:
            return 5e-3, 1e-3

    if renormalize:
        return 5e-4, 1e-4
    return 1e-5, 1e-5


@pytest.mark.grouped_topk
@pytest.mark.parametrize("n_token", N_TOKEN_LIST)
@pytest.mark.parametrize("n_expert", N_EXPERT_LIST)
@pytest.mark.parametrize("n_group", N_GROUP_LIST)
@pytest.mark.parametrize("topk", TOPK_LIST)
@pytest.mark.parametrize("renormalize", RENORMALIZE_LIST)
@pytest.mark.parametrize("scoring_func", SCORING_FUNC_LIST)
@pytest.mark.parametrize("dtype", DTYPE_LIST)
def test_grouped_topk(
    n_token,
    n_expert,
    n_group,
    topk,
    renormalize,
    scoring_func,
    dtype,
):
    """Test grouped_topk against the backend reference"""

    if n_expert % n_group != 0:
        return

    torch.manual_seed(45)
    flag_gems.runtime.torch_device_fn.manual_seed(45)

    topk_group = topk
    routed_scaling_factor = 1.0

    scores = torch.randn((n_token, n_expert), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((n_expert,), dtype=dtype, device=flag_gems.device)

    ref_topk_weights, ref_topk_ids = grouped_topk_ref(
        scores.clone(),
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
    )
    ref_topk_weights = utils.to_reference(ref_topk_weights)
    ref_topk_ids = utils.to_reference(ref_topk_ids)

    res_topk_weights, res_topk_ids = flag_gems.grouped_topk(
        scores.clone(),
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
    )

    utils.gems_assert_equal(res_topk_ids, ref_topk_ids)

    atol, rtol = get_tolerance(dtype, scoring_func, renormalize)
    res_topk_weights = utils.to_reference(res_topk_weights)
    torch.testing.assert_close(res_topk_weights, ref_topk_weights, atol=atol, rtol=rtol)


@pytest.mark.grouped_topk
@pytest.mark.parametrize("n_token", [32, 64])
@pytest.mark.parametrize("n_expert", [64])
@pytest.mark.parametrize("n_group", [8])
@pytest.mark.parametrize("topk", [8])
@pytest.mark.parametrize("topk_group", [2])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_topk_large_scale(
    n_token,
    n_expert,
    n_group,
    topk,
    topk_group,
    renormalize,
    scoring_func,
    dtype,
):
    """Test grouped_topk with larger scale configurations"""
    torch.manual_seed(0)
    flag_gems.runtime.torch_device_fn.manual_seed(0)

    routed_scaling_factor = 1.0

    scores = torch.randn((n_token, n_expert), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((n_expert,), dtype=dtype, device=flag_gems.device)

    ref_topk_weights, ref_topk_ids = grouped_topk_ref(
        scores.clone(),
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
    )
    ref_topk_weights = utils.to_reference(ref_topk_weights)
    ref_topk_ids = utils.to_reference(ref_topk_ids)

    res_topk_weights, res_topk_ids = flag_gems.grouped_topk(
        scores.clone(),
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
    )

    utils.gems_assert_equal(res_topk_ids, ref_topk_ids)

    atol, rtol = get_tolerance(dtype, scoring_func, renormalize)
    res_topk_weights = utils.to_reference(res_topk_weights)
    torch.testing.assert_close(res_topk_weights, ref_topk_weights, atol=atol, rtol=rtol)


@pytest.mark.grouped_topk
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
@pytest.mark.parametrize("renormalize", [True, False])
def test_grouped_topk_scaling_factor(routed_scaling_factor, renormalize):
    """Test grouped_topk with different scaling factors"""

    torch.manual_seed(45)
    flag_gems.runtime.torch_device_fn.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((8, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = grouped_topk_ref(
        scores.clone(), 4, 2, 2, renormalize, routed_scaling_factor, bias, 0
    )
    ref_weights = utils.to_reference(ref_weights)
    ref_ids = utils.to_reference(ref_ids)

    res_weights, res_ids = flag_gems.grouped_topk(
        scores.clone(), 4, 2, 2, renormalize, routed_scaling_factor, bias, 0
    )

    utils.gems_assert_equal(res_ids, ref_ids)

    atol, rtol = get_tolerance(dtype, 0, renormalize)
    res_weights = utils.to_reference(res_weights)
    torch.testing.assert_close(res_weights, ref_weights, atol=atol, rtol=rtol)


@pytest.mark.grouped_topk
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", [0, 1])
def test_grouped_topk_single_token(renormalize, scoring_func):
    """Test grouped_topk with single token"""

    torch.manual_seed(45)
    flag_gems.runtime.torch_device_fn.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((1, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = grouped_topk_ref(
        scores.clone(), 4, 2, 2, renormalize, 1.0, bias, scoring_func
    )
    ref_weights = utils.to_reference(ref_weights)
    ref_ids = utils.to_reference(ref_ids)

    res_weights, res_ids = flag_gems.grouped_topk(
        scores.clone(), 4, 2, 2, renormalize, 1.0, bias, scoring_func
    )

    utils.gems_assert_equal(res_ids, ref_ids)

    atol, rtol = get_tolerance(dtype, scoring_func, renormalize)
    res_weights = utils.to_reference(res_weights)
    torch.testing.assert_close(res_weights, ref_weights, atol=atol, rtol=rtol)


@pytest.mark.grouped_topk
@pytest.mark.parametrize("renormalize", [True, False])
def test_grouped_topk_sigmoid(renormalize):
    """Test grouped_topk with sigmoid scoring function"""
    torch.manual_seed(45)
    flag_gems.runtime.torch_device_fn.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((8, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = grouped_topk_ref(
        scores.clone(), 4, 2, 2, renormalize, 1.0, bias, 1
    )
    ref_weights = utils.to_reference(ref_weights)
    ref_ids = utils.to_reference(ref_ids)

    res_weights, res_ids = flag_gems.grouped_topk(
        scores.clone(), 4, 2, 2, renormalize, 1.0, bias, 1
    )

    utils.gems_assert_equal(res_ids, ref_ids)

    atol, rtol = get_tolerance(dtype, 1, renormalize)
    res_weights = utils.to_reference(res_weights)
    torch.testing.assert_close(res_weights, ref_weights, atol=atol, rtol=rtol)
