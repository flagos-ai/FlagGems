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
    flag_gems.vendor_name == "enflame",
    reason="the vLLM grouped_topk reference depends on CUDA, unavailable on enflame/GCU",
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

try:
    from vllm._custom_ops import grouped_topk as vllm_grouped_topk

    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False
    vllm_grouped_topk = None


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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed")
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
    """Test grouped_topk accuracy against vLLM CUDA implementation"""

    if n_expert % n_group != 0:
        return

    torch.manual_seed(45)
    torch.cuda.manual_seed(45)

    topk_group = topk
    routed_scaling_factor = 1.0

    scores = torch.randn((n_token, n_expert), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((n_expert,), dtype=dtype, device=flag_gems.device)

    ref_topk_weights, ref_topk_ids = vllm_grouped_topk(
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed")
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
    torch.cuda.manual_seed(0)

    routed_scaling_factor = 1.0

    scores = torch.randn((n_token, n_expert), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((n_expert,), dtype=dtype, device=flag_gems.device)

    ref_topk_weights, ref_topk_ids = vllm_grouped_topk(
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed")
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
@pytest.mark.parametrize("renormalize", [True, False])
def test_grouped_topk_scaling_factor(routed_scaling_factor, renormalize):
    """Test grouped_topk with different scaling factors"""

    torch.manual_seed(45)
    torch.cuda.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((8, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = vllm_grouped_topk(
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed")
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", [0, 1])
def test_grouped_topk_single_token(renormalize, scoring_func):
    """Test grouped_topk with single token"""

    torch.manual_seed(45)
    torch.cuda.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((1, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = vllm_grouped_topk(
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(not HAS_VLLM, reason="vLLM is not installed")
@pytest.mark.parametrize("renormalize", [True, False])
def test_grouped_topk_sigmoid(renormalize):
    """Test grouped_topk with sigmoid scoring function"""
    torch.manual_seed(45)
    torch.cuda.manual_seed(45)

    dtype = torch.float32
    scores = torch.randn((8, 16), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((16,), dtype=dtype, device=flag_gems.device)

    ref_weights, ref_ids = vllm_grouped_topk(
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


def _run_grouped_topk_fused_config(
    scores, bias, renormalize=True, routed_scaling_factor=2.0
):
    return flag_gems.grouped_topk(
        scores.clone(),
        1,
        1,
        4,
        renormalize,
        routed_scaling_factor,
        bias.clone(),
        1,
    )


class _GroupedTopKLaunchSpy:
    def __init__(self, kernel):
        self.kernel = kernel
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.kernel[grid]


def _assert_grouped_topk_equal(actual, expected):
    actual_weights, actual_indices = actual
    expected_weights, expected_indices = expected
    assert torch.equal(actual_indices.cpu(), expected_indices.cpu())
    torch.testing.assert_close(
        actual_weights.cpu(),
        expected_weights.cpu(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.grouped_topk
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_grouped_topk_fused_dispatch(monkeypatch):
    """The fused launch is used only for the exact Xing4.0 BF16 config."""
    import importlib

    grouped_topk_mod = importlib.import_module("flag_gems.deprecated.grouped_topk")
    spy = _GroupedTopKLaunchSpy(grouped_topk_mod._grouped_topk_fused_kernel)
    monkeypatch.setattr(grouped_topk_mod, "_grouped_topk_fused_kernel", spy)
    device = flag_gems.device
    scores = torch.randn((8, 64), device=device, dtype=torch.bfloat16)
    bias = torch.randn((64,), device=device, dtype=torch.float32)

    _run_grouped_topk_fused_config(scores, bias)
    assert spy.grids == [(8,)]

    # Non-matching scoring_func keeps the generic two-kernel path.
    spy.grids.clear()
    flag_gems.grouped_topk(scores.clone(), 1, 1, 4, True, 2.0, bias.clone(), 0)
    assert spy.grids == []

    # The rollback switch restores the generic path.
    monkeypatch.setattr(grouped_topk_mod, "_GROUPED_TOPK_FUSED", False)
    _run_grouped_topk_fused_config(scores, bias)
    assert spy.grids == []


@pytest.mark.grouped_topk
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("num_tokens", [1, 8, 32, 64])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_grouped_topk_fused_matches_generic(num_tokens, renormalize, bias_dtype):
    """Fused single-kernel path is bitwise identical to the generic path."""
    import importlib

    grouped_topk_mod = importlib.import_module("flag_gems.deprecated.grouped_topk")
    device = flag_gems.device
    torch.manual_seed(20261217)
    scores = torch.randn((num_tokens, 64), device=device, dtype=torch.bfloat16)
    bias = torch.randn((64,), device=device, dtype=bias_dtype) * 0.1

    old_flag = grouped_topk_mod._GROUPED_TOPK_FUSED
    grouped_topk_mod._GROUPED_TOPK_FUSED = False
    try:
        expected = _run_grouped_topk_fused_config(scores, bias, renormalize)
    finally:
        grouped_topk_mod._GROUPED_TOPK_FUSED = old_flag

    actual = _run_grouped_topk_fused_config(scores, bias, renormalize)
    _assert_grouped_topk_equal(actual, expected)


@pytest.mark.grouped_topk
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "pattern", ["all_nan", "partial_nan", "all_neg_inf", "all_zero", "ties", "large"]
)
@pytest.mark.parametrize("renormalize", [True, False])
def test_grouped_topk_fused_edge_cases_match_generic(pattern, renormalize):
    """NaN/Inf/tie inputs must keep the generic fallback semantics."""
    import importlib

    grouped_topk_mod = importlib.import_module("flag_gems.deprecated.grouped_topk")
    device = flag_gems.device
    torch.manual_seed(7)
    scores = torch.randn((8, 64), device=device, dtype=torch.bfloat16)
    if pattern == "all_nan":
        scores.fill_(float("nan"))
    elif pattern == "partial_nan":
        scores[0, :] = float("nan")
        scores[1, ::8] = float("nan")
    elif pattern == "all_neg_inf":
        scores.fill_(float("-inf"))
    elif pattern == "all_zero":
        scores.zero_()
    elif pattern == "ties":
        scores = torch.zeros_like(scores)
        scores[:, ::2] = 1.0
    else:
        scores = (torch.randn((8, 64), device=device) * 100).to(torch.bfloat16)
    bias = torch.randn((64,), device=device, dtype=torch.float32) * 0.1

    old_flag = grouped_topk_mod._GROUPED_TOPK_FUSED
    grouped_topk_mod._GROUPED_TOPK_FUSED = False
    try:
        expected = _run_grouped_topk_fused_config(scores, bias, renormalize)
    finally:
        grouped_topk_mod._GROUPED_TOPK_FUSED = old_flag

    actual = _run_grouped_topk_fused_config(scores, bias, renormalize)
    _assert_grouped_topk_equal(actual, expected)
    assert int(actual[1].min()) >= 0
    assert int(actual[1].max()) < 64


@pytest.mark.grouped_topk
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_grouped_topk_fused_all_nan_fallback_is_in_range():
    """Regression: all-NaN scores must not emit out-of-range expert ids."""
    device = flag_gems.device
    scores = torch.full((8, 64), float("nan"), device=device, dtype=torch.bfloat16)
    bias = torch.zeros((64,), device=device, dtype=torch.float32)
    weights, indices = _run_grouped_topk_fused_config(scores, bias)
    expected_indices = torch.arange(4, device=device, dtype=torch.int32).expand(8, 4)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(
        weights.cpu(),
        torch.full((8, 4), 0.25, dtype=torch.float32),
        rtol=0,
        atol=0,
    )
