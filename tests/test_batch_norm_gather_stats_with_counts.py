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

from . import accuracy_utils as utils
from .conftest import TO_CPU

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"
# enflame GCU has no aten kernel for this op (not on CPU either), so the
# reference comes from the same combined-statistics formula used for kunlunxin.
IS_ENFLAME = flag_gems.vendor_name == "enflame"

# Shapes representative of common batch-norm workloads.
# The feature dimension is always shape[1].
SHAPES = [
    (16, 3, 32),
    (32, 32, 32),
    (8, 32, 224, 224),
    (32, 64, 56, 56),
    (64, 128, 28, 28),
    (16, 256, 14, 14),
]


def _combined_stats_with_counts(mean, invstd, counts, eps):
    var = 1.0 / (invstd * invstd) - eps
    weights = counts.unsqueeze(1)
    total = counts.sum()
    combined_mean = (weights * mean).sum(dim=0) / total
    combined_var = (weights * var).sum(dim=0) / total + (
        weights * (mean - combined_mean) ** 2
    ).sum(dim=0) / total
    return combined_mean, 1.0 / torch.sqrt(combined_var + eps)


@pytest.mark.batch_norm_gather_stats_with_counts
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("num_segments", [2, 4])
def test_batch_norm_gather_stats_with_counts(shape, dtype, num_segments):
    # batch_norm_gather_stats_with_counts has no CPU backend in PyTorch
    if TO_CPU:
        pytest.skip(
            "batch_norm_gather_stats_with_counts has no CPU backend; skip under --ref=cpu"
        )

    C = shape[1]
    N = shape[0]
    spatial = 1
    for s in shape[2:]:
        spatial *= s
    count_per_segment = N * spatial

    input_t = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mean = torch.randn(num_segments, C, dtype=torch.float32, device=flag_gems.device)
    invstd = (
        torch.rand(num_segments, C, dtype=torch.float32, device=flag_gems.device) + 0.1
    )
    running_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.rand(C, dtype=torch.float32, device=flag_gems.device) + 0.1
    # Per-segment counts tensor (float)
    counts = torch.full(
        (num_segments,), count_per_segment, dtype=torch.float32, device=flag_gems.device
    )

    if IS_KUNLUNXIN or IS_ENFLAME:
        ref_out = _combined_stats_with_counts(mean, invstd, counts, 1e-5)
        res_out = flag_gems.batch_norm_gather_stats_with_counts(
            input_t,
            mean,
            invstd,
            running_mean.clone(),
            running_var.clone(),
            0.1,
            1e-5,
            counts,
        )
    else:
        ref_out = torch.batch_norm_gather_stats_with_counts(
            input_t,
            mean,
            invstd,
            running_mean.clone(),
            running_var.clone(),
            0.1,
            1e-5,
            counts,
        )

        res_out = torch.batch_norm_gather_stats_with_counts(
            input_t,
            mean,
            invstd,
            running_mean.clone(),
            running_var.clone(),
            0.1,
            1e-5,
            counts,
        )

    for ref_val, res_val in zip(ref_out, res_out):
        # Output is always float32 regardless of input dtype
        utils.gems_assert_close(res_val, ref_val, torch.float32)


def _running_stats(mean, invstd, counts, running_mean, running_var, eps):
    """What ATen stores: the running variance is unbiased, invstd is not."""
    combined_mean, combined_invstd = _combined_stats_with_counts(
        mean, invstd, counts, eps
    )
    var = 1.0 / (combined_invstd * combined_invstd) - eps
    total = counts.sum()
    return (
        0.9 * running_mean + 0.1 * combined_mean,
        0.9 * running_var + 0.1 * var * total / (total - 1),
    )


@pytest.mark.batch_norm_gather_stats_with_counts
# The segment dimension is padded to a power of two inside the kernel.
@pytest.mark.parametrize("num_segments", [1, 2, 3, 5])
def test_batch_norm_gather_stats_with_counts_running_stats(num_segments):
    C = 3
    input_t = torch.randn((16, C, 32), dtype=torch.float32, device=flag_gems.device)
    mean = torch.randn(num_segments, C, dtype=torch.float32, device=flag_gems.device)
    invstd = (
        torch.rand(num_segments, C, dtype=torch.float32, device=flag_gems.device) + 0.1
    )
    running_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.rand(C, dtype=torch.float32, device=flag_gems.device) + 0.1
    # Ranks of different sizes, as after all_gather of the per-rank counts.
    counts = (
        torch.arange(1, num_segments + 1, dtype=torch.float32, device=flag_gems.device)
        * 100
    )
    # The call below updates the running statistics in place.
    ref_mean, ref_invstd, ref_counts = (
        t.cpu().double() for t in (mean, invstd, counts)
    )
    ref_running_mean, ref_running_var = (
        t.cpu().double() for t in (running_mean, running_var)
    )
    ref_out = _combined_stats_with_counts(ref_mean, ref_invstd, ref_counts, 1e-5)
    ref_running_mean, ref_running_var = _running_stats(
        ref_mean,
        ref_invstd,
        ref_counts,
        ref_running_mean,
        ref_running_var,
        1e-5,
    )

    res_out = flag_gems.batch_norm_gather_stats_with_counts(
        input_t, mean, invstd, running_mean, running_var, 0.1, 1e-5, counts
    )

    for ref_val, res_val in zip(ref_out, res_out):
        utils.gems_assert_close(res_val, ref_val, torch.float32)
    utils.gems_assert_close(running_mean, ref_running_mean, torch.float32)
    utils.gems_assert_close(running_var, ref_running_var, torch.float32)
