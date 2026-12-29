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

# The torch build behind the enflame GCU backend is CPU-only, and
# aten::batch_norm_gather_stats is a CUDA-only composite op upstream, so the
# bare aten operator cannot produce a reference value there. The mean / invstd
# pair is a closed form over the gathered per-segment statistics, so those
# cases use `_combined_stats` instead of skipping. Other vendors are unaffected
# and keep the aten reference.
IS_ENFLAME = flag_gems.vendor_name == "enflame"
NEEDS_CLOSED_FORM_REF = IS_KUNLUNXIN or IS_ENFLAME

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


def _combined_stats(mean, invstd, eps):
    var = 1.0 / (invstd * invstd) - eps
    combined_mean = mean.mean(dim=0)
    combined_var = var.mean(dim=0) + ((mean - combined_mean) ** 2).mean(dim=0)
    return combined_mean, 1.0 / torch.sqrt(combined_var + eps)


@pytest.mark.batch_norm_gather_stats
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("num_segments", [2, 4])
def test_batch_norm_gather_stats(shape, dtype, num_segments):
    # batch_norm_gather_stats has no CPU backend in PyTorch: the aten reference
    # cannot run on the host, so only the closed-form cases survive --ref=cpu.
    if TO_CPU and not NEEDS_CLOSED_FORM_REF:
        pytest.skip("batch_norm_gather_stats has no CPU backend; skip under --ref=cpu")

    C = shape[1]
    N = shape[0]
    spatial = 1
    for s in shape[2:]:
        spatial *= s
    count = N * spatial

    input_t = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mean = torch.randn(num_segments, C, dtype=torch.float32, device=flag_gems.device)
    invstd = (
        torch.rand(num_segments, C, dtype=torch.float32, device=flag_gems.device) + 0.1
    )
    running_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.rand(C, dtype=torch.float32, device=flag_gems.device) + 0.1

    if NEEDS_CLOSED_FORM_REF:
        ref_out = _combined_stats(mean, invstd, 1e-5)
    else:
        ref_out = torch.batch_norm_gather_stats(
            input_t,
            mean,
            invstd,
            running_mean.clone(),
            running_var.clone(),
            0.1,
            1e-5,
            count,
        )

    res_out = flag_gems.batch_norm_gather_stats(
        input_t,
        mean,
        invstd,
        running_mean.clone(),
        running_var.clone(),
        0.1,
        1e-5,
        count,
    )

    for ref_val, res_val in zip(ref_out, res_out):
        # Output is always float32 regardless of input dtype
        utils.gems_assert_close(res_val, ref_val, torch.float32)


def _running_stats(combined_mean, combined_invstd, running_mean, running_var, n, eps):
    """What ATen stores: the running variance is unbiased, invstd is not."""
    var = 1.0 / (combined_invstd * combined_invstd) - eps
    return (
        0.9 * running_mean + 0.1 * combined_mean,
        0.9 * running_var + 0.1 * var * n / (n - 1),
    )


@pytest.mark.batch_norm_gather_stats
# The segment dimension is padded to a power of two inside the kernel.
@pytest.mark.parametrize("num_segments", [1, 2, 3, 5])
def test_batch_norm_gather_stats_running_stats(num_segments):
    # aten::batch_norm_gather_stats has no CPU kernel and is not built into
    # every device backend, so the stored statistics are compared with their
    # definition (batch_norm_reduce_statistics_kernel in ATen), on the host.
    C, count = 3, 512
    input_t = torch.randn((16, C, 32), dtype=torch.float32, device=flag_gems.device)
    mean = torch.randn(num_segments, C, dtype=torch.float32, device=flag_gems.device)
    invstd = (
        torch.rand(num_segments, C, dtype=torch.float32, device=flag_gems.device) + 0.1
    )
    running_mean = torch.randn(C, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.rand(C, dtype=torch.float32, device=flag_gems.device) + 0.1

    ref_out = _combined_stats(mean.cpu().double(), invstd.cpu().double(), 1e-5)
    ref_running_mean, ref_running_var = _running_stats(
        *ref_out,
        running_mean.cpu().double(),
        running_var.cpu().double(),
        count * num_segments,
        1e-5,
    )

    res_out = flag_gems.batch_norm_gather_stats(
        input_t, mean, invstd, running_mean, running_var, 0.1, 1e-5, count
    )

    for ref_val, res_val in zip(ref_out, res_out):
        utils.gems_assert_close(res_val, ref_val, torch.float32)
    utils.gems_assert_close(running_mean, ref_running_mean, torch.float32)
    utils.gems_assert_close(running_var, ref_running_var, torch.float32)


@pytest.mark.batch_norm_gather_stats
def test_batch_norm_gather_stats_running_stats_large_count():
    # 64 segments of 2 ** 25 samples: the total does not fit in int32.
    num_segments, count, C = 64, 2**25, 3
    input_t = torch.randn((16, C, 32), dtype=torch.float32, device=flag_gems.device)
    mean = torch.randn(num_segments, C, dtype=torch.float32, device=flag_gems.device)
    invstd = (
        torch.rand(num_segments, C, dtype=torch.float32, device=flag_gems.device) + 0.1
    )
    running_mean = torch.zeros(C, dtype=torch.float32, device=flag_gems.device)
    running_var = torch.ones(C, dtype=torch.float32, device=flag_gems.device)

    ref_out = _combined_stats(mean.cpu().double(), invstd.cpu().double(), 1e-5)
    n = count * num_segments
    ref_running_var = (1.0 / (ref_out[1] ** 2) - 1e-5) * n / (n - 1)

    res_out = flag_gems.batch_norm_gather_stats(
        input_t, mean, invstd, running_mean, running_var, 1.0, 1e-5, count
    )

    for ref_val, res_val in zip(ref_out, res_out):
        utils.gems_assert_close(res_val, ref_val, torch.float32)
    utils.gems_assert_close(running_mean, ref_out[0], torch.float32)
    utils.gems_assert_close(running_var, ref_running_var, torch.float32)
