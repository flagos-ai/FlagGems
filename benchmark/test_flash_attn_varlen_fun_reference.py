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

"""Latency baseline for the pure-PyTorch varlen attention reference path.

This PR provides only a reference skeleton; these measurements are a baseline
for a future native high-performance kernel, not an acceleration claim.
"""

import time

import pytest
import torch

from flag_gems.ops.flash_attn_varlen import flash_attn_varlen_fun


def _bench(fn, warmup=5, repeat=30):
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) * 1000 / repeat


@pytest.mark.flash_attn_varlen_fun
@pytest.mark.parametrize(
    "name, q, k, v, cu_q, cu_k, scale, num_heads, max_q, max_k, causal",
    [
        (
            "small_gqa",
            torch.randn(5, 4, 8, dtype=torch.float32),
            torch.randn(6, 2, 8, dtype=torch.float32),
            torch.randn(6, 2, 8, dtype=torch.float32),
            torch.tensor([0, 2, 5], dtype=torch.int32),
            torch.tensor([0, 2, 6], dtype=torch.int32),
            8**-0.5,
            4,
            3,
            4,
            True,
        ),
        (
            "two_sequences_gqa",
            torch.randn(256, 8, 64, dtype=torch.float32),
            torch.randn(512, 2, 64, dtype=torch.float32),
            torch.randn(512, 2, 64, dtype=torch.float32),
            torch.tensor([0, 128, 256], dtype=torch.int32),
            torch.tensor([0, 256, 512], dtype=torch.int32),
            64**-0.5,
            8,
            128,
            256,
            True,
        ),
    ],
)
def test_flash_attn_varlen_fun_reference_benchmark(
    name, q, k, v, cu_q, cu_k, scale, num_heads, max_q, max_k, causal
):
    torch.manual_seed(0)
    out = flash_attn_varlen_fun(
        q, k, v, cu_q, cu_k, scale, num_heads, max_q, max_k, causal
    )
    assert out.shape == q.shape
    assert out.dtype == q.dtype

    ms = _bench(
        lambda: flash_attn_varlen_fun(
            q, k, v, cu_q, cu_k, scale, num_heads, max_q, max_k, causal
        )
    )
    print(
        f"flash_attn_varlen_fun reference path name={name} "
        f"q={tuple(q.shape)} k={tuple(k.shape)} causal={causal} "
        f"latency={ms:.4f}ms (reference baseline, not a native kernel result)"
    )
