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
import flag_gems.testing as fg_testing
from flag_gems import fused_q_kv_rmsnorm

try:
    from vllm.v1.attention.ops.deepseek_v4_ops import (
        fused_q_kv_rmsnorm as vllm_fused_q_kv_rmsnorm,
    )

    _HAS_VLLM_FUSED_Q_KV_RMSNORM = True
except Exception:
    vllm_fused_q_kv_rmsnorm = None
    _HAS_VLLM_FUSED_Q_KV_RMSNORM = False


def _has_cuda() -> bool:
    return torch.cuda.is_available()


def _rmsnorm_ref(x, weight, eps):
    y = x.float() * torch.rsqrt(
        torch.mean(x.float() * x.float(), dim=-1, keepdim=True) + eps
    )
    return (y * weight.float()).to(x.dtype)


@pytest.mark.parametrize(
    ("tokens", "qdim", "kvdim"),
    [
        (4, 256, 128),
        (8, 1536, 512),
    ],
)
@pytest.mark.fused_q_kv_rmsnorm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend" and not _has_cuda(),
    reason="requires Ascend or CUDA",
)
def test_fused_q_kv_rmsnorm_accuracy(tokens, qdim, kvdim):
    device = flag_gems.device
    qr = torch.randn((tokens, qdim), device=device, dtype=torch.bfloat16)
    kv = torch.randn((tokens, kvdim), device=device, dtype=torch.bfloat16)
    q_weight = torch.randn((qdim,), device=device, dtype=torch.bfloat16)
    kv_weight = torch.randn((kvdim,), device=device, dtype=torch.bfloat16)
    eps = 1e-6

    q_out, kv_out = fused_q_kv_rmsnorm(qr, kv, q_weight, kv_weight, eps)

    fg_testing.assert_close(
        q_out, _rmsnorm_ref(qr, q_weight, eps), dtype=torch.bfloat16, equal_nan=True
    )
    fg_testing.assert_close(
        kv_out, _rmsnorm_ref(kv, kv_weight, eps), dtype=torch.bfloat16, equal_nan=True
    )


@pytest.mark.fused_q_kv_rmsnorm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend"
    and (not _has_cuda() or not _HAS_VLLM_FUSED_Q_KV_RMSNORM),
    reason="requires Ascend or CUDA with vLLM fused_q_kv_rmsnorm",
)
def test_fused_q_kv_rmsnorm_vllm_accuracy():
    device = flag_gems.device
    qr = torch.randn((8, 1536), device=device, dtype=torch.bfloat16)
    kv = torch.randn((8, 512), device=device, dtype=torch.bfloat16)
    q_weight = torch.randn((1536,), device=device, dtype=torch.bfloat16)
    kv_weight = torch.randn((512,), device=device, dtype=torch.bfloat16)
    eps = 1e-6

    q_out, kv_out = fused_q_kv_rmsnorm(qr, kv, q_weight, kv_weight, eps)
    if flag_gems.vendor_name == "ascend":
        q_expected = _rmsnorm_ref(qr, q_weight, eps)
        kv_expected = _rmsnorm_ref(kv, kv_weight, eps)
    else:
        q_expected, kv_expected = vllm_fused_q_kv_rmsnorm(
            qr, kv, q_weight, kv_weight, eps
        )

    fg_testing.assert_close(q_out, q_expected, dtype=torch.bfloat16, equal_nan=True)
    fg_testing.assert_close(kv_out, kv_expected, dtype=torch.bfloat16, equal_nan=True)
