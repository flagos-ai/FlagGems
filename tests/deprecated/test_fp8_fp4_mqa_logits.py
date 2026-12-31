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

try:
    from vllm.platforms import current_platform
    from vllm.third_party.deep_gemm.utils import per_custom_dims_cast_to_fp8
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits as vllm_fp8_fp4_mqa_logits

    VLLM_AVAILABLE = True
    SM90_AVAILABLE = current_platform.has_device_capability(90)
except ImportError:
    VLLM_AVAILABLE = False
    SM90_AVAILABLE = False

import flag_gems

from .. import accuracy_utils as utils
from ..accuracy_utils import gems_assert_close, to_reference

ASCEND_FP8 = (
    flag_gems.vendor_name == "ascend"
    and hasattr(torch, "float8_e4m3fn")
    and flag_gems.SUPPORTED_FP8_DTYPE == torch.float8_e4m3fn
)
FP8_DTYPES = [torch.float8_e4m3fn] if utils.fp8_is_supported or ASCEND_FP8 else []

pytestmark = pytest.mark.skipif(
    not FP8_DTYPES,
    reason="kunlunxin does not support FP8 (no FP8 hardware)",
)

device = flag_gems.device

# DeepSeek V4 production config
H = 64
D = 128

# Test shapes: (M, N) covering decode and prefill workloads
DECODE_SHAPES = [(1, 1024), (1, 2048), (1, 4096), (4, 2048), (4, 4096)]
PREFILL_SHAPES = [
    (64, 4096),
    (256, 4096),
    (1024, 4096),
    (2048, 4096),
    (1024, 8192),
]


def _build_inputs(M, N, device):
    """Build FP8 quantized inputs matching vLLM DeepGEMM conventions."""
    torch.manual_seed(42)

    q_bf16 = torch.randn(M, H, D, device=device, dtype=torch.bfloat16)
    k_bf16 = torch.randn(N, D, device=device, dtype=torch.bfloat16)
    weights = torch.randn(M, H, device=device, dtype=torch.float32).abs()

    q_fp8 = q_bf16.to(torch.float8_e4m3fn)
    if ASCEND_FP8:
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        k_scale = k_bf16.float().abs().amax(dim=1).clamp_min(1e-4) / fp8_max
        k_fp8 = (k_bf16.float() / k_scale[:, None]).clamp(-fp8_max, fp8_max)
        k_fp8 = k_fp8.to(torch.float8_e4m3fn)
    else:
        k_fp8, k_scale = per_custom_dims_cast_to_fp8(k_bf16, (0,), False)

    ks = torch.zeros(M, dtype=torch.int32, device=device)
    ke = torch.full((M,), N, dtype=torch.int32, device=device)

    return q_fp8, k_fp8, k_scale, weights, ks, ke


def _torch_mqa_logits(q, k, scales, weights, ks, ke, clean_logits):
    # Bound the temporary [queries, heads, keys] tensor for prefill shapes.
    rows = []
    k = k.float()
    for q_chunk, w_chunk in zip(q.split(64), weights.split(64)):
        dots = torch.einsum("mhd,nd->mhn", q_chunk.float(), k)
        scores = torch.relu(dots * scales[None, None, :])
        rows.append((scores * w_chunk[:, :, None]).sum(dim=1))
    logits = torch.cat(rows)
    if clean_logits:
        cols = torch.arange(k.shape[0], device=q.device)
        inside = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
        logits = logits.masked_fill(~inside, float("-inf"))
    return logits


@pytest.mark.fp8_fp4_mqa_logits
@pytest.mark.skipif(
    not ASCEND_FP8 and not (torch.cuda.is_available() and SM90_AVAILABLE),
    reason="requires CUDA with Hopper architecture (SM90+)",
)
@pytest.mark.skipif(
    not ASCEND_FP8 and not VLLM_AVAILABLE,
    reason="requires vLLM with DeepGEMM and FP8 quantization support",
)
@pytest.mark.parametrize(
    "M, N",
    DECODE_SHAPES + PREFILL_SHAPES,
    ids=[f"{m}x{n}" for m, n in DECODE_SHAPES + PREFILL_SHAPES],
)
@pytest.mark.parametrize("clean_logits", [True, False])
def test_fp8_fp4_mqa_logits(M, N, clean_logits):
    q_fp8, k_fp8, k_scale, weights, ks, ke = _build_inputs(M, N, device)

    if ASCEND_FP8:
        ref_out = _torch_mqa_logits(
            to_reference(q_fp8),
            to_reference(k_fp8),
            to_reference(k_scale),
            to_reference(weights),
            to_reference(ks),
            to_reference(ke),
            clean_logits,
        )
    else:
        ref_out = vllm_fp8_fp4_mqa_logits(
            q=(q_fp8, None),
            kv=(k_fp8, k_scale),
            weights=weights,
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            clean_logits=clean_logits,
        )
    ref_out = to_reference(ref_out)

    res_out = flag_gems.fp8_fp4_mqa_logits(
        q=(q_fp8, None),
        kv=(k_fp8, k_scale),
        weights=weights,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        clean_logits=clean_logits,
    )

    gems_assert_close(
        res_out, ref_out, res_out.dtype, equal_nan=True, atol=5e-2, reduce_dim=1
    )
