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
import torch.nn.functional as F

import flag_gems
from flag_gems.deprecated.FLA.chunk import naive_chunk_gated_delta_rule_fwd


@pytest.mark.chunk_gated_delta_rule_fwd
@pytest.mark.xfail(
    flag_gems.vendor_name != "ascend",
    reason="Triton 3.6.0 compilation error on Hopper: 'ttng.warp_group_dot' op pipeliner issue",
)
@pytest.mark.parametrize("B", [1, 2])
@pytest.mark.parametrize("T", [64, 128])
@pytest.mark.parametrize("H", [4])
@pytest.mark.parametrize("K", [64])
@pytest.mark.parametrize("V", [64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunk_gated_delta_rule_fwd_accuracy(B, T, H, K, V, dtype):
    device = flag_gems.device
    torch.manual_seed(42)
    if flag_gems.vendor_name == "ascend" and B == 2:
        pytest.skip("Currently, Ascend does not support B > 1.")
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    if flag_gems.vendor_name == "ascend":
        q, k, v = q * 0.3, k * 0.3, v * 0.3
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=dtype))
    beta = torch.rand(B, T, H, device=device, dtype=dtype).sigmoid()
    scale = K**-0.5
    initial_state = torch.zeros(B, H, K, V, device=device, dtype=dtype)

    ref_o, ref_final_state = naive_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale, initial_state
    )

    result = flag_gems.chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=None,
    )
    # result is (g_cumsum, o, A, final_state, w_or_None, h_or_None, v_new_or_None)
    res_o = result[1]
    res_final_state = result[3]

    torch.testing.assert_close(res_o.float(), ref_o, rtol=1e-1, atol=2e-1)
    torch.testing.assert_close(
        res_final_state.float(), ref_final_state, rtol=1.5, atol=1.0
    )


@pytest.mark.chunk_gated_delta_rule_fwd
@pytest.mark.xfail(
    flag_gems.vendor_name != "ascend",
    reason="Triton 3.6.0 compilation error on Hopper: 'ttng.warp_group_dot' op pipeliner issue",
)
@pytest.mark.parametrize("T", [64, 128, 256])
def test_chunk_gated_delta_rule_fwd_no_initial_state(T):
    device = flag_gems.device
    dtype = torch.bfloat16
    torch.manual_seed(0)

    B, H, K, V = 1, 4, 64, 64
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    if flag_gems.vendor_name == "ascend":
        q, k, v = q * 0.3, k * 0.3, v * 0.3
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=dtype))
    beta = torch.rand(B, T, H, device=device, dtype=dtype).sigmoid()
    scale = K**-0.5

    ref_o, _ = naive_chunk_gated_delta_rule_fwd(q, k, v, g, beta, scale, None)

    result = flag_gems.chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
    )
    res_o = result[1]

    torch.testing.assert_close(res_o.float(), ref_o, rtol=1e-1, atol=2e-1)


@pytest.mark.chunk_gated_delta_rule_fwd
@pytest.mark.xfail(
    flag_gems.vendor_name != "ascend",
    reason="Triton 3.6.0 compilation error on Hopper: 'ttng.warp_group_dot' op pipeliner issue",
)
@pytest.mark.parametrize("T", [64, 128])
def test_chunk_gated_delta_rule_fwd_with_cu_seqlens(T):
    device = flag_gems.device
    dtype = torch.bfloat16
    torch.manual_seed(1)

    B, H, K, V = 1, 4, 64, 64
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    if flag_gems.vendor_name == "ascend":
        q, k, v = q * 0.3, k * 0.3, v * 0.3
    g = F.logsigmoid(torch.randn(B, T, H, device=device, dtype=dtype))
    beta = torch.rand(B, T, H, device=device, dtype=dtype).sigmoid()
    scale = K**-0.5
    cu_seqlens = torch.arange(T + 1, device=device, dtype=torch.long)
    # Varlen mode takes one initial state per sequence, not per batch row.
    N = len(cu_seqlens) - 1
    initial_state = torch.zeros(N, H, K, V, device=device, dtype=dtype)

    result = flag_gems.chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    # Verify output shapes are correct
    res_o = result[1]
    res_final_state = result[3]
    assert res_o.shape == (B, T, H, V)
    assert res_final_state.shape == (N, H, K, V)
