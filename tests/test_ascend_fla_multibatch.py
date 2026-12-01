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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend FLA multi-batch delta rule tests",
)


@pytest.mark.parametrize("B", [2, 3])
@pytest.mark.parametrize("T", [64, 96])
@pytest.mark.parametrize("Hg", [2, 4])
def test_ascend_fla_multibatch_matches_single_batch(B, T, Hg):
    from flag_gems.runtime.backend._ascend.fla.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )
    from flag_gems.runtime.backend._ascend.fla.chunk_o import chunk_fwd_o
    from flag_gems.runtime.backend._ascend.fla.wy_fast import recompute_w_u_fwd

    torch.manual_seed(42)
    H, K, V, BT = 4, 128, 128, 64
    device = flag_gems.device

    # Use distinct per-batch scales on g and beta so batch-0 mis-indexing fails loudly.
    q = torch.randn((B, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((B, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((B, T, H, V), dtype=torch.bfloat16, device=device) * 0.2
    A = torch.randn((B, T, H, BT), dtype=torch.bfloat16, device=device) * 0.05
    batch_bias = torch.arange(B, dtype=torch.float32, device=device).view(B, 1, 1)
    g = (
        -torch.rand((B, T, H), dtype=torch.float32, device=device) * 0.2
        - 0.15 * batch_bias
    )
    beta = (
        torch.rand((B, T, H), dtype=torch.float32, device=device) * 0.5
        + 0.2 * batch_bias
    )
    h0 = torch.randn((B, H, K, V), dtype=torch.float32, device=device) * 0.1

    w_batched, u_batched = recompute_w_u_fwd(k=k, v=v, beta=beta, g_cumsum=g, A=A)
    h_batched, v_new_batched, ht_batched = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w_batched,
        u=u_batched,
        g=g,
        initial_state=h0,
        output_final_state=True,
        chunk_size=BT,
        save_new_value=True,
    )
    o_batched = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new_batched,
        h=h_batched,
        g=g,
        chunk_size=BT,
    )

    for b in range(B):
        w_ref, u_ref = recompute_w_u_fwd(
            k=k[b : b + 1].contiguous(),
            v=v[b : b + 1].contiguous(),
            beta=beta[b : b + 1].contiguous(),
            g_cumsum=g[b : b + 1].contiguous(),
            A=A[b : b + 1].contiguous(),
        )
        h_ref, v_new_ref, ht_ref = chunk_gated_delta_rule_fwd_h(
            k=k[b : b + 1].contiguous(),
            w=w_ref,
            u=u_ref,
            g=g[b : b + 1].contiguous(),
            initial_state=h0[b : b + 1].contiguous(),
            output_final_state=True,
            chunk_size=BT,
            save_new_value=True,
        )
        o_ref = chunk_fwd_o(
            q=q[b : b + 1].contiguous(),
            k=k[b : b + 1].contiguous(),
            v=v_new_ref,
            h=h_ref,
            g=g[b : b + 1].contiguous(),
            chunk_size=BT,
        )

        torch.testing.assert_close(w_batched[b : b + 1], w_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(u_batched[b : b + 1], u_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(h_batched[b : b + 1], h_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            v_new_batched[b : b + 1], v_new_ref, rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(ht_batched[b : b + 1], ht_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(o_batched[b : b + 1], o_ref, rtol=1e-2, atol=1e-2)
