# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import flag_gems


@pytest.mark.scaled_dot_product_attention
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon SDPA masking")
@pytest.mark.parametrize("kind", ["boolean", "additive", "strided"])
def test_hygon_sdpa_mask(kind):
    torch.manual_seed(331)
    device = flag_gems.device
    q, k, v = [
        torch.randn(
            2, 2, length, 64, device=device, dtype=torch.float16, requires_grad=True
        )
        for length in (65, 97, 97)
    ]
    if kind == "boolean":
        mask = torch.ones(65, 97, device=device, dtype=torch.bool).tril()
        mask[4] = False
    elif kind == "additive":
        mask = torch.randn(2, 1, 65, 97, device=device)
        mask[:, :, 4] = -torch.inf
    else:
        mask = torch.randn(1, 2, 1, 194, device=device)[..., ::2]

    with sdpa_kernel(SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=mask
        )
    actual = flag_gems.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if kind != "strided":
        assert torch.count_nonzero(actual[:, :, 4]) == 0
    torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.003)
    grad = torch.randn_like(actual)
    ref_grads = torch.autograd.grad(expected, (q, k, v), grad.float())
    grads = torch.autograd.grad(actual, (q, k, v), grad)
    for result, ref in zip(grads, ref_grads):
        torch.testing.assert_close(result, ref, atol=0.006, rtol=0.006)
