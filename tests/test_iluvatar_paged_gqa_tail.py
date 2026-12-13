import pytest
import torch

import flag_gems


@pytest.mark.skipif(flag_gems.vendor_name != "iluvatar", reason="Requires Iluvatar")
@pytest.mark.parametrize("length", [17, 34, 16385])
@pytest.mark.parametrize("heads", [4, 6])
@pytest.mark.parametrize("quantized", [False, True])
def test_decode_ignores_unused_kv_page_entries(length, heads, quantized):
    from flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention import (
        carve_k8v4_kv_and_scale_views,
        compute_k8v4_page_bytes,
        paged_gqa_attention,
        reshape_and_cache_k8v4,
    )

    device = flag_gems.device
    pages = (length + 15) // 16
    head_size = 256
    query = torch.randn(1, heads, head_size, device=device, dtype=torch.bfloat16)
    key = torch.randn(pages, 16, 1, head_size, device=device, dtype=query.dtype)
    value = torch.randn_like(key)
    keys, values, scales = key, value, None
    if quantized:
        storage = torch.empty(
            pages * compute_k8v4_page_bytes(16, 1, head_size),
            dtype=torch.int8,
            device=device,
        )
        half_head = head_size // 2
        view = storage[: pages * 3 * 16 * half_head].view(pages, 3, 16, 1, half_head)
        keys, values, _, value_scales, scales = carve_k8v4_kv_and_scale_views(view)
        reshape_and_cache_k8v4(
            key.flatten(0, 1)[:length],
            value.flatten(0, 1)[:length],
            keys,
            values,
            torch.arange(length, device=device),
            k_scale_cache=scales,
        )

    table = torch.arange(pages, device=device, dtype=torch.int32).unsqueeze(0)
    query_offsets = torch.tensor([0, 1], device=device, dtype=torch.int32)
    lengths = torch.tensor([length], device=device, dtype=torch.int32)

    def decode():
        return paged_gqa_attention(
            query,
            keys,
            values,
            query_offsets,
            lengths,
            table,
            max_query_len=1,
            key_scale=scales,
        )

    reference = decode()
    assert reference.isfinite().all()
    if quantized:
        value_scales[-1, length % 16 :].fill_(torch.nan)
    else:
        values[-1, length % 16 :].fill_(torch.nan)
    torch.testing.assert_close(decode(), reference, atol=0, rtol=0)
