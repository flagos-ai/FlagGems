"""Exercise packed GQA rows, partial tiles, strides, and returned LSE."""

import pytest
import torch

import flag_gems


@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("groups", [3, 4])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("causal,window", [(False, None), (True, None), (True, (9, 3))])
def test_varlen_packed_gqa(dtype, groups, paged, causal, window):
    if flag_gems.vendor_name != "nvidia":
        pytest.skip("CUDA packed GQA path")
    torch.manual_seed(1234)
    device = flag_gems.device
    query_lens = [1, 7, 23]
    key_lens = [73, 19, 5]
    heads_k, dim, page_size = 2, 64, 16
    heads_q = heads_k * groups
    q = torch.randn(sum(query_lens), heads_q * 2, dim, device=device, dtype=dtype)[
        :, ::2
    ]
    out = torch.empty(sum(query_lens), heads_q * 2, dim, device=device, dtype=dtype)[
        :, ::2
    ]
    cu_q = torch.tensor([0, 1, 8, 31], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 73, 92, 97], device=device, dtype=torch.int32)
    used_k = torch.tensor(key_lens, device=device, dtype=torch.int32)
    if paged:
        k = torch.randn(32, page_size, heads_k * 2, dim, device=device, dtype=dtype)[
            :, :, ::2
        ]
        table = torch.randint(0, 32, (3, 5), device=device, dtype=torch.int32)
    else:
        k = torch.randn(sum(key_lens), heads_k * 2, dim, device=device, dtype=dtype)[
            :, ::2
        ]
        table = None
    # Match the API's supported equal-stride K/V contract.
    v_storage = torch.randn_like(k, memory_format=torch.preserve_format)
    v = torch.empty_strided(k.shape, k.stride(), device=device, dtype=dtype)
    v.copy_(v_storage)
    result, lse = flag_gems.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        max(query_lens),
        cu_q,
        max(key_lens),
        cu_seqlens_k=None if paged else cu_k,
        seqused_k=used_k if paged else None,
        causal=causal,
        window_size=window,
        block_table=table,
        out=out,
        return_softmax_lse=True,
    )
    assert result.data_ptr() == out.data_ptr()
    q_start = k_start = 0
    for batch, (q_len, k_len) in enumerate(zip(query_lens, key_lens)):
        if paged:
            positions = torch.arange(k_len, device=device)
            pages = table[batch, positions // page_size].long()
            ref_k = k[pages, positions % page_size]
            ref_v = v[pages, positions % page_size]
        else:
            ref_k = k[k_start : k_start + k_len]
            ref_v = v[k_start : k_start + k_len]
        ref_k = ref_k.repeat_interleave(groups, dim=1).float()
        ref_v = ref_v.repeat_interleave(groups, dim=1).float()
        ref_q = q[q_start : q_start + q_len].float()
        scores = torch.einsum("qhd,khd->hqk", ref_q, ref_k) * dim**-0.5
        rows = torch.arange(q_len, device=device)[:, None] + k_len - q_len
        cols = torch.arange(k_len, device=device)[None, :]
        allowed = torch.ones((q_len, k_len), device=device, dtype=torch.bool)
        if causal:
            allowed &= cols <= rows
        if window is not None:
            allowed &= (cols >= rows - window[0]) & (
                cols <= rows + (0 if causal else window[1])
            )
        scores.masked_fill_(~allowed, -float("inf"))
        probabilities = torch.softmax(scores, dim=-1).nan_to_num()
        expected = torch.einsum("hqk,khd->qhd", probabilities, ref_v)
        expected_lse = torch.logsumexp(scores, dim=-1)
        expected_lse = torch.where(
            torch.isneginf(expected_lse), float("inf"), expected_lse
        )
        torch.testing.assert_close(
            result[q_start : q_start + q_len].float(), expected, atol=2e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            lse[:, q_start : q_start + q_len], expected_lse, atol=2e-2, rtol=1e-2
        )
        q_start += q_len
        k_start += k_len


@pytest.mark.scaled_dot_product_attention
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "q_len,k_len,scale",
    [
        (17, 73, None),
        (129, 81, None),
        (17, 73, 0.2),
        (129, 81, 0.2),
        (128, 128, 0.0),
        (128, 128, -0.2),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
def test_sdpa_forward_lse(dtype, q_len, k_len, causal, scale):
    from flag_gems.ops.attention import scaled_dot_product_attention_forward

    torch.manual_seed(2345)
    device = flag_gems.device
    dim, heads_q, heads_k = 64, 4, 2
    q = torch.randn(2, heads_q, q_len, dim, device=device, dtype=dtype)
    k = torch.randn(2, heads_k, k_len, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    out, lse = scaled_dot_product_attention_forward(
        q, k, v, is_causal=causal, scale=scale, enable_gqa=True
    )
    sm_scale = dim**-0.5 if scale is None else scale
    scores = (
        q.float() @ k.repeat_interleave(2, dim=1).float().transpose(-1, -2) * sm_scale
    )
    if causal:
        mask = (
            torch.arange(k_len, device=device)[None, :]
            <= torch.arange(q_len, device=device)[:, None]
        )
        scores.masked_fill_(~mask, -float("inf"))
    expected = torch.softmax(scores, dim=-1) @ v.repeat_interleave(2, dim=1).float()
    expected_lse = torch.logsumexp(scores, dim=-1) / 0.6931471805599453
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=1e-2)
