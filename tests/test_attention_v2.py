"""Regression coverage for split-KV and the raw-K SDPA backward path."""

import pytest
import torch

import flag_gems


@pytest.mark.scaled_dot_product_attention_backward
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "shape,strided",
    [
        ((1, 2, 2, 128, 128, 64), False),
        ((2, 6, 2, 17, 73, 64), True),
        ((1, 4, 1, 129, 81, 128), False),
        ((1, 4, 2, 17, 33, 256), True),
    ],
)
def test_sdpa_raw_k_backward(dtype, causal, shape, strided):
    b, h, hk, n, k, d = shape
    torch.manual_seed(4812)
    args = []
    for heads, length in [(h, n), (hk, k), (hk, k)]:
        x = torch.randn(
            b,
            heads * (2 if strided else 1),
            length,
            d,
            device=flag_gems.device,
            dtype=dtype,
        )
        if strided:
            x = x[:, ::2]
        args.append(x.detach().requires_grad_())
    refs = [x.detach().clone().requires_grad_() for x in args]
    expected = torch.nn.functional.scaled_dot_product_attention(
        *refs, is_causal=causal, enable_gqa=h != hk
    )
    actual = flag_gems.ops.scaled_dot_product_attention(
        *args, is_causal=causal, enable_gqa=h != hk
    )
    grad = (
        torch.ones_like(actual[..., :1]).expand_as(actual)
        if strided
        else torch.randn_like(actual)
    )
    actual_grads = torch.autograd.grad(actual, args, grad)
    expected_grads = torch.autograd.grad(expected, refs, grad)
    for a, r in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, r, atol=2e-2, rtol=1e-2)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "paged,groups,dim", [(True, 3, 64), (True, 4, 192), (False, 3, 192), (False, 4, 64)]
)
@pytest.mark.parametrize("splits", [0, 1, 3, 8])
@pytest.mark.parametrize(
    "causal,window,softcap",
    [(False, None, 0.0), (True, None, 0.0), (True, (9, 0), 10.0)],
)
def test_varlen_split_kv(dtype, paged, groups, dim, splits, causal, window, softcap):
    if flag_gems.vendor_name != "nvidia":
        pytest.skip("CUDA split-KV path")
    torch.manual_seed(5913)
    q_lens = [1, 7, 19]
    k_lens = [65, 37, 5]
    hk = 2
    h = hk * groups
    page = 16
    cuq = torch.tensor([0, 1, 8, 27], device=flag_gems.device, dtype=torch.int32)
    cuk = torch.tensor([0, 65, 102, 107], device=flag_gems.device, dtype=torch.int32)
    used = torch.tensor(k_lens, device=flag_gems.device, dtype=torch.int32)
    q = torch.randn(27, h * 2, dim, device=flag_gems.device, dtype=dtype)[:, ::2]
    out = torch.empty(27, h * 2, dim, device=flag_gems.device, dtype=dtype)[:, ::2]
    if paged:
        k = torch.randn(32, page, hk * 2, dim, device=flag_gems.device, dtype=dtype)[
            :, :, ::2
        ]
        table = torch.randint(0, 32, (3, 5), device=flag_gems.device, dtype=torch.int32)
    else:
        k = torch.randn(107, hk * 2, dim, device=flag_gems.device, dtype=dtype)[:, ::2]
        table = None
    v = torch.empty_strided(k.shape, k.stride(), device=flag_gems.device, dtype=dtype)
    v.copy_(torch.randn_like(k))
    actual, lse = flag_gems.ops.flash_attn_varlen_func(
        q,
        k,
        v,
        max(q_lens),
        cuq,
        max(k_lens),
        cu_seqlens_k=None if paged else cuk,
        seqused_k=used if paged else None,
        block_table=table,
        out=out,
        causal=causal,
        window_size=window,
        softcap=softcap,
        num_splits=splits,
        return_softmax_lse=True,
    )
    assert actual.data_ptr() == out.data_ptr()
    qb = kb = 0
    for seq, (n, m) in enumerate(zip(q_lens, k_lens)):
        if paged:
            idx = torch.arange(m, device=flag_gems.device)
            pages = table[seq, idx // page].long()
            rk = k[pages, idx % page]
            rv = v[pages, idx % page]
        else:
            rk = k[kb : kb + m]
            rv = v[kb : kb + m]
        rk = rk.repeat_interleave(groups, dim=1).float()
        rv = rv.repeat_interleave(groups, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q[qb : qb + n].float(), rk) * dim**-0.5
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        rows = torch.arange(n, device=flag_gems.device)[:, None] + m - n
        cols = torch.arange(m, device=flag_gems.device)[None, :]
        allowed = torch.ones(n, m, device=flag_gems.device, dtype=torch.bool)
        if causal:
            allowed &= cols <= rows
        if window:
            allowed &= (cols >= rows - window[0]) & (
                cols <= rows + (0 if causal else window[1])
            )
        scores.masked_fill_(~allowed, -float("inf"))
        probabilities = torch.softmax(scores, dim=-1).nan_to_num()
        expected = torch.einsum("hqk,khd->qhd", probabilities, rv)
        expected_lse = torch.logsumexp(scores, dim=-1)
        expected_lse = torch.where(
            torch.isneginf(expected_lse), float("inf"), expected_lse
        )
        torch.testing.assert_close(
            actual[qb : qb + n].float(), expected, atol=2e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            lse[:, qb : qb + n], expected_lse, atol=2e-2, rtol=1e-2
        )
        qb += n
        kb += m
