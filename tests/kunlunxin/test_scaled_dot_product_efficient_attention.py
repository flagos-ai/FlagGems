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

"""Kunlunxin regression tests for efficient attention forward."""

import math

import pytest
import torch

import flag_gems
from tests import accuracy_utils as utils
from tests.test_scaled_dot_product_efficient_attention import _get_atol_for_dtype


def _kunlunxin_reference(query, key, value, bias, causal, scale=None):
    # Calculate the reference on CPU, including fully masked rows where
    # native XPU attention may return nonzero values.
    q, k, v = [utils.to_reference(t.cpu()).double() for t in (query, key, value)]
    sm_scale = scale if scale is not None else 1.0 / math.sqrt(q.size(-1))
    scores = (q @ k.transpose(-2, -1)) * sm_scale
    if bias is not None:
        scores += utils.to_reference(bias.cpu()).double()
    if causal:
        m, n = scores.shape[-2:]
        blocked = torch.ones((m, n), dtype=torch.bool, device="cpu").triu(n - m + 1)
        scores.masked_fill_(blocked, -torch.inf)
    lse = scores.logsumexp(-1)
    empty = lse.isneginf()
    probs = scores.softmax(-1).masked_fill(empty.unsqueeze(-1), 0.0)
    return probs @ v, lse.masked_fill(empty, 0.0)


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin bias path")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "q_len, k_len, mode, causal",
    [
        (16, 16, "shared", False),
        (33, 41, "strided", False),
        (33, 64, "sliced", False),
        (33, 64, "col_sliced", False),
        (64, 64, "packed_qkv", False),
        (16, 24, "shared", True),
        (128, 128, "query_broadcast", False),
        (129, 145, "query_broadcast", False),
        (129, 145, "row", False),
        (128, 129, "scalar", False),
        (129, 128, "row", True),
        (129, 64, "row", True),
        (784, 784, "shared", False),
    ],
)
def test_scaled_dot_product_efficient_attention_bias(dtype, q_len, k_len, mode, causal):
    batch, heads, dim = 1, 2, 64
    # Exactly representable Q/K isolate mask errors from TF32 rounding.
    q, k, v = [
        torch.randint(-4, 5, (batch, length, heads, dim), device=flag_gems.device)
        .to(dtype)
        .mul_(0.25)
        .transpose(1, 2)
        for length in (q_len, k_len, k_len)
    ]
    if mode == "sliced":
        q, k, v = [
            torch.stack((t, -t), dim=-1).flatten(-2)[..., 1::2] for t in (q, k, v)
        ]
        bias = torch.randn(1, 1, q_len, 2 * k_len, dtype=dtype, device=q.device)
        bias = bias[..., 1::2]
        bias[..., 0, :] = -torch.inf
    elif mode == "col_sliced":
        raw = torch.randn(1, 1, 2 * k_len, 2 * q_len, dtype=dtype, device=q.device)
        bias = raw.transpose(-2, -1)[:, :, 1::2, 1::2]
        bias[..., 0, :] = -torch.inf
    elif mode == "packed_qkv":
        qkv = (
            torch.randint(-4, 5, (batch, q_len, 3, heads, dim), device=flag_gems.device)
            .to(dtype)
            .mul_(0.25)
        )
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        bias = torch.zeros((1, 1, q_len, k_len), dtype=dtype, device=q.device)
        bias[..., : q_len // 2, q_len // 2 :] = -torch.inf
        bias[..., q_len // 2 :, : q_len // 2] = -torch.inf
    elif mode == "scalar":
        bias = q.new_full((1, 1, 1, 1), -100.0)
    elif mode == "query_broadcast":
        bias = torch.randn(batch, heads, 1, k_len, dtype=dtype, device=q.device)
        bias[..., ::4] = -torch.inf
    elif mode == "row":
        bias = torch.randn(batch, heads, q_len, 1, dtype=dtype, device=q.device)
        bias[..., 0, :] = -torch.inf
        bias[..., 1, :] = -100.0
    else:
        shape = (batch, heads) if mode == "strided" else (1, 1)
        bias = torch.randn(*shape, k_len, q_len, device=q.device, dtype=dtype)
        bias = bias.transpose(-2, -1)
        bias[..., 0, :] = -torch.inf
        bias[..., 1, :] = -100.0
        bias[..., 2, :-1] = -torch.inf
    ref_out, ref_lse = _kunlunxin_reference(q, k, v, bias, causal)
    out, lse, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        q, k, v, bias, True, 0.0, causal
    )
    if mode not in ("sliced", "packed_qkv"):
        assert out.stride() == q.stride()
    atol = _get_atol_for_dtype(dtype)
    utils.gems_assert_close(out, ref_out, dtype, atol=atol)
    utils.gems_assert_close(lse, ref_lse, torch.float32, atol=atol)


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin softmax")
@pytest.mark.parametrize("k_len", [128, 129])
def test_scaled_dot_product_efficient_attention_negative_scores(k_len):
    q = torch.full((1, 2, 128, 64), 4.0, device=flag_gems.device)
    k = q.new_full((1, 2, k_len, 64), -4.0)
    v = torch.ones_like(k)
    ref, ref_lse = _kunlunxin_reference(q, k, v, None, False)
    out, lse, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        q, k, v, compute_log_sumexp=True
    )
    assert out.is_contiguous()
    utils.gems_assert_close(out, ref, q.dtype)
    utils.gems_assert_close(lse, ref_lse, torch.float32)


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin softmax")
def test_scaled_dot_product_efficient_attention_small_probabilities():
    q = torch.zeros((1, 1, 32, 64), device=flag_gems.device)
    k = q.new_zeros((1, 1, 4096, 64))
    v = torch.ones_like(k)
    v[..., 0, :] = 0
    # The 4095 small probabilities contribute about 2.2% of the output.
    bias = q.new_full((1, 1, 32, 4096), -12.1)
    bias[..., 1, :] = -80.0
    bias[..., 0] = 0
    bias[..., 2, :] = -torch.inf
    ref, ref_lse = _kunlunxin_reference(q, k, v, bias, False)
    out, lse, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        q, k, v, bias, True
    )
    utils.gems_assert_close(out, ref, q.dtype)
    utils.gems_assert_close(lse, ref_lse, torch.float32)


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin fast path")
@pytest.mark.parametrize("seq_len", [64, 128])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_efficient_attention_transposed(seq_len, dtype):
    q, k, v = [
        torch.randint(-4, 5, (2, seq_len, 8, 64), device=flag_gems.device)
        .to(dtype)
        .mul_(0.25)
        .transpose(1, 2)
        for _ in range(3)
    ]
    ref, _ = _kunlunxin_reference(q, k, v, None, False)
    op = flag_gems._scaled_dot_product_efficient_attention
    out, lse, _, _ = op(q, k, v)
    dense, _, _, _ = op(q.contiguous(), k.contiguous(), v.contiguous())
    assert out.stride() == q.stride()
    assert dense.is_contiguous()
    assert lse.shape == (2, 8, 0)
    utils.gems_assert_close(out, ref, dtype, atol=_get_atol_for_dtype(dtype))
    utils.gems_assert_equal(out, utils.to_reference(dense))


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin fast path")
def test_scaled_dot_product_efficient_attention_causal_first_row():
    q = torch.zeros((1, 2, 64, 64), device=flag_gems.device)
    # Large values on future keys expose any nonzero exp floor on masked cells.
    v = torch.full_like(q, 100.0)
    v[..., 0, :] = 0
    ref, _ = _kunlunxin_reference(q, q, v, None, True)
    out, lse, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        q, q, v, is_causal=True
    )
    assert lse.shape == (1, 2, 0)
    utils.gems_assert_close(out, ref, q.dtype, atol=_get_atol_for_dtype(q.dtype))


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin fast path")
@pytest.mark.parametrize("seq_len", [32, 64])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_efficient_attention_fast_exp_floor(seq_len, dtype):
    q, k, v = [
        torch.full(
            (1, seq_len, 2, 64), val, device=flag_gems.device, dtype=dtype
        ).transpose(1, 2)
        for val in (1.0, -4.0, 2048.0)
    ]
    k[:, :, 0, :] = 0.0
    v[:, :, 0, :] = 0.0
    ref_out, ref_lse = _kunlunxin_reference(q, k, v, None, False)
    op = flag_gems._scaled_dot_product_efficient_attention
    out_bshd, lse_empty, _, _ = op(q, k, v)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    out_bhsd, lse_bhsd, _, _ = op(qc, kc, vc, compute_log_sumexp=True)
    out_bhsd_nolse, _, _, _ = op(qc, kc, vc, compute_log_sumexp=False)
    assert out_bshd.stride() == q.stride()
    assert out_bhsd.is_contiguous()
    assert lse_empty.shape == (1, 2, 0)
    atol = _get_atol_for_dtype(dtype)
    utils.gems_assert_close(out_bshd, ref_out, dtype, atol=atol)
    utils.gems_assert_close(out_bhsd, ref_out, dtype, atol=atol)
    utils.gems_assert_close(lse_bhsd, ref_lse, torch.float32, atol=atol)
    utils.gems_assert_equal(out_bshd, utils.to_reference(out_bhsd_nolse))


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin custom scale"
)
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("scale", [0.0625, 0.25])
def test_scaled_dot_product_efficient_attention_custom_scale(with_bias, scale):
    seq_len = 129 if with_bias else 64
    q, k, v = [
        torch.randint(-4, 5, (1, seq_len, 2, 64), device=flag_gems.device)
        .to(torch.float32)
        .mul_(0.25)
        .transpose(1, 2)
        for _ in range(3)
    ]
    bias = (
        torch.randn(1, 2, seq_len, seq_len, device=q.device, dtype=q.dtype)
        if with_bias
        else None
    )
    ref_out, ref_lse = _kunlunxin_reference(q, k, v, bias, False, scale=scale)
    out, lse, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        q,
        k,
        v,
        attn_bias=bias,
        compute_log_sumexp=with_bias,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    assert out.stride() == q.stride()
    atol = _get_atol_for_dtype(q.dtype)
    utils.gems_assert_close(out, ref_out, q.dtype, atol=atol)
    if with_bias:
        utils.gems_assert_close(lse, ref_lse, torch.float32, atol=atol)
    else:
        assert lse.shape == (1, 2, 0)


@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin score chunks"
)
def test_scaled_dot_product_efficient_attention_chunked(monkeypatch):
    # Force several launches, including a partial final chunk across heads.
    op = flag_gems._scaled_dot_product_efficient_attention
    monkeypatch.setitem(op.__globals__, "_MAX_SCORE_ELEMENTS", 3 * 64 * 256)
    q = torch.zeros((2, 2, 256, 64), device=flag_gems.device)
    v = torch.randn_like(q)
    mask = torch.rand((2, 2, 256, 256), device=q.device) > 0.5
    bias = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
    ref, _ = _kunlunxin_reference(q, q, v, bias, True)
    out, lse, _, _ = op(q, q, v, bias, False, 0.0, True)
    assert lse.shape == (2, 2, 0)
    utils.gems_assert_close(out, ref, q.dtype, atol=_get_atol_for_dtype(q.dtype))
