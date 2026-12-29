import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Small shapes for attention accuracy tests:
# (batch, heads, seq_len, head_dim) combinations covering common
# attention patterns from single-batch single-head to multi-batch multi-head
ATTENTION_SHAPES = [
    (1, 2, 8, 16),
    (2, 4, 16, 32),
    (4, 8, 32, 64),
]


def _get_atol_for_dtype(dtype, value=None):
    if dtype == torch.bfloat16:
        atol = 2e-3
    else:
        atol = 3e-4
    if value is not None and flag_gems.vendor_name == "iluvatar":
        # The kernel casts softmax probabilities to the value dtype before the
        # PV dot (standard FlashAttention), as native does. Relative to the
        # fp64 CPU reference this quantization bounds the absolute error by
        # roughly eps(dtype) * max|V|, which exceeds the base atol for BF16.
        atol += torch.finfo(dtype).eps * value.float().abs().max().item()
    return atol


def _sdpa_reference(query, key, value, is_causal):
    """Reference SDPA output.

    Iluvatar's opaque ATen SDPA kernel is itself inaccurate (measured up to
    ~4e-3 for fp32 causal and ~3e-2 for bf16 vs an fp64 oracle on this
    backend), so on Iluvatar the reference is evaluated on the CPU in float64
    instead of running the vendor kernel first and only moving its result.
    """
    if flag_gems.vendor_name == "iluvatar":
        return torch.nn.functional.scaled_dot_product_attention(
            query.cpu().double(),
            key.cpu().double(),
            value.cpu().double(),
            is_causal=is_causal,
        )
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, is_causal=is_causal
    )


@pytest.mark.efficient_attention_forward
@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.parametrize("shape", ATTENTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_efficient_attention(shape, dtype):
    batch, num_heads, seq_len, head_dim = shape

    query = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    key = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    value = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )

    ref_out = utils.to_reference(_sdpa_reference(query, key, value, is_causal=False))

    res_out, _, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attn_bias=None,
        compute_log_sumexp=False,
        dropout_p=0.0,
        is_causal=False,
    )

    utils.gems_assert_close(
        res_out, ref_out, dtype, atol=_get_atol_for_dtype(dtype, value)
    )


@pytest.mark.efficient_attention_forward
@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.parametrize("shape", ATTENTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_efficient_attention_causal(shape, dtype):
    batch, num_heads, seq_len, head_dim = shape

    query = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    key = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    value = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )

    ref_out = utils.to_reference(_sdpa_reference(query, key, value, is_causal=True))

    res_out, _, _, _ = flag_gems._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attn_bias=None,
        compute_log_sumexp=False,
        dropout_p=0.0,
        is_causal=True,
    )

    utils.gems_assert_close(
        res_out, ref_out, dtype, atol=_get_atol_for_dtype(dtype, value)
    )


@pytest.mark.efficient_attention_forward
@pytest.mark.scaled_dot_product_efficient_attention
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="Known Ascend failure tracked in tools/ascend-daily-op-blacklist.txt",
)
@pytest.mark.parametrize("shape", ATTENTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_efficient_attention_logsumexp(shape, dtype):
    batch, num_heads, seq_len, head_dim = shape

    query = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    key = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )
    value = torch.randn(
        batch, num_heads, seq_len, head_dim, dtype=dtype, device=flag_gems.device
    )

    ref_out = utils.to_reference(_sdpa_reference(query, key, value, is_causal=False))

    # Reference log_sumexp from the native aten op (run on device, outside
    # `use_gems()`). It is padded to ceil(seq_len / 32) * 32, so slice to
    # seq_len before comparing.
    _, ref_log_sumexp, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attn_bias=None,
        compute_log_sumexp=True,
        dropout_p=0.0,
        is_causal=False,
    )
    ref_log_sumexp = ref_log_sumexp[:, :, :seq_len]
    if flag_gems.vendor_name == "iluvatar":
        # Iluvatar's ATen forward saves ``-log2(sum(exp(scores)))`` while
        # FlagGems returns the natural-log logsumexp; convert the vendor
        # reference into the convention the candidate uses.
        ref_log_sumexp = -ref_log_sumexp * math.log(2)
    ref_log_sumexp = utils.to_reference(ref_log_sumexp)

    (
        res_out,
        res_log_sumexp,
        _,
        _,
    ) = flag_gems._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attn_bias=None,
        compute_log_sumexp=True,
        dropout_p=0.0,
        is_causal=False,
    )

    utils.gems_assert_close(
        res_out, ref_out, dtype, atol=_get_atol_for_dtype(dtype, value)
    )
    # log_sumexp is always float32 regardless of input dtype.
    utils.gems_assert_close(
        res_log_sumexp, ref_log_sumexp, torch.float32, atol=_get_atol_for_dtype(dtype)
    )
