import logging

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

device = flag_gems.device

# Use the aten op for the PyTorch reference path to avoid depending on the
# private torch._... alias across PyTorch versions.
sdpa_math = torch.ops.aten._scaled_dot_product_attention_math
generic_math = (
    flag_gems._scaled_dot_product_attention_math.__module__
    == "flag_gems.ops._scaled_dot_product_attention_math"
)


@pytest.fixture
def math_caplog(caplog, monkeypatch):
    op_logger = logging.getLogger(
        utils.gems_log_logger(flag_gems._scaled_dot_product_attention_math)
    )
    # Exercise capture even when another test disabled log propagation.
    monkeypatch.setattr(op_logger, "propagate", False)
    op_logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        op_logger.removeHandler(caplog.handler)


# Cases cover: (1) equal q/kv seq lens with and without causal masking, (2)
# differing q/kv seq lens, (3) an explicit float attn_mask, and (4) custom
# scale values. attn_mask is only used when is_causal=False because the aten
# op rejects attn_mask+is_causal=True.
@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len, head_size, use_mask, is_causal, scale",
    [
        # equal q/kv seq lens, both causal settings
        (2, 4, 8, 8, 16, False, False, None),
        (2, 4, 8, 8, 16, False, True, None),
        (2, 4, 32, 32, 32, False, False, None),
        (2, 4, 32, 32, 32, False, True, None),
        (4, 8, 64, 64, 64, False, False, None),
        (4, 8, 64, 64, 64, False, True, None),
        (2, 4, 128, 128, 128, False, False, None),
        (2, 4, 128, 128, 128, False, True, None),
        (1, 2, 256, 256, 64, False, False, None),
        (1, 2, 256, 256, 64, False, True, None),
        # differing q/kv seq lens (causal=False only)
        (2, 4, 32, 64, 32, False, False, None),
        (4, 8, 64, 128, 64, False, False, None),
        (2, 4, 128, 64, 64, False, False, None),
        # explicit float attn_mask
        (2, 4, 32, 32, 32, True, False, None),
        (4, 8, 64, 64, 64, True, False, None),
        # custom scale values
        (2, 4, 32, 32, 32, False, False, 0.5),
        (2, 4, 32, 32, 32, False, False, 1.0),
        (2, 4, 32, 32, 32, False, False, 2.0),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_attention_math(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    use_mask,
    is_causal,
    scale,
    dtype,
):
    utils.init_seed(1234567890)

    q = torch.randn(batch, num_head, q_seq_len, head_size, dtype=dtype, device=device)
    k = torch.randn(batch, num_head, kv_seq_len, head_size, dtype=dtype, device=device)
    v = torch.randn(batch, num_head, kv_seq_len, head_size, dtype=dtype, device=device)
    attn_mask = (
        torch.randn(q_seq_len, kv_seq_len, dtype=dtype, device=device)
        if use_mask
        else None
    )

    ref_q = utils.to_reference(q)
    ref_k = utils.to_reference(k)
    ref_v = utils.to_reference(v)
    ref_mask = utils.to_reference(attn_mask)

    ref_out, ref_weights = sdpa_math(
        ref_q, ref_k, ref_v, attn_mask=ref_mask, is_causal=is_causal, scale=scale
    )

    res_out, res_weights = flag_gems._scaled_dot_product_attention_math(
        q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale
    )

    utils.gems_assert_close(res_out, ref_out, dtype, atol=3e-2)
    utils.gems_assert_close(res_weights, ref_weights, dtype, atol=3e-2)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.parametrize(
    "heads,key_heads,value_heads,q_len,kv_len,head_dim,use_mask,is_causal",
    [
        (4, 2, 2, 8, 8, 16, False, False),
        (8, 1, 1, 1, 65, 16, False, False),
        pytest.param(
            8,
            2,
            4,
            33,
            65,
            24,
            False,
            False,
            marks=pytest.mark.skipif(
                not generic_math,
                reason="Independent K/V groups test the generic kernel",
            ),
        ),
        (8, 2, 2, 7, 11, 16, True, False),
        (8, 2, 2, 7, 11, 16, False, True),
        (4, 4, 4, 8, 8, 16, False, False),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_scaled_dot_product_attention_math_gqa(
    heads,
    key_heads,
    value_heads,
    q_len,
    kv_len,
    head_dim,
    use_mask,
    is_causal,
    dtype,
    math_caplog,
):
    utils.init_seed(1234567890)
    q = torch.randn(2, heads, q_len, head_dim, dtype=dtype, device=device)
    k = torch.randn(2, key_heads, kv_len, head_dim, dtype=dtype, device=device)
    v = torch.randn(2, value_heads, kv_len, head_dim, dtype=dtype, device=device)
    attn_mask = None
    if use_mask:
        attn_mask = torch.randn(2, heads, q_len, kv_len, dtype=dtype, device=device)
        attn_mask[0, 0, 0, :] = -float("inf")

    ref_out, ref_weights = sdpa_math(
        utils.to_reference(q),
        utils.to_reference(k),
        utils.to_reference(v),
        attn_mask=utils.to_reference(attn_mask),
        is_causal=is_causal,
        scale=0.25,
        enable_gqa=True,
    )
    gems_op = flag_gems._scaled_dot_product_attention_math
    with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        res_out, res_weights = gems_op(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=0.25,
            enable_gqa=True,
        )

    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, dtype, atol=3e-2)
    utils.gems_assert_close(res_weights, ref_weights, dtype, atol=3e-2)


@pytest.mark.scaled_dot_product_attention_math
def test_scaled_dot_product_attention_math_positional_dropout_mask_gqa(math_caplog):
    utils.init_seed(1234567890)
    q = torch.randn(2, 4, 8, 16, dtype=torch.float16, device=device)
    k = torch.randn(2, 2, 8, 16, dtype=q.dtype, device=device)
    v = torch.randn(2, 2, 8, 16, dtype=q.dtype, device=device)
    dropout_mask = torch.zeros(2, 4, 8, 8, dtype=torch.bool, device=device)

    ref_out, ref_weights = sdpa_math(
        q.cpu(),
        k.cpu(),
        v.cpu(),
        None,
        0.0,
        False,
        dropout_mask.cpu(),
        scale=0.25,
        enable_gqa=True,
    )
    gems_op = flag_gems._scaled_dot_product_attention_math
    with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        res_out, res_weights = gems_op(
            q, k, v, None, 0.0, False, dropout_mask, scale=0.25, enable_gqa=True
        )

    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, q.dtype, atol=3e-2)
    utils.gems_assert_close(res_weights, ref_weights, q.dtype, atol=3e-2)


@pytest.mark.scaled_dot_product_attention_math
def test_scaled_dot_product_attention_math_broadcast_heads(math_caplog):
    utils.init_seed(1234567890)
    q = torch.randn(2, 4, 8, 16, dtype=torch.float16, device=device)
    k = torch.randn(2, 1, 8, 16, dtype=q.dtype, device=device)
    v = torch.randn(2, 1, 8, 16, dtype=q.dtype, device=device)
    ref_out, ref_weights = sdpa_math(q.cpu(), k.cpu(), v.cpu(), enable_gqa=False)
    gems_op = flag_gems._scaled_dot_product_attention_math
    with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        res_out, res_weights = gems_op(q, k, v, enable_gqa=False)
    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )

    utils.gems_assert_close(res_out, ref_out, q.dtype, atol=3e-2)
    utils.gems_assert_close(res_weights, ref_weights, q.dtype, atol=3e-2)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(not generic_math, reason="Legacy positional scale is a generic API")
def test_scaled_dot_product_attention_math_legacy_positional_scale(math_caplog):
    utils.init_seed(1234567890)
    q = torch.randn(2, 4, 8, 16, dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref_out, ref_weights = sdpa_math(q.cpu(), k.cpu(), v.cpu(), scale=0.5)
    gems_op = flag_gems._scaled_dot_product_attention_math
    with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        res_out, res_weights = gems_op(q, k, v, None, 0.0, False, 0.5)
    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )

    utils.gems_assert_close(res_out, ref_out, q.dtype, atol=3e-2)
    utils.gems_assert_close(res_weights, ref_weights, q.dtype, atol=3e-2)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(not generic_math, reason="Checks the generic kernel's empty heads")
@pytest.mark.parametrize("key_heads,value_heads", [(0, 0), (0, 1), (1, 0)])
def test_scaled_dot_product_attention_math_empty_heads(
    key_heads, value_heads, math_caplog
):
    q = torch.empty(2, 0, 8, 16, dtype=torch.float16, device=device)
    k = torch.empty(2, key_heads, 8, 16, dtype=q.dtype, device=device)
    v = torch.empty(2, value_heads, 8, 16, dtype=q.dtype, device=device)
    ref_out, ref_weights = sdpa_math(q.cpu(), k.cpu(), v.cpu())
    gems_op = flag_gems._scaled_dot_product_attention_math

    with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
        res_out, res_weights = gems_op(q, k, v)

    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )
    assert res_out.shape == ref_out.shape and res_out.dtype == ref_out.dtype
    assert (
        res_weights.shape == ref_weights.shape
        and res_weights.dtype == ref_weights.dtype
    )
    assert res_out.numel() == 0 and res_weights.numel() == 0

    # PyTorch 2.11 can crash for zero K/V heads with enable_gqa=True.
    with pytest.raises(RuntimeError, match="query heads must be divisible"):
        gems_op(q, k, v, enable_gqa=True)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(not generic_math, reason="Checks the generic kernel's empty heads")
@pytest.mark.parametrize("key_heads,value_heads", [(2, 1), (1, 2)])
def test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast(
    key_heads, value_heads
):
    q = torch.empty(2, 0, 8, 16, dtype=torch.float16, device=device)
    k = torch.empty(2, key_heads, 8, 16, dtype=q.dtype, device=device)
    v = torch.empty(2, value_heads, 8, 16, dtype=q.dtype, device=device)
    with pytest.raises(RuntimeError):
        sdpa_math(q.cpu(), k.cpu(), v.cpu())
    with pytest.raises(RuntimeError, match="key and value heads must match"):
        flag_gems._scaled_dot_product_attention_math(q, k, v)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(not generic_math, reason="Checks the generic kernel's empty grid")
@pytest.mark.parametrize("batch,q_seq_len", [(0, 8), (2, 0)], ids=["batch", "query"])
def test_scaled_dot_product_attention_math_empty_grid(batch, q_seq_len):
    query = torch.empty(batch, 2, q_seq_len, 16, dtype=torch.float32, device=device)
    key = torch.empty(batch, 2, 8, 16, dtype=query.dtype, device=device)
    value = torch.empty_like(key)
    expected_out, expected_weights = sdpa_math(query.cpu(), key.cpu(), value.cpu())
    out, weights = flag_gems._scaled_dot_product_attention_math(query, key, value)

    assert out.device == weights.device == query.device
    torch.testing.assert_close(out.cpu(), expected_out)
    torch.testing.assert_close(weights.cpu(), expected_weights)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(not generic_math, reason="Checks generic GQA error handling")
@pytest.mark.parametrize("key_heads,value_heads", [(4, 2), (2, 4)])
def test_scaled_dot_product_attention_math_invalid_gqa(key_heads, value_heads):
    q = torch.randn(2, 6, 8, 16, dtype=torch.float16, device=device)
    k = torch.randn(2, key_heads, 8, 16, dtype=q.dtype, device=device)
    v = torch.randn(2, value_heads, 8, 16, dtype=q.dtype, device=device)
    with pytest.raises(RuntimeError, match="query heads must be divisible"):
        flag_gems._scaled_dot_product_attention_math(q, k, v, enable_gqa=True)


@pytest.mark.scaled_dot_product_attention_math
@pytest.mark.skipif(device != "cuda", reason="Forces the CUDA SDPA math backend")
def test_flaggems_sdpa_math_dispatch_gqa(math_caplog):
    utils.init_seed(1234567890)
    q = torch.randn(2, 4, 8, 16, dtype=torch.float16, device=device)
    k = torch.randn(2, 2, 8, 16, dtype=q.dtype, device=device)
    v = torch.randn(2, 2, 8, 16, dtype=q.dtype, device=device)
    ref_out, _ = sdpa_math(q.cpu(), k.cpu(), v.cpu(), enable_gqa=True)
    gems_op = flag_gems._scaled_dot_product_attention_math
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["_scaled_dot_product_attention_math"])
        with math_caplog.at_level("DEBUG", logger=utils.gems_log_logger(gems_op)):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                res_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, enable_gqa=True
                )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    assert (
        f"{utils.gems_log_prefix(gems_op)} _SCALED_DOT_PRODUCT_ATTENTION_MATH"
        in math_caplog.text
    )
    utils.gems_assert_close(res_out, ref_out, q.dtype, atol=3e-2)


if flag_gems.vendor_name == "kunlunxin":

    @pytest.mark.scaled_dot_product_attention_math
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_scaled_dot_product_attention_math_finite_mask_min(dtype):
        # Equal logits give uniform weights even at the lowest finite bias.
        # Use a partial last key tile so padding must stay out of the denominator.
        q = torch.zeros(1, 1, 8, 16, dtype=dtype, device=device)
        k = torch.zeros(1, 1, 17, 16, dtype=dtype, device=device)
        v = torch.ones_like(k)
        attn_mask = torch.full(
            (8, 17), torch.finfo(dtype).min, dtype=dtype, device=device
        )
        attn_mask[1, :] = -float("inf")  # Fully masked: zero weights and output.
        attn_mask[2, 1:-1] = -float("inf")  # Keep only the first and last real keys.

        # Upcast: with all-ones values the reference's weights-times-values product
        # accumulates the reduced-precision rounding of every key coherently, which
        # alone exceeds the float32 tolerance.
        ref_out, ref_weights = sdpa_math(
            utils.to_reference(q, upcast=True),
            utils.to_reference(k, upcast=True),
            utils.to_reference(v, upcast=True),
            attn_mask=utils.to_reference(attn_mask, upcast=True),
        )
        out, weights = flag_gems._scaled_dot_product_attention_math(
            q, k, v, attn_mask=attn_mask
        )

        utils.gems_assert_close(out, ref_out, dtype)
        utils.gems_assert_close(weights, ref_weights, dtype)

    @pytest.mark.scaled_dot_product_attention_math
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_scaled_dot_product_attention_math_value_dim(dtype):
        """V may have its own head dim, in which case the output carries it."""
        utils.init_seed(1234567890)

        q = torch.randn(2, 4, 16, 32, dtype=dtype, device=device)
        k = torch.randn(2, 4, 16, 32, dtype=dtype, device=device)
        v = torch.randn(2, 4, 16, 64, dtype=dtype, device=device)

        ref_out, ref_weights = sdpa_math(
            utils.to_reference(q), utils.to_reference(k), utils.to_reference(v)
        )

        res_out, res_weights = flag_gems._scaled_dot_product_attention_math(q, k, v)

        assert res_out.shape == ref_out.shape
        utils.gems_assert_close(res_out, ref_out, dtype, atol=3e-2)
        utils.gems_assert_close(res_weights, ref_weights, dtype, atol=3e-2)

    @pytest.mark.scaled_dot_product_attention_math
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_scaled_dot_product_attention_math_bool_attn_mask(dtype):
        """A boolean mask means True attends, False is masked out."""
        utils.init_seed(1234567890)

        q = torch.randn(2, 4, 16, 32, dtype=dtype, device=device)
        k = torch.randn(2, 4, 16, 32, dtype=dtype, device=device)
        v = torch.randn(2, 4, 16, 32, dtype=dtype, device=device)
        attn_mask = torch.zeros(16, 16, dtype=torch.bool, device=device)
        attn_mask[:, ::2] = True
        attn_mask[0, :] = True
        # The float equivalent of a boolean mask is the additive bias 0 / -inf.
        ref_mask = torch.where(attn_mask, 0.0, -float("inf")).to(dtype)

        ref_out, ref_weights = sdpa_math(
            utils.to_reference(q),
            utils.to_reference(k),
            utils.to_reference(v),
            attn_mask=utils.to_reference(ref_mask),
        )

        res_out, res_weights = flag_gems._scaled_dot_product_attention_math(
            q, k, v, attn_mask=attn_mask
        )

        utils.gems_assert_close(res_out, ref_out, dtype, atol=3e-2)
        utils.gems_assert_close(res_weights, ref_weights, dtype, atol=3e-2)

    math_entries = pytest.mark.parametrize(
        "op",
        [
            pytest.param(
                flag_gems._scaled_dot_product_attention_math,
                id="math",
                marks=pytest.mark.scaled_dot_product_attention_math,
            ),
            pytest.param(
                flag_gems._scaled_dot_product_attention_math_for_mps,
                id="math_for_mps",
                marks=pytest.mark.scaled_dot_product_attention_math_for_mps,
            ),
        ],
    )

    @math_entries
    @pytest.mark.parametrize(
        "q_heads,k_heads,v_heads",
        [(3, 2, 2), (3, 3, 2), (3, 2, 3), (3, 0, 1), (3, 1, 0), (0, 2, 1)],
    )
    def test_sdpa_math_invalid_heads(op, q_heads, k_heads, v_heads):
        q = torch.empty(1, q_heads, 8, 16, device=device)
        k = torch.empty(1, k_heads, 8, 16, device=device)
        v = torch.empty(1, v_heads, 8, 16, device=device)
        with pytest.raises(RuntimeError, match="key and value heads must match"):
            op(q, k, v)

    @pytest.mark.scaled_dot_product_attention_math
    @pytest.mark.parametrize("k_heads,v_heads", [(0, 1), (1, 0), (2, 3), (3, 2)])
    def test_sdpa_math_invalid_gqa_heads(k_heads, v_heads):
        q = torch.empty(1, 3, 8, 16, device=device)
        k = torch.empty(1, k_heads, 8, 16, device=device)
        v = torch.empty(1, v_heads, 8, 16, device=device)
        with pytest.raises(RuntimeError, match="query heads must be divisible"):
            flag_gems._scaled_dot_product_attention_math(q, k, v, enable_gqa=True)

    @math_entries
    def test_sdpa_math_inconsistent_kv_length(op):
        q = torch.empty(1, 1, 8, 16, device=device)
        v = torch.empty(1, 1, 7, 16, device=device)
        with pytest.raises(RuntimeError, match="key/value sequence lengths must match"):
            op(q, q, v)

    @math_entries
    @pytest.mark.parametrize("k_heads,v_heads", [(1, 4), (4, 1)])
    def test_sdpa_math_broadcast_heads(op, k_heads, v_heads):
        q = torch.zeros(2, 4, 8, 16, device=device)
        k = torch.zeros(2, k_heads, 8, 16, device=device)
        v = torch.ones(2, v_heads, 8, 16, device=device)
        v[1] = 2
        out, weights = op(q, k, v)
        utils.gems_assert_close(out, utils.to_reference(v.expand_as(q)), q.dtype)
        expected = torch.full((2, 4, 8, 8), 1 / 8, dtype=q.dtype, device=device)
        utils.gems_assert_close(weights, utils.to_reference(expected), q.dtype)

    @math_entries
    def test_sdpa_math_empty_heads(op):
        q = torch.empty(1, 0, 8, 16, device=device)
        k = torch.empty(1, 1, 17, 16, device=device)
        v = torch.empty(1, 0, 17, 32, device=device)
        out, weights = op(q, k, v)
        assert out.shape == (1, 0, 8, 32)
        assert weights.shape == (1, 0, 8, 17)

    @math_entries
    @pytest.mark.parametrize("batch,q_len", [(0, 8), (2, 0)], ids=["batch", "query"])
    def test_sdpa_math_empty_grid(op, batch, q_len):
        q = torch.empty(batch, 2, q_len, 16, device=device)
        k = torch.empty(batch, 2, 64, 16, device=device)
        v = torch.empty(batch, 2, 64, 32, device=device)
        out, weights = op(q, k, v)
        assert out.shape == (batch, 2, q_len, 32)
        assert weights.shape == (batch, 2, q_len, 64)
        assert out.device == weights.device == q.device
        assert out.dtype == weights.dtype == q.dtype

    @pytest.mark.scaled_dot_product_attention_math
    def test_sdpa_math_fp16_gqa_decode():
        utils.init_seed(1234567890)
        q = torch.randn(2, 6, 1, 32, device="cpu", dtype=torch.float16)
        k = torch.randn(2, 3, 1024, 32, device="cpu", dtype=torch.float16)
        v = torch.randn_like(k)
        ref_out, ref_weights = sdpa_math(
            q.float(), k.float(), v.float(), enable_gqa=True
        )
        out, weights = flag_gems._scaled_dot_product_attention_math(
            q.to(device), k.to(device), v.to(device), enable_gqa=True
        )
        for actual, expected in ((out, ref_out), (weights, ref_weights)):
            assert actual.dtype == q.dtype
            torch.testing.assert_close(
                actual.cpu().float(), expected, rtol=0.01, atol=0.003
            )

    @math_entries
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_sdpa_math_unmasked_extreme_logits(op, dtype):
        # Only the last key has a zero logit; all other weights must underflow.
        q = torch.zeros(1, 1, 8, 16, dtype=dtype, device=device)
        k = torch.zeros(1, 1, 128, 16, dtype=dtype, device=device)
        q[..., 0] = 1
        k[..., :-1, 0] = torch.finfo(dtype).min
        v = torch.full_like(k, 1024.0)
        v[..., -1, :] = 0
        out, weights = op(q, k, v, scale=1.0)
        expected = torch.zeros(1, 1, 8, 128, dtype=dtype)
        expected[..., -1] = 1
        utils.gems_assert_equal(weights.cpu(), expected)
        utils.gems_assert_equal(out.cpu(), torch.zeros_like(q, device="cpu"))

    @math_entries
    @pytest.mark.parametrize("mask_dtype", [torch.float32, torch.bool])
    def test_sdpa_math_causal_rejects_explicit_mask(op, mask_dtype):
        q = torch.zeros(1, 1, 8, 16, device=device)
        mask = torch.ones(8, 8, dtype=mask_dtype, device=device)
        with pytest.raises(RuntimeError, match="Explicit attn_mask.*is_causal=True"):
            op(q, q, q, attn_mask=mask, is_causal=True)

    @pytest.mark.scaled_dot_product_attention_math_for_mps
    def test_sdpa_math_for_mps_rejects_explicit_mask():
        q = torch.zeros(1, 1, 8, 16, device=device)
        mask = torch.zeros(8, 8, device=device)
        with pytest.raises(NotImplementedError, match="attn_mask is not supported"):
            flag_gems._scaled_dot_product_attention_math_for_mps(
                q, q, q, attn_mask=mask
            )

    @math_entries
    @pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
    def test_sdpa_math_mixed_finite_min_long_tail(op, dtype):
        # Only the last real key (in a partial tile) has score zero. A spurious
        # exp floor of ~1e-7 on the other 4096 keys gives an output near 0.5.
        kv_len = 4097
        q = torch.zeros(1, 1, 8, 16, dtype=dtype, device=device)
        k = torch.zeros(1, 1, kv_len, 16, dtype=dtype, device=device)
        v = torch.full_like(k, 1024.0)
        v[:, :, -1, :] = 0
        low = torch.finfo(dtype).min
        if op is flag_gems._scaled_dot_product_attention_math_for_mps:
            # MPS accepts no explicit mask. Build the same logits via QK instead.
            q[..., 0] = 1
            k[:, :, :-1, 0] = low
            out, weights = op(q, k, v, scale=1.0)
        else:
            mask = torch.full((8, kv_len), low, dtype=dtype, device=device)
            mask[:, -1] = 0
            out, weights = op(q, k, v, attn_mask=mask)

        utils.gems_assert_equal(out, utils.to_reference(torch.zeros_like(q)))
        # Check even subnormal leaks exactly, independently of the PV matmul.
        weights = weights.cpu()
        assert weights.shape == (1, 1, 8, kv_len)
        utils.gems_assert_equal(weights[..., :-1], torch.zeros_like(weights[..., :-1]))
        utils.gems_assert_close(
            weights[..., -1], torch.ones_like(weights[..., -1]), dtype
        )
