import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import gems_assert_close


@pytest.mark.scaled_dot_product_fused_attention_overrideable
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("num_head", [4, 8])
@pytest.mark.parametrize("seq_len", [16, 32, 128])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("is_causal", [False, True])
def test_scaled_dot_product_fused_attention_overrideable(
    batch, num_head, seq_len, head_dim, dtype, is_causal
):
    """Test accuracy of _scaled_dot_product_fused_attention_overrideable."""
    device = flag_gems.device
    q = torch.randn(
        batch, num_head, seq_len, head_dim, dtype=dtype, device=device
    ).uniform_(-0.1, 0.1)
    k = torch.randn(
        batch, num_head, seq_len, head_dim, dtype=dtype, device=device
    ).uniform_(-0.1, 0.1)
    v = torch.randn(
        batch, num_head, seq_len, head_dim, dtype=dtype, device=device
    ).uniform_(-0.1, 0.1)

    use_musa_cpu_reference = (
        flag_gems.vendor_name == "mthreads" and dtype == torch.bfloat16
    )
    if use_musa_cpu_reference:
        # MUSA native BF16 SDPA loses precision on some causal workloads.
        ref_q, ref_k, ref_v = (x.cpu().float() for x in (q, k, v))
    else:
        # Compute the reference above the input dtype. Native BF16 SDPA loses
        # precision on causal rows (also observed on the Nvidia triton-test
        # lane), so the reference must not run in BF16 itself.
        ref_q, ref_k, ref_v = (utils.to_reference(x, upcast=True) for x in (q, k, v))
    ref_output = torch.nn.functional.scaled_dot_product_attention(
        ref_q, ref_k, ref_v, is_causal=is_causal
    ).to(dtype)

    # Get result from our implementation
    (
        output,
        logsumexp,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        philox_seed,
        philox_offset,
        debug_attn_mask,
    ) = flag_gems._scaled_dot_product_fused_attention_overrideable(
        q, k, v, is_causal=is_causal
    )

    assert output.device == q.device
    # The kernel casts the softmax probabilities to the value dtype before the
    # PV dot (standard FlashAttention), as native does. Relative to an FP64
    # reference that quantization bounds the absolute error by roughly
    # eps(dtype) * max|V|, which exceeds the default 1e-4 atol for BF16.
    atol = 1e-4 + torch.finfo(dtype).eps * v.float().abs().max().item()
    actual = output.cpu() if use_musa_cpu_reference else output
    gems_assert_close(actual, ref_output, dtype, atol=atol)

    # Verify return values shape and content
    assert cum_seq_q.shape == (batch, 2)
    assert cum_seq_k.shape == (batch, 2)
    assert max_q == seq_len
    assert max_k == seq_len
    assert philox_seed.shape == (1,)
    assert philox_offset.shape == (1,)
