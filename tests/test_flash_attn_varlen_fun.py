import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.flash_attn_varlen,
    pytest.mark.flash_attn_varlen_spec,
]


def _manual_reference(q, k, v, cu_q, cu_k, scale, causal):
    expected = torch.empty_like(q)
    q_starts = cu_q.tolist()
    k_starts = cu_k.tolist()
    group_size = q.shape[1] // k.shape[1]

    for i in range(len(q_starts) - 1):
        qs, qe = q_starts[i], q_starts[i + 1]
        ks, ke = k_starts[i], k_starts[i + 1]
        if qe == qs:
            continue

        qt = q[qs:qe].transpose(0, 1).to(torch.float32)
        kt = k[ks:ke].transpose(0, 1).to(torch.float32)
        vt = v[ks:ke].transpose(0, 1).to(torch.float32)
        if group_size > 1:
            kt = kt.repeat_interleave(group_size, dim=0)
            vt = vt.repeat_interleave(group_size, dim=0)

        scores = torch.matmul(qt, kt.transpose(-1, -2)) * float(scale)
        if causal:
            mask = torch.ones((qe - qs, ke - ks), dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        expected[qs:qe] = torch.matmul(probs, vt).transpose(0, 1).to(q.dtype)

    return expected


@pytest.mark.flash_attn_varlen_fun
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_varlen_fun_cpu_reference(dtype, causal):
    torch.manual_seed(0)
    q = torch.randn(5, 4, 8, dtype=dtype)
    k = torch.randn(6, 2, 8, dtype=dtype)
    v = torch.randn(6, 2, 8, dtype=dtype)
    cu_q = torch.tensor([0, 2, 5], dtype=torch.int32)
    cu_k = torch.tensor([0, 2, 6], dtype=torch.int32)
    scale = 8**-0.5
    expected = _manual_reference(q, k, v, cu_q, cu_k, scale, causal)

    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = atol

    actual = flag_gems.flash_attn_varlen_fun(
        q, k, v, cu_q, cu_k, scale, 4, 3, 4, causal
    )
    assert actual.shape == q.shape
    assert actual.dtype == q.dtype
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    actual_op = torch.ops.flag_gems.flash_attn_varlen_fun(
        q, k, v, cu_q, cu_k, scale, 4, 3, 4, causal
    )
    torch.testing.assert_close(actual_op, expected, atol=atol, rtol=rtol)


@pytest.mark.flash_attn_varlen_fun
def test_flash_attn_varlen_fun_rejects_bad_offsets():
    q = torch.randn(2, 2, 4)
    k = torch.randn(2, 2, 4)
    v = torch.randn(2, 2, 4)
    cu_ok = torch.tensor([0, 2], dtype=torch.int32)
    cu_bad = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="must start at 0 and end at 2"):
        flag_gems.flash_attn_varlen_fun(q, k, v, cu_ok, cu_bad, 4**-0.5, 2, 2, 2, True)
