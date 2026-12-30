# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems


@pytest.mark.residual3_rms_norm
@pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)
@pytest.mark.parametrize("n", [8192, 16384])
def test_residual3(n):
    a = torch.ones((n, 4096), device="cuda", dtype=torch.bfloat16)
    b, c = torch.full_like(a, 256), torch.full_like(a, -256)
    weight = torch.ones((4096,), device=a.device, dtype=a.dtype)
    p, out = torch.empty_like(a), torch.empty_like(a)
    flag_gems.residual3_rms_norm(a, b, c, weight, p, out)
    assert torch.equal(p, a) and torch.equal(out, a)
    with pytest.raises(ValueError):
        flag_gems.residual3_rms_norm(a, b, c, weight, p, p)


@pytest.mark.residual3_rms_norm
def test_residual3_rejects_invalid_contract():
    x = torch.empty(2, 4096, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="epsilon"):
        flag_gems.residual3_rms_norm(x, x, x, x[0], x, x, epsilon=0.1)
    with pytest.raises(ValueError, match="8192"):
        flag_gems.residual3_rms_norm(x, x, x, x[0], x, x)


@pytest.mark.residual3_rms_norm
@pytest.mark.skipif(
    not torch.cuda.is_available() or "c550" not in torch.cuda.get_device_name().lower(),
    reason="MetaX C550",
)
def test_residual3_cancellation_and_weight():
    # A dyadic pattern gives exactly representable sums of squares. Large
    # opposite terms make a + (b + c) distinguishable from (a + b) + c.
    n = 8193
    base = torch.tensor([0.0, -0.5, 1.0, 2.0], dtype=torch.bfloat16)
    a = base.repeat(1024)
    b = torch.full_like(a, 2**26)
    c = -b
    w = torch.tensor([1.0, -2.0, 0.5, 0.25], dtype=a.dtype).repeat(1024)
    ref = a.double() + (b.double() + c.double())
    expected = (ref * torch.rsqrt(ref.square().mean() + 1e-6) * w.double()).to(a.dtype)
    x, y, z = [t.expand(n, -1).contiguous().cuda() for t in (a, b, c)]
    p, out = torch.empty_like(x), torch.empty_like(x)
    weight = w.cuda()
    flag_gems.residual3_rms_norm(x, y, z, weight, p, out)
    assert torch.equal(p, x)
    assert torch.equal(out, expected.cuda().expand_as(out))
    with pytest.raises(ValueError, match="dtype"):
        flag_gems.residual3_rms_norm(x, y, z, weight.float(), p, out)
    with pytest.raises(ValueError, match="overlap"):
        flag_gems.residual3_rms_norm(x, y, z, weight, x, out)
