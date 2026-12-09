import torch
import pytest

# 直接导入 iluvatar 后端内的 addmm，避开顶层 ops 全局加载
from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm

dtypes = [torch.float32, torch.float16, torch.bfloat16]

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_basic(dtype):
    torch.manual_seed(0)
    bias = torch.randn(4, 3, dtype=dtype, device="cuda")
    m1 = torch.randn(4, 2, dtype=dtype, device="cuda")
    m2 = torch.randn(2, 3, dtype=dtype, device="cuda")

    out_ref = torch.addmm(bias, m1, m2)
    out_ours = addmm(bias, m1, m2)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_broadcast_bias(dtype):
    torch.manual_seed(0)
    bias = torch.randn(1, 3, dtype=dtype, device="cuda")
    m1 = torch.randn(4, 2, dtype=dtype, device="cuda")
    m2 = torch.randn(2, 3, dtype=dtype, device="cuda")

    out_ref = torch.addmm(bias, m1, m2)
    out_ours = addmm(bias, m1, m2)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_beta_alpha(dtype):
    torch.manual_seed(0)
    bias = torch.randn(4, 3, dtype=dtype, device="cuda")
    m1 = torch.randn(4, 2, dtype=dtype, device="cuda")
    m2 = torch.randn(2, 3, dtype=dtype, device="cuda")
    beta, alpha = 0.5, 2.0

    out_ref = torch.addmm(bias, m1, m2, beta=beta, alpha=alpha)
    out_ours = addmm(bias, m1, m2, beta=beta, alpha=alpha)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)
