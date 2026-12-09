import torch
import pytest

# 如果 FlagGems 有统一 import 方式，替换成项目真实导入
from flag_gems.ops import addmm

dtypes = [torch.float32, torch.float16, torch.bfloat16]

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_basic(dtype):
    torch.manual_seed(0)
    bias = torch.randn(4, 3, dtype=dtype)
    m1 = torch.randn(4, 2, dtype=dtype)
    m2 = torch.randn(2, 3, dtype=dtype)

    out_ref = torch.addmm(bias, m1, m2)
    out_ours = addmm(bias, m1, m2)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_broadcast_bias(dtype):
    torch.manual_seed(0)
    # bias 可以广播
    bias = torch.randn(1, 3, dtype=dtype)
    m1 = torch.randn(4, 2, dtype=dtype)
    m2 = torch.randn(2, 3, dtype=dtype)

    out_ref = torch.addmm(bias, m1, m2)
    out_ours = addmm(bias, m1, m2)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_beta_alpha(dtype):
    torch.manual_seed(0)
    bias = torch.randn(4, 3, dtype=dtype)
    m1 = torch.randn(4, 2, dtype=dtype)
    m2 = torch.randn(2, 3, dtype=dtype)
    beta, alpha = 0.5, 2.0

    out_ref = torch.addmm(bias, m1, m2, beta=beta, alpha=alpha)
    out_ours = addmm(bias, m1, m2, beta=beta, alpha=alpha)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)

@pytest.mark.parametrize("dtype", dtypes)
def test_addmm_out_arg(dtype):
    torch.manual_seed(0)
    bias = torch.randn(4, 3, dtype=dtype)
    m1 = torch.randn(4, 2, dtype=dtype)
    m2 = torch.randn(2, 3, dtype=dtype)
    out_ours = torch.empty_like(bias)

    out_ref = torch.addmm(bias, m1, m2)
    addmm(bias, m1, m2, out=out_ours)
    assert torch.allclose(out_ours, out_ref, atol=1e-3)
