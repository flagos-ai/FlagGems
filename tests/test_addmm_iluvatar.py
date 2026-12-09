import torch
import pytest

def test_addmm_basic():
    torch.manual_seed(0)
    M, N, K = 16, 16, 16
    input = torch.randn(N)
    mat1 = torch.randn(M, K)
    mat2 = torch.randn(K, N)

    ref = torch.addmm(input, mat1, mat2)
    # 替换为你后端注册的 iluvatar addmm
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    out = ilu_addmm(input, mat1, mat2)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

def test_addmm_broadcast():
    torch.manual_seed(1)
    M, N, K = 32, 32, 32
    # bias 是标量，广播
    input = torch.tensor([2.0])
    mat1 = torch.randn(M, K)
    mat2 = torch.randn(K, N)

    ref = torch.addmm(input, mat1, mat2)
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    out = ilu_addmm(input, mat1, mat2)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

def test_addmm_beta_alpha():
    torch.manual_seed(2)
    M, N, K = 8, 8, 8
    input = torch.randn(N)
    mat1 = torch.randn(M, K)
    mat2 = torch.randn(K, N)
    beta, alpha = 0.5, 2.0

    ref = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    out = ilu_addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

def test_addmm_out_arg():
    torch.manual_seed(3)
    M, N, K = 8, 8, 8
    input = torch.randn(N)
    mat1 = torch.randn(M, K)
    mat2 = torch.randn(K, N)
    out_buf = torch.empty(M, N)

    ref = torch.addmm(input, mat1, mat2)
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    ilu_addmm(input, mat1, mat2, out=out_buf)
    torch.testing.assert_close(out_buf, ref, atol=1e-3, rtol=1e-3)
