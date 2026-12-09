import pytest
import torch
from flag_gems.ops import addmm

@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_addmm_correctness(beta, alpha, dtype):
    M, N, K = 32, 16, 64
    mat1 = torch.randn(M, K, dtype=dtype, device="cuda")
    mat2 = torch.randn(K, N, dtype=dtype, device="cuda")

    bias_full = torch.randn(M, N, dtype=dtype, device="cuda")
    ref = torch.addmm(bias_full, mat1, mat2, beta=beta, alpha=alpha)
    res = addmm(bias_full, mat1, mat2, beta=beta, alpha=alpha)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

    bias_broad = torch.randn(1, N, dtype=dtype, device="cuda")
    ref = torch.addmm(bias_broad, mat1, mat2, beta=beta, alpha=alpha)
    res = addmm(bias_broad, mat1, mat2, beta=beta, alpha=alpha)
    torch.testing.assert_close(res, ref, atol=1e-2, rtol=1e-2)

    out = torch.empty_like(ref)
    addmm(bias_full, mat1, mat2, beta=beta, alpha=alpha, out=out)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
