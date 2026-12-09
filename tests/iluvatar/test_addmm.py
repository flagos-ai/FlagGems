import sys
import torch
# 直接把源码根目录加入 path，绕过包顶层自动 import 连锁加载
sys.path.insert(0, "./src")
from flag_gems.runtime.backend._iluvatar.ops.mm_impl.addmm import addmm

def test_addmm_basic():
    torch.manual_seed(0)
    bias = torch.randn(32, 64)
    m1 = torch.randn(32, 16)
    m2 = torch.randn(16, 64)
    ref = torch.addmm(bias, m1, m2)
    res = addmm(bias, m1, m2)
    torch.testing.assert_close(res, ref, rtol=1e-4, atol=1e-4)

def test_addmm_bias_broadcast():
    torch.manual_seed(1)
    bias = torch.randn(64)
    m1 = torch.randn(32, 16)
    m2 = torch.randn(16, 64)
    ref = torch.addmm(bias, m1, m2)
    res = addmm(bias, m1, m2)
    torch.testing.assert_close(res, ref, rtol=1e-4, atol=1e-4)

def test_addmm_beta_alpha():
    torch.manual_seed(2)
    bias = torch.randn(32, 64)
    m1 = torch.randn(32, 16)
    m2 = torch.randn(16, 64)
    ref = torch.addmm(bias, m1, m2, beta=0.5, alpha=2.0)
    res = addmm(bias, m1, m2, beta=0.5, alpha=2.0)
    torch.testing.assert_close(res, ref, rtol=1e-4, atol=1e-4)

if __name__ == "__main__":
    test_addmm_basic()
    test_addmm_bias_broadcast()
    test_addmm_beta_alpha()
    print("✅ All addmm tests passed")
