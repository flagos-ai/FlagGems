import torch
import time
from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm

def bench_addmm():
    M, K, N = 2048, 512, 2048
    bias = torch.randn(N, device="iluvatar")
    m1 = torch.randn(M, K, device="iluvatar")
    m2 = torch.randn(K, N, device="iluvatar")

    # warmup
    for _ in range(10):
        addmm(bias, m1, m2)
    torch.iluvatar.synchronize()

    iter_num = 100
    start = time.time()
    for _ in range(iter_num):
        addmm(bias, m1, m2)
    torch.iluvatar.synchronize()
    elapsed = time.time() - start
    avg_ms = elapsed / iter_num * 1000
    print(f"M={M}, K={K}, N={N} | avg latency: {avg_ms:.3f} ms")

if __name__ == "__main__":
    bench_addmm()
