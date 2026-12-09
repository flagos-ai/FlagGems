import torch
import time
from flag_gems.ops import addmm

def bench_addmm(M, N, K, dtype=torch.float16, warmup=5, repeat=10):
    bias = torch.randn(1, N, dtype=dtype, device="cuda")
    m1 = torch.randn(M, K, dtype=dtype, device="cuda")
    m2 = torch.randn(K, N, dtype=dtype, device="cuda")

    for _ in range(warmup):
        addmm(bias, m1, m2)
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(repeat):
        addmm(bias, m1, m2)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / repeat
    print(f"M={M},N={N},K={K}, latency: {elapsed * 1000:.3f} ms")

if __name__ == "__main__":
    for size in [(128,128,128), (512,512,512), (1024,1024,1024)]:
        bench_addmm(*size)
