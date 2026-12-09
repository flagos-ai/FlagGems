import torch
import time

def bench_addmm():
    torch.manual_seed(0)
    # M, N, K example
    M, N, K = 128, 128, 128
    input = torch.randn(N, device="cuda")
    mat1 = torch.randn(M, K, device="cuda")
    mat2 = torch.randn(K, N, device="cuda")

    # warmup
    for _ in range(10):
        out = torch.addmm(input, mat1, mat2)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        out = torch.addmm(input, mat1, mat2)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"torch addmm avg time: {elapsed / 100 * 1e6:.2f} us")

if __name__ == "__main__":
    bench_addmm()
