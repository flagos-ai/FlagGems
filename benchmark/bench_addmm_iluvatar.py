import torch
import time

def bench_addmm():
    torch.manual_seed(0)
    M, N, K = 128, 128, 128
    input = torch.randn(N, device="cuda")
    mat1 = torch.randn(M, K, device="cuda")
    mat2 = torch.randn(K, N, device="cuda")

    # 切换：后续改为 iluvatar addmm
    def run_ref():
        return torch.addmm(input, mat1, mat2)

    # warmup
    for _ in range(10):
        run_ref()
    torch.cuda.synchronize()

    start = time.time()
    repeat = 100
    for _ in range(repeat):
        run_ref()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    avg_us = elapsed / repeat * 1e6
    print(f"avg latency: {avg_us:.2f} us")

if __name__ == "__main__":
    bench_addmm()
