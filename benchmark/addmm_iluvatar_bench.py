import torch
import time

def benchmark_addmm():
    M, N, K = 128, 128, 128
    input = torch.randn(N).cuda()
    mat1 = torch.randn(M, K).cuda()
    mat2 = torch.randn(K, N).cuda()

    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    # warmup
    for _ in range(10):
        ilu_addmm(input, mat1, mat2)
    torch.cuda.synchronize()

    start = time.time()
    repeat = 100
    for _ in range(repeat):
        ilu_addmm(input, mat1, mat2)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    print(f"avg latency: {elapsed/repeat * 1000:.3f} ms")

if __name__ == "__main__":
    benchmark_addmm()
