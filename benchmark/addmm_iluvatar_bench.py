import torch
import time

def benchmark_addmm():
    shapes = [
        (128, 128, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
    ]
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm
    for M, N, K in shapes:
        input = torch.randn(N).cuda()
        mat1 = torch.randn(M, K).cuda()
        mat2 = torch.randn(K, N).cuda()

        # warmup
        for _ in range(10):
            ilu_addmm(input, mat1, mat2)
            torch.addmm(input, mat1, mat2)

        # iluvatar
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            ilu_addmm(input, mat1, mat2)
        torch.cuda.synchronize()
        t_ilu = time.time() - t0

        # torch native
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            torch.addmm(input, mat1, mat2)
        torch.cuda.synchronize()
        t_torch = time.time() - t0

        print(f"M={M},N={N},K={K} | ilu:{t_ilu:.4f}s torch:{t_torch:.4f}s speedup={t_torch/t_ilu:.2f}")

if __name__ == "__main__":
    benchmark_addmm()
