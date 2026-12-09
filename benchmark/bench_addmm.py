import torch
import time
from flag_gems.ops import addmm

def bench_addmm(M, N, K, warmup=10, repeat=20):
    mat1 = torch.randn(M, K, device="cuda", dtype=torch.float16)
    mat2 = torch.randn(K, N, device="cuda", dtype=torch.float16)
    bias = torch.randn(1, N, device="cuda", dtype=torch.float16)

    for _ in range(warmup):
        addmm(bias, mat1, mat2)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(repeat):
        addmm(bias, mat1, mat2)
    torch.cuda.synchronize()
    t_fg = (time.time() - t0) / repeat

    for _ in range(warmup):
        torch.addmm(bias, mat1, mat2)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(repeat):
        torch.addmm(bias, mat1, mat2)
    torch.cuda.synchronize()
    t_torch = (time.time() - t0) / repeat

    print(f"M={M},N={N},K={K} | FG: {t_fg*1e3:.3f} ms | Torch: {t_torch*1e3:.3f} ms | speedup: {t_torch/t_fg:.2f}x")

if __name__ == "__main__":
    shapes = [(128, 128, 128), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]
    for s in shapes:
        bench_addmm(*s)
