import torch
import time

def benchmark_addmm():
    shapes = [
        (128, 128, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
    ]
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm as ilu_addmm

    # 后续改成 Iluvatar 设备
    dev = torch.device("cpu")

    for M, N, K in shapes:
        input = torch.randn(N, device=dev)
        mat1 = torch.randn(M, K, device=dev)
        mat2 = torch.randn(K, N, device=dev)

        # warmup
        for _ in range(10):
            ilu_addmm(input, mat1, mat2)
            torch.addmm(input, mat1, mat2)

        # Iluvatar path
        t0 = time.time()
        for _ in range(100):
            ilu_addmm(input, mat1, mat2)
        if dev.type != "cpu":
            torch.cuda.synchronize()
        t_ilu = time.time() - t0

        # torch reference
        t0 = time.time()
        for _ in range(100):
            torch.addmm(input, mat1, mat2)
        if dev.type != "cpu":
            torch.cuda.synchronize()
        t_torch = time.time() - t0

        speedup = t_torch / t_ilu if t_ilu > 0 else 0
        print(f"M={M},N={N},K={K} | ilu:{t_ilu:.4f}s torch:{t_torch:.4f}s speedup={speedup:.2f}")

if __name__ == "__main__":
    benchmark_addmm()
