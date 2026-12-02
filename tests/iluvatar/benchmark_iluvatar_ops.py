import torch
import time
from flag_gems.ops.iluvatar import mm, addmm, bmm, conv2d, mm_glu, flash_mla

def bench(fn, *args, warmup=10, repeat=20):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(repeat):
        fn(*args)
    torch.cuda.synchronize()
    t1 = time.time()
    return (t1 - t0) / repeat

if __name__ == "__main__":
    print("Benchmark Iluvatar ops (fallback to torch if kernel not ready)")
    A = torch.randn(256, 1024)
    B = torch.randn(1024, 512)
    t = bench(mm, A, B)
    print(f"mm avg time: {t:.6f} s")
