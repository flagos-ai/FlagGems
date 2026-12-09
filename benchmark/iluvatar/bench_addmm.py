import torch
import time
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "addmm_bench",
    os.path.join(
        "./src",
        "flag_gems",
        "runtime",
        "backend",
        "_iluvatar",
        "ops",
        "mm_impl",
        "addmm.py"
    )
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
addmm = mod.addmm

def bench_addmm():
    dev = None
    if hasattr(torch, "iluvatar"):
        dev = "iluvatar"
    elif torch.cuda.is_available():
        dev = "cuda"
    else:
        print("Accelerator device not available, skip benchmark.")
        return

    M, K, N = 2048, 512, 2048
    bias = torch.randn(N, device=dev)
    m1 = torch.randn(M, K, device=dev)
    m2 = torch.randn(K, N, device=dev)

    for _ in range(10):
        addmm(bias, m1, m2)
    if dev == "iluvatar":
        torch.iluvatar.synchronize()
    else:
        torch.cuda.synchronize()

    iter_num = 100
    start = time.time()
    for _ in range(iter_num):
        addmm(bias, m1, m2)
    if dev == "iluvatar":
        torch.iluvatar.synchronize()
    else:
        torch.cuda.synchronize()
    elapsed = time.time() - start
    avg_ms = elapsed / iter_num * 1000
    print(f"M={M}, K={K}, N={N} | avg latency: {avg_ms:.3f} ms")

if __name__ == "__main__":
    bench_addmm()
