import torch
import time
import argparse
from tabulate import tabulate
from flag_gems.ops.iluvatar import mm, addmm, bmm, conv2d, mm_glu, flash_mla, flash_attn_varlen_fun

def benchmark_fn(fn, *args, warmup=10, repeat=20):
    for _ in range(warmup):
        _ = fn(*args)
    torch.cuda.synchronize()
    st = time.time()
    for _ in range(repeat):
        _ = fn(*args)
    torch.cuda.synchronize()
    et = time.time()
    avg_ms = (et - st) * 1000 / repeat
    return avg_ms

def run_mm(dev):
    M, N, K = 1024, 1024, 1024
    a = torch.randn(M, K, device=dev, dtype=torch.float16)
    b = torch.randn(K, N, device=dev, dtype=torch.float16)
    t_ref = benchmark_fn(torch.matmul, a, b)
    t_native = benchmark_fn(mm, a, b)
    return ["mm", f"{M}x{K}x{N}", t_ref, t_native, t_ref / t_native]

def run_addmm(dev):
    M, N, K = 1024, 1024, 1024
    inp = torch.randn(M, N, device=dev, dtype=torch.float16)
    m1 = torch.randn(M, K, device=dev, dtype=torch.float16)
    m2 = torch.randn(K, N, device=dev, dtype=torch.float16)
    def ref_func(x, a, b):
        return torch.addmm(x, a, b, beta=1.0, alpha=1.0)
    t_ref = benchmark_fn(ref_func, inp, m1, m2)
    t_native = benchmark_fn(addmm, inp, m1, m2, 1.0, 1.0)
    return ["addmm", f"{M}x{K}x{N}", t_ref, t_native, t_ref / t_native]

def run_bmm(dev):
    B, M, N, K = 8, 512, 512, 512
    a = torch.randn(B, M, K, device=dev, dtype=torch.float16)
    b = torch.randn(B, K, N, device=dev, dtype=torch.float16)
    t_ref = benchmark_fn(torch.bmm, a, b)
    t_native = benchmark_fn(bmm, a, b)
    return ["bmm", f"B={B},{M}x{K}x{N}", t_ref, t_native, t_ref / t_native]

def run_conv2d(dev):
    N, C, H, W = 2, 16, 64, 64
    K, kh, kw = 32, 3, 3
    x = torch.randn(N, C, H, W, device=dev, dtype=torch.float16)
    w = torch.randn(K, C, kh, kw, device=dev, dtype=torch.float16)
    bias = torch.randn(K, device=dev, dtype=torch.float16)
    def ref_func(x, w, b):
        return torch.nn.functional.conv2d(x, w, b, stride=[1,1], padding=[1,1])
    t_ref = benchmark_fn(ref_func, x, w, bias)
    t_native = benchmark_fn(conv2d, x, w, bias, [1,1], [1,1], [1,1], 1)
    return ["conv2d", f"N={N},C={C},H={H},W={W},K={K}", t_ref, t_native, t_ref / t_native]

def run_mm_glu(dev):
    M, K, N = 1024, 1024, 2048
    a = torch.randn(M, K, device=dev, dtype=torch.float16)
    b = torch.randn(K, N, device=dev, dtype=torch.float16)
    def ref_mmglu(a_, b_):
        o = torch.matmul(a_, b_)
        x, g = o.chunk(2, dim=-1)
        return x * torch.nn.functional.silu(g)
    t_ref = benchmark_fn(ref_mmglu, a, b)
    t_native = benchmark_fn(mm_glu, a, b)
    return ["mm_glu", f"{M}x{K}x{N}", t_ref, t_native, t_ref / t_native]

def run_flash_mla(dev):
    B, H, S, D = 2, 8, 512, 128
    q = torch.randn(B, H, S, D, device=dev, dtype=torch.float16)
    k = torch.randn(B, H, S, D, device=dev, dtype=torch.float16)
    v = torch.randn(B, H, S, D, device=dev, dtype=torch.float16)
    scale = 0.125
    def ref_mla(q_,k_,v_):
        attn = torch.softmax(q_ @ k_.transpose(-2,-1) * scale, dim=-1)
        return attn @ v_
    t_ref = benchmark_fn(ref_mla, q, k, v)
    t_native = benchmark_fn(flash_mla, q, k, v, scale, False)
    return ["flash_mla", f"B={B},H={H},S={S},D={D}", t_ref, t_native, t_ref / t_native]

def run_flash_varlen(dev):
    cu_q = torch.tensor([0, 128, 384, 512], dtype=torch.int64, device=dev)
    cu_k = torch.tensor([0, 128, 384, 512], dtype=torch.int64, device=dev)
    max_q, max_k = 256, 256
    total_q = cu_q[-1].item()
    total_k = cu_k[-1].item()
    D = 128
    q = torch.randn(total_q, D, device=dev, dtype=torch.float16)
    k = torch.randn(total_k, D, device=dev, dtype=torch.float16)
    v = torch.randn(total_k, D, device=dev, dtype=torch.float16)
    scale = 0.125
    def ref_varlen(q_,k_,v_,cuq,cuk,maxq,maxk):
        out_list = []
        for i in range(cuq.shape[0]-1):
            qs = q_[cuq[i]:cuq[i+1]]
            ks = k_[cuk[i]:cuk[i+1]]
            vs = v_[cuk[i]:cuk[i+1]]
            attn = torch.softmax(qs @ ks.transpose(-2,-1) * scale, dim=-1)
            out_list.append(attn @ vs)
        return torch.cat(out_list, dim=0)
    t_ref = benchmark_fn(ref_varlen, q, k, v, cu_q, cu_k, max_q, max_k)
    t_native = benchmark_fn(flash_attn_varlen_fun, q, k, v, cu_q, cu_k, max_q, max_k, scale, False)
    return ["flash_attn_varlen", f"total_seq={total_q},D={D}", t_ref, t_native, t_ref / t_native]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", default="iluvatar")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    dev = args.dev
    rows = []
    rows.append(run_mm(dev))
    rows.append(run_addmm(dev))
    rows.append(run_bmm(dev))
    rows.append(run_conv2d(dev))
    rows.append(run_mm_glu(dev))
    rows.append(run_flash_mla(dev))
    rows.append(run_flash_varlen(dev))

    header = ["Op", "Shape", "Ref(ms)", "Native(ms)", "Speedup(Native/Ref)"]
    print("\n===== Iluvatar Operator Benchmark Report =====")
    print(tabulate(rows, headers=header, floatfmt=".4f"))
    print("\nNote: Speedup >1 means native kernel is faster than torch reference.")
    print("Previous baseline speedup: mm family 0.5~0.75, conv2d ~0.75, mm_glu ~0.3")

if __name__ == "__main__":
    main()
